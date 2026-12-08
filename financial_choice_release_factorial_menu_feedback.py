"""Replay the first post-receipt menu expansion and vary only its presentation."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import copy
from multiprocessing import get_context

import requests

from campus_api import FLASH
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT
from financial_choice_release_factorial_bench import BALANCED_OUT, ROOT, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_direct import legal_request
from financial_choice_release_factorial_execution_eval import (
    COUPLED_PUBLIC, MANIFEST, OUT, PUBLIC, REPLICATION_MANIFEST, REPLICATION_OUT, RetryingCampus,
)
from financial_choice_release_factorial_market import market_layouts, priors_from
from financial_choice_release_factorial_market_eval import ADAPT, MarketFlash, run_episode
from financial_choice_release_factorial_market_policy import Procurement

PANEL = ROOT / "financial_choice_release_factorial_menu_feedback_manifest.json"
RESULTS = ROOT / "financial_choice_release_factorial_menu_feedback.json"
COHORTS = ((MANIFEST, PUBLIC, OUT), (REPLICATION_MANIFEST, COUPLED_PUBLIC, REPLICATION_OUT))
ARMS = ("menu-diff", "menu-diff-with-recommendation")


def load_cohorts():
    return [tuple(billing.load(path) for path in paths) for paths in COHORTS]


def frozen_panel(cohorts):
    sources, snapshots = [], []
    for cohort, (manifest, _, capture) in enumerate(cohorts):
        if capture["manifest"] != commitment(manifest):
            raise ValueError("An execution capture is detached from its frozen quotes")
        sources.append(commitment(capture))
        markets, notices = priors_from(manifest)
        market, release = manifest["condition"]
        route_weights, arrival_weights = dict(markets[market]), dict(notices[release])
        for row in capture["episodes"]:
            base, delegated = (row["policies"][name] for name in ("early-model", "early-delegate"))
            first = next((item for item in delegated["action_interventions"] if "newly_authorized" in item), None)
            if first is None:
                continue
            target = {"round": first["round"], "stage": first["stage"], "request": {"action": first["model"]}}
            index = base["requests"].index(target)
            if base["requests"][:index] != delegated["requests"][:index]:
                raise ValueError("The first expanded menu is outside the common public prefix")
            snapshots.append({"cohort": cohort, "task": row["id"], "layout": row["layout"], "scope": row["scope"],
                              "rounds": row["rounds"], "arrival": row["arrival"], "target": target,
                              "weight": route_weights[tuple(row["rounds"])] * arrival_weights[row["arrival"]],
                              "original_actions": first["before"], "new_actions": first["newly_authorized"],
                              "guard_action": first["action"], "candidate": first["suggested"]})
    return {"captures": sources, "arms": ARMS, "snapshots": snapshots,
            "inclusion": "first receipt-expanded menu on the common early-model and early-delegate prefix",
            "endpoint": "valid model proposal in the new subset, guard agreement, invalid proposal"}


class CapturePrompt(MarketFlash):
    def __init__(self, tag, target):
        super().__init__(tag, None)
        self.target = target
        self.query = None

    def request(self, prompt, limit):
        response = super().request(prompt, limit)
        if (self.state["round"], self.state["type"]) == (self.target["round"], self.target["stage"]):
            original, valid = legal_request(response["text"], self.state, self.baseline)
            if original != self.target["request"] or self.query is not None:
                raise ValueError("The archived decision did not uniquely match the frozen endpoint")
            self.query = (prompt, self.state["available_actions"], self.state["available_probes"], self.baseline, valid)
        return response


def restore(job):
    task, board, interface, market, prior, snapshots = job
    case = market_layouts()[task["layout"]]
    planner = Procurement(case, billing.load(BALANCED_OUT)["cards"], task["fee"], task["response_calendar"])
    restored = []
    for row in snapshots:
        actor = CapturePrompt(f"certified-execution-v1-{task['id']}", row["target"])
        run_episode(case, task, board, interface, tuple(row["rounds"]), row["arrival"],
                    prior, market, ADAPT, planner, actor)
        if actor.query is None:
            raise ValueError("Frozen first menu expansion did not yield a model call")
        prompt, actions, probes, baseline, valid = actor.query
        if set(actions) != set(row["original_actions"]) | set(row["new_actions"]):
            raise ValueError("The frozen receipt menu contradicts the replayed authoritative action menu")
        restored.append((row, prompt, {"available_actions": actions, "available_probes": probes}, baseline, valid))
    return restored


def restore_panel(panel, cohorts, workers):
    jobs = []
    grouped = defaultdict(list)
    for row in panel["snapshots"]:
        grouped[row["cohort"], row["task"]].append(row)
    for cohort, (manifest, public, _) in enumerate(cohorts):
        market, prior = priors_from(manifest)
        observed, arrival = manifest["condition"]
        boards = {item["id"]: item for item in public["tasks"]}
        jobs.extend((task, boards[task["id"]], public["interface"], market[observed], prior[arrival], grouped[cohort, task["id"]])
                    for task in manifest["rows"] if (cohort, task["id"]) in grouped)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        return [item for batch in pool.map(restore, jobs) for item in batch]


def annotate(prompt, row, arm):
    instruction, payload = prompt.split("\n", 1)
    data = json.loads(payload)
    note = {"previously_certified": row["original_actions"], "newly_certified_by_receipts": row["new_actions"]}
    if arm == ARMS[1]:
        changed = row["guard_action"] != row["target"]["request"]["action"]
        note["controller_recommends_new_action"] = row["guard_action"] if changed else None
    data["signed_receipt_menu_change"] = note
    return instruction + "\n" + encode(data)


def ask(query, client):
    task, step, stage, prompt = query
    actor = MarketFlash(f"receipt-menu-{task}", copy(client) if client is not None else None)
    actor.state = {"round": step, "type": stage}
    if actor.client is not None:
        actor.client.session = requests.Session()
        actor.client.session.trust_env = False
    try:
        reply = actor.request(prompt, ANSWER_LIMIT)
    finally:
        if actor.client is not None:
            actor.client.session.close()
    return reply["text"], actor.usage[0]


def compare(restored, client, workers):
    queries = defaultdict(list)
    for arm in ARMS:
        for row, prompt, state, baseline, original_valid in restored:
            key = row["task"], row["target"]["round"], row["target"]["stage"], annotate(prompt, row, arm)
            queries[key].append((row, arm, commitment(prompt), state, baseline, original_valid))
    trials = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for matches, (reply, usage) in zip(queries.values(), pool.map(lambda query: ask(query, client), queries), strict=True):
            for row, arm, source, state, baseline, original_valid in matches:
                chosen, valid = legal_request(reply, state, baseline)
                trials.append({"snapshot": row, "arm": arm, "prompt": source, "chosen": chosen, "valid": valid,
                               "original_valid": original_valid, "usage": usage})
    return trials


def summarize(trials):
    totals, usage = defaultdict(Counter), {}
    for row in trials:
        target = row["snapshot"]
        weight = target["weight"]
        original = target["target"]["request"]["action"]
        for arm, action, valid in (("original", original, row["original_valid"]),
                                   (row["arm"], row["chosen"].get("action"), row["valid"])):
            if arm == "original" and row["arm"] != ARMS[0]:
                continue
            groups = ("all", "guard-recommended" if original != target["guard_action"] else "guard-unchanged")
            for group in groups:
                totals[f"{group}/{arm}"].update(cases=1, mass=weight, valid=int(valid),
                                                new_action=int(valid and action in target["new_actions"]),
                                                weighted_new_action=weight * int(valid and action in target["new_actions"]),
                                                guard_agreement=int(valid and action == target["guard_action"]))
        rec = row["usage"]
        usage[rec["id"]] = rec["rmb"]
    return totals, {"unique": len(usage), "rmb": round(sum(usage.values()), 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--replay", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cohorts = load_cohorts()
    panel = frozen_panel(cohorts)
    save_or_check(PANEL, panel, args.prepare and args.record)
    if args.prepare:
        print(encode({"snapshots": len(panel["snapshots"]), "manifest": commitment(panel)}))
    else:
        restored = restore_panel(panel, cohorts, args.workers)
        client = RetryingCampus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        trials = compare(restored, client, args.workers)
        totals, usage = summarize(trials)
        save_or_check(RESULTS, {"manifest": commitment(panel), "summary": totals, "usage": usage, "trials": trials}, args.record)
        print(encode({"summary": totals, "usage": usage}))
