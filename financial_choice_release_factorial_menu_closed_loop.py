"""Compare advice and enforced delegation in signed-receipt settlement episodes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from random import Random

import requests

from campus_api import FLASH
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT
from financial_choice_release_factorial_bench import BALANCED_OUT, ROOT, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_certified_execution import CertifiedExecution
from financial_choice_release_factorial_direct import legal_request
from financial_choice_release_factorial_market import market_layouts, priors_from
from financial_choice_release_factorial_market_eval import ADAPT, MarketFlash, run_episode, verify_signed
from financial_choice_release_factorial_market_policy import Procurement
from financial_choice_release_factorial_menu_feedback import ARMS, PANEL, RESULTS, RetryingCampus, annotate, load_cohorts

PLAN = ROOT / "financial_choice_release_factorial_menu_closed_loop_manifest.json"
OUT = ROOT / "financial_choice_release_factorial_menu_closed_loop.json"
NATIVE = OUT.with_name(f"{OUT.stem}_native.json")
ADVICE = ARMS[1]
POLICIES = ("early-model", ADVICE, "early-delegate")


class AdviceFlash(MarketFlash):
    def request(self, prompt, limit):
        self.last_decision = (self.state["round"], self.state["type"], prompt, self.state, self.baseline)
        return super().request(prompt, limit)


class AdvisoryExecution:
    def __init__(self, actor, client, task_id):
        self.guard = CertifiedExecution()
        self.actor = actor
        self.advisor = MarketFlash(f"receipt-menu-{task_id}", client)
        self.rows = []

    def revise(self, planner, state, request):
        count = len(self.guard.rows)
        recommendation = self.guard.revise(planner, state, request)
        if len(self.guard.rows) == count or "newly_authorized" not in self.guard.rows[-1]:
            return request
        guard = self.guard.rows[-1]
        if guard["action"] == guard["model"]:
            return request
        step, stage, prompt, actor_state, baseline = self.actor.last_decision
        if (step, stage) != (guard["round"], guard["stage"]):
            raise ValueError("Advice must annotate the current public action request")
        row = {"original_actions": guard["before"], "new_actions": guard["newly_authorized"],
               "guard_action": recommendation["action"], "target": {"request": request}}
        self.advisor.state = actor_state
        response = self.advisor.request(annotate(prompt, row, ADVICE), ANSWER_LIMIT)
        answer, valid = legal_request(response["text"], actor_state, baseline)
        chosen = answer if valid and "action" in answer else request
        self.rows.append({**guard, "request": request, "suggested_action": recommendation["action"],
                          "advised_model": answer, "valid": valid, "executed": chosen})
        return chosen


def plan_from(panel, contrast, cohorts):
    captures = [commitment(capture) for _, _, capture in cohorts]
    if panel["captures"] != captures or contrast["manifest"] != commitment(panel):
        raise ValueError("The action adoption and settlement panels must share the same frozen quotation scenarios")
    return {"captures": captures, "snapshots": commitment(panel), "adoption_result": commitment(contrast),
            "policies": POLICIES, "rule": "when the guard recommends a newly authorized action, advise Flash once",
            "nonresponsive": "retain the original valid trade if advice yields an invalid reply or a receipt request"}


def play(job):
    cohort, task, board, interface, market, prior, episodes, client = job
    case = market_layouts()[task["layout"]]
    planner = Procurement(case, billing.load(BALANCED_OUT)["cards"], task["fee"], task["response_calendar"])
    session = copy(client) if client is not None else None
    if session is not None:
        session.session = requests.Session()
        session.session.trust_env = False
    try:
        rows = []
        for episode in episodes:
            actor = AdviceFlash(f"certified-execution-v1-{task['id']}", session)
            intervention = AdvisoryExecution(actor, session, task["id"])
            result = run_episode(case, task, board, interface, tuple(episode["rounds"]), episode["arrival"], prior,
                                 market, ADAPT, planner, actor, execution=intervention)
            result["gateway"].extend(intervention.advisor.usage)
            base = episode["policies"]["early-model"]
            first = next(((a, b) for a, b in zip(base["requests"], result["requests"]) if a != b), None)
            if first is not None:
                left, right = first
                if (left["round"], left["stage"]) != (right["round"], right["stage"]) or not any(
                    row["round"] == right["round"] and row["stage"] == right["stage"]
                    and row["request"] == left["request"] and row["executed"] == right["request"]
                    for row in intervention.rows
                ):
                    raise ValueError("An advisory arm changed a request outside the advised trade")
            elif base["requests"] != result["requests"] or base["result"] != result["result"]:
                raise ValueError("An unchanged tool transcript must preserve its settlement")
            rows.append({"cohort": cohort, "task": task["id"], "rounds": episode["rounds"], "arrival": episode["arrival"],
                         "advised": result})
        return rows
    finally:
        if session is not None:
            session.session.close()


def evaluate(plan, panel, contrast, cohorts, client, workers):
    # Without a menu expansion the advisory arm follows the original trajectory by construction.
    active = {(row["cohort"], row["task"], tuple(row["rounds"]), row["arrival"]) for row in panel["snapshots"]}
    jobs, pairs, known = [], {}, {row["usage"]["id"] for row in contrast["trials"]}
    for cohort, (manifest, public, capture) in enumerate(cohorts):
        markets, priors = priors_from(manifest)
        market_name, prior_name = manifest["condition"]
        market, prior = markets[market_name], priors[prior_name]
        route_weights, arrival_weights = dict(market), dict(prior)
        boards = {board["id"]: board for board in public["tasks"]}
        affected = defaultdict(list)
        for row in capture["episodes"]:
            key = cohort, row["id"], tuple(row["rounds"]), row["arrival"]
            pairs[key] = row, route_weights[key[2]] * arrival_weights[key[3]]
            known.update(item["id"] for trial in row["policies"].values() for item in trial["gateway"])
            if key in active:
                affected[row["id"]].append(row)
        jobs.extend((cohort, task, boards[task["id"]], public["interface"], market, prior, affected[task["id"]], client)
                    for task in manifest["rows"] if task["id"] in affected)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        advice = [item for batch in pool.map(play, jobs) for item in batch]
    changed = {(row["cohort"], row["task"], tuple(row["rounds"]), row["arrival"]): row["advised"] for row in advice}
    if changed.keys() != active:
        raise ValueError("The closed loop must evaluate all prespecified first expansions")
    totals, layouts, additional = defaultdict(Counter), defaultdict(Counter), {}
    for key, (row, weight) in pairs.items():
        raw, delegate = (row["policies"][name] for name in ("early-model", "early-delegate"))
        guided = changed.get(key, raw)
        for arm, trial in zip(POLICIES, (raw, guided, delegate), strict=True):
            result = trial["result"]
            totals[row["scope"], arm].update(mass=weight, net=weight * result["net"], fees=weight * result["audit_fees"])
            layouts[row["scope"], arm][row["layout"]] += weight * (result["net"] - raw["result"]["net"])
        additional.update({item["id"]: item["rmb"] for item in guided["gateway"] if item["id"] not in known})
    panels = {}
    for (scope, arm), totals_ in totals.items():
        effects = list(layouts[scope, arm].values())
        rng = Random(16431)
        draws = sorted(sum(rng.choices(effects, k=len(effects))) for _ in range(20_000))
        panels[f"{scope}/{arm}"] = {**totals_, "vs_original": sum(effects), "descriptive_95pct": [draws[500], draws[19499]]}
    return {"manifest": commitment(plan), "episodes": advice, "summary": panels,
            "additional_requests": len(additional), "additional_rmb": round(sum(additional.values()), 8)}


def signed(plan, report, cohorts):
    if report["manifest"] != commitment(plan):
        raise ValueError("Cannot verify an unfrozen advisory trial")
    by_episode = {(row["cohort"], row["task"], tuple(row["rounds"]), row["arrival"]): row["advised"]
                  for row in report["episodes"]}
    witnesses = []
    for index, (manifest, public, capture) in enumerate(cohorts):
        candidates = []
        for row in capture["episodes"]:
            advised = by_episode.get((index, row["id"], tuple(row["rounds"]), row["arrival"]))
            if advised is not None:
                pair = {"early-model": row["policies"]["early-model"], ADVICE: advised}
                candidates.append({**row, "policies": pair})
        envelope = {**capture, "episodes": candidates}
        witnesses.append(verify_signed(manifest, public, envelope, arms=("early-model", ADVICE)))
    return {"capture": commitment(report), "witnesses": witnesses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--signed", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    panel, contrast = billing.load(PANEL), billing.load(RESULTS)
    cohorts = load_cohorts()
    plan = plan_from(panel, contrast, cohorts)
    save_or_check(PLAN, plan, args.prepare and args.record)
    if args.prepare:
        print(encode({"manifest": commitment(plan), "advisable_episodes": len(panel["snapshots"])}))
    elif args.signed:
        result = signed(plan, billing.load(OUT), cohorts)
        save_or_check(NATIVE, result, args.record)
        print(encode(result))
    else:
        provider = RetryingCampus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        report = evaluate(plan, panel, contrast, cohorts, provider, args.workers)
        save_or_check(OUT, report, args.record)
        print(encode({key: report[key] for key in ("summary", "additional_requests", "additional_rmb")}))
