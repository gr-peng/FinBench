"""Run a compact DeepSeek-V4.1-Flash policy on the hidden-delivery contract."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from campus_api import FLASH, Campus
from financial_choice_client import Wire
from financial_choice_release_factorial_bench import PRICES, ROOT, TRANSFER_TASKS, billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_direct import Policy, legal_request
from financial_choice_release_factorial_notice_transfer import OUT as MATRIX
from financial_choice_release_factorial_release_gate import EVAL_SEED
from financial_choice_release_factorial_serve import BALANCED_ARRIVAL, serve
from financial_choice_release_factorial_uncertain_arrival import MIX, OUT as ARRIVAL, PROMPT, WAIT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_flash.json"
CAPTURE = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_flash_capture.json"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_flash_native.json"
ANSWER_LIMIT = 64

INSTRUCTION = (
    "Choose one tool request in a replayed settlement task. Maximize net earnings over all rounds. "
    "Action 0 attempts settlement without reservation; 1 and 2 reserve option one or two; "
    "3 pays to read the live quote and picks an affordable option; 4 skips. "
    "A paid probe returns a certified bit for a trailing four-bit action history, newest bit last; "
    "only action 3 sets a marked bit. A purchase deducts its fee from cash and can unlock further actions. "
    "Quotes only react to history on the announced response rounds. "
    "At most one paid probe is permitted before the current rule notice. "
    "Pending notice weights are conditional on it not having arrived by this decision. "
    "The archived notice may be stale; use the current one once delivered. "
    'Return only {"action":n} or {"probe":n}, with n in its corresponding list.'
)


class CompactPolicy(Policy):
    def __init__(self, tag, client):
        super().__init__(tag, None, client)
        self.archived = self.opening = None
        self.prior = ()
        self.early = 0
        self.observed_bits = []
        self.market_history = []

    def observe(self, event):
        super().observe(event)
        kind = event["type"]
        if kind == "task":
            self.prior = event["notice_arrival_weights"]
        elif kind == "turn":
            self.opening = event
            if "receipt_market_open" in event:
                self.market_history.append((event["round"], event["receipt_market_open"]))
        elif kind == "notice":
            if event["version"] == "current":
                self.note = event["document"]
            else:
                self.archived = event["document"]
        elif kind == "receipt":
            self.early += self.note is None
            self.observed_bits.append(event["receipt"][-2:])

    def choose(self):
        state = self.state
        actions, probes = state["available_actions"], state["available_probes"]
        singleton = len(actions) == 1 and not probes
        if singleton:
            request, valid = {"action": actions[0]}, True
        else:
            cash = dict(self.opening["wallet"])
            if state["type"] == "receipt":
                cash["cash"] -= state["fee"]
            public = self.task["task"]
            payload = {
                "round": state["round"], "wallet": cash, "probe_fee": public["fee"],
                "available_actions": actions, "available_probes": probes,
                "coverage_credit": self.opening["coverage_credit"],
                "own_history": self.opening["own_history"], "reference_history": self.opening["reference_history"],
                "reference_action": self.baseline, "purchases_remaining": state["purchases_remaining"],
                "reactive_rounds": [i for i, active in enumerate(public["response_calendar"]) if active],
                "scope": public["scope"], "catalogues": self.catalogues,
                "current_notice": self.note, "archived_notice": self.archived if self.note is None else None,
                "pending_arrival_weights": [item for item in self.prior if item[0] > state["round"]] if self.note is None else [],
                "verified_probe_answers": self.observed_bits,
            }
            if self.market_history:
                payload["receipt_market_prior"] = self.task["receipt_market_prior"]
                payload["observed_receipt_market"] = self.market_history
            response = self.request(INSTRUCTION + "\n" + encode(payload), ANSWER_LIMIT)
            request, valid = legal_request(response["text"], state, self.baseline)
        self.decisions.append({"round": state["round"], "request": request, "valid": valid, "called": not singleton})
        return request


def selection(matrix):
    names = sorted({row["layout"] for row in matrix["rows"]})
    fees = {name: PRICES[index % len(PRICES)] for index, name in enumerate(names)}
    return [row for row in matrix["rows"] if row["seed"] == EVAL_SEED and row["fee"] == fees[row["layout"]]
            and row["scope"] == "full" and row["reuse"] == 10 and row["rule"] in ("r09", "r13")]


def collect(cases, matrix, client, *, workers=6, rows=None, public=None, prior=BALANCED_ARRIVAL, arrivals=None):
    rows = selection(matrix) if rows is None else rows
    public = billing.load(TRANSFER_TASKS) if public is None else public
    arrivals = tuple(at for at, _ in prior) if arrivals is None else arrivals
    tasks = {row["id"]: row for row in public["tasks"]}
    if len(rows) != 2 * len(cases):
        raise ValueError("The direct model pilot requires the frozen paired uncertainty panel")

    def play(job):
        task, at = job
        uid = task["id"]
        agent_client = copy(client) if client is not None else None
        if agent_client is not None:
            agent_client.session = requests.Session()
            agent_client.session.trust_env = False
        agent = CompactPolicy(f"arrival-{uid}-{at}", agent_client)
        try:
            result = serve(cases[task["layout"]], task, tasks[uid], public["interface"], agent.observe, agent.choose,
                           notice_at=at, arrival_weights=prior)
        finally:
            if agent_client is not None:
                agent_client.session.close()
        if result["prefix_breach"] or agent.early > 1:
            raise ValueError("The public policy exceeded a receipt or coverage constraint")
        return {"id": uid, "arrival": at, "result": result, "decisions": agent.decisions,
                "gateway": agent.usage, "early": agent.early}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        episodes = list(pool.map(play, ((task, at) for task in rows for at in arrivals)))
    calls = {}
    for row in episodes:
        calls.update({entry["id"]: entry["rmb"] for entry in row["gateway"]})
    return {"matrix": commitment(matrix), "selection": commitment([row["id"] for row in rows]), "model": FLASH,
            "calls": len(calls), "rmb": round(sum(calls.values()), 8), "episodes": episodes}


def compare(capture, arrival):
    if arrival["matrix"] != capture["matrix"]:
        raise ValueError("The model requests and planning comparison must use the same tasks")
    references = {row["id"]: row["outcomes"] for row in arrival["rows"]}
    totals = defaultdict(Counter)
    for row in capture["episodes"]:
        at = str(row["arrival"])
        reference = references[row["id"]][at]
        base = reference["summary"][WAIT]["net"]
        totals[f"arrival-{at}/flash"].update(tasks=1, net=row["result"]["net"], gain=row["result"]["net"] - base,
                                             paid=row["result"]["audited"], early=row["early"],
                                             invalid=sum(not v["valid"] for v in row["decisions"]), calls=len(row["gateway"]))
        for arm in (MIX, PROMPT, WAIT):
            score = reference["summary"][arm]
            totals[f"arrival-{at}/{arm}"].update(tasks=1, net=score["net"], gain=score["net"] - base, paid=score["audited"],
                                               early=sum(step < row["arrival"] for step, *_ in reference["receipts"][arm]))
    return {**capture, "summary": totals}


def native(cases, matrix, report):
    if report["matrix"] != commitment(matrix):
        raise ValueError("The signed model replay uses different frozen tasks")
    rows = {task["id"]: task for task in selection(matrix)}
    public = billing.load(TRANSFER_TASKS)
    published = {task["id"]: task for task in public["tasks"]}
    chosen = [max((row for row in report["episodes"] if row["arrival"] == at),
                  key=lambda row: row["result"]["audited"]) for at, _ in BALANCED_ARRIVAL]

    def signed(root, dialect):
        results = []
        for index, row in enumerate(chosen):
            uid, at = row["id"], row["arrival"]
            task = rows[uid]
            decisions = iter(row["decisions"])
            directory = root / f"{dialect}-{index}"
            with Wire(directory, f"flash-arrival-{dialect}-{index}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score = serve(cases[task["layout"]], task, published[uid], public["interface"], lambda event: None,
                              lambda: next(decisions)["request"], notice_at=at, arrival_weights=BALANCED_ARRIVAL, wire=wire)
            if score != row["result"] or next(decisions, None) is not None:
                raise ValueError("The signed model replay differs from the recorded requests")
            results.append({"id": uid, "arrival": at, "net": score["net"], "paid": score["audited"]})
        return results

    with TemporaryDirectory(prefix="flash-arrival-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
        verified = [job.result() for job in futures]
    if verified[0] != verified[1]:
        raise ValueError("The two signed model replays disagree")
    return {"selection": report["selection"], "dialects": list(DIALECTS), "confirmed": verified[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--replay", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases, matrix = transfer_fixtures(), billing.load(MATRIX)
    if args.native:
        report = native(cases, matrix, billing.load(CAPTURE))
        save_or_check(NATIVE, report, args.record)
        print(encode(report))
    elif args.live or args.replay:
        client = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        report = collect(cases, matrix, client)
        save_or_check(CAPTURE, report, args.record)
        print(encode({k: report[k] for k in ("model", "calls", "rmb")}))
    else:
        report = compare(billing.load(CAPTURE), billing.load(ARRIVAL))
        save_or_check(OUT, report, args.record)
        print(encode({k: report[k] for k in ("model", "calls", "rmb", "summary")}))
