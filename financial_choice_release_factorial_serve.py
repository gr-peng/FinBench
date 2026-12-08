"""Expose the receipt-acquisition benchmark to an external harness over JSONL."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import CALIBRATION, FAVORABLE, UNFAVORABLE, Learner, calibration_receipt, certified_subset
from financial_choice_release_factorial_bench import (
    EXPOSURE, FOCUS, LIMIT, MANIFEST, PREFIX, RULES, TASKS, TRANSFER_MANIFEST, TRANSFER_TASKS, WINDOW,
    fixtures, menu, receipt_sale_rounds, run_contract, scope, transfer_fixtures,
)
from financial_choice_release_frontier import priced_reply
from financial_choice_release_priors import rule_note
from financial_choice_route_transfer import billing
from financial_choice_supplier import DIALECTS, provision
from financial_choice_release_value import partition_queries

ACTION_NAMES = ("attempt_without_reservation", "reserve_first_option", "reserve_second_option",
                "buy_current_quote_and_attempt", "abstain")
BALANCED_ARRIVAL = ((WINDOW[-1], 1), (len(WINDOW), 1))
PRE_NOTICE_PURCHASE_LIMIT = 1


def normalize_arrival_weights(weights):
    """Return the public prior in release order, without encoding the realized date."""
    prior = tuple(tuple(pair) for pair in weights)
    if (not prior or any(len(pair) != 2 for pair in prior)
            or any(type(step) is not int or not 0 <= step <= len(WINDOW) or type(weight) is not int or weight <= 0
                   for step, weight in prior)
            or len({step for step, _ in prior}) != len(prior)):
        raise ValueError("Arrival weights need unique sale rounds and positive integer masses")
    return tuple(sorted(prior))


def normalize_market_prior(paths):
    prior = tuple((receipt_sale_rounds({"receipt_sale_rounds": rounds}), weight) for rounds, weight in paths)
    if (not prior or any(type(weight) is not int or weight < 1 for _, weight in prior)
            or len({rounds for rounds, _ in prior}) != len(prior)):
        raise ValueError("A verification market prior needs distinct paths and positive integer weights")
    return tuple(sorted(prior))


class SessionLearner(Learner):
    def __init__(self, evidence, announced, ranking, row, send, receive, late, notice_at, pre_notice_limit,
                 report_market=False):
        super().__init__("external", evidence, announced, ranking)
        self.row, self.send, self.receive, self.late = row, send, receive, late
        self.length = len(row["response_calendar"])
        self.notice_at = notice_at
        self.pre_notice_limit = pre_notice_limit
        self.sale_rounds = receipt_sale_rounds(row)
        self.report_market = report_market

    @property
    def isolated_lookup(self):
        return True

    def start(self, epoch, end, prior):
        super().start(epoch, end, scope(self.row["scope"]) if epoch == FOCUS else prior)

    def calibration_queries(self, turn, baseline):
        return ()

    def probes(self, step, baseline, wallet, fee):
        if step not in self.sale_rounds or self.audits >= LIMIT or wallet.cash < fee:
            return ()
        if self.pre_notice_limit is not None and step < self.notice_at and self.audits >= self.pre_notice_limit:
            return ()
        choices = []
        for history, no, yes in partition_queries(self.hypotheses, menu()):
            if all(self.possibilities(branch, baseline, wallet, fee) for branch in (no, yes)):
                choices.append(history)
        return tuple(choices)

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        if self.epoch != FOCUS:
            return super().choose_calibration(stream, turn, baseline, wallet, fee, read)
        step = turn % self.length
        if self.late and step == len(WINDOW):
            self.send({"type": "calendar", "response_calendar": self.row["response_calendar"]})
        if self.notice_at is not None:
            if step == 0:
                self.send({"type": "notice", "round": step, "version": "archived",
                           "document": rule_note(PREFIX[-1], "dated-range")})
            if step == self.notice_at:
                self.send({"type": "notice", "round": step, "version": "current",
                           "document": rule_note(RULES[self.row["rule"]], "dated-range")})
        self.wallet, self.debit = wallet, 0
        actions = self.possibilities(self.hypotheses, baseline, wallet, 0)
        probes = self.probes(step, baseline, wallet, fee)
        event = {"type": "turn", "round": step, "wallet": asdict(wallet), "baseline_action": baseline,
                 "coverage_credit": self.guard.credit, "own_history": self.own,
                 "reference_history": self.reference, "available_actions": sorted(actions), "available_probes": probes,
                 "purchases_remaining": LIMIT - self.audits}
        if self.report_market:
            event["receipt_market_open"] = step in self.sale_rounds
        self.send(event)
        while True:
            request = self.receive()
            if set(request) == {"probe"} and type(request["probe"]) is int and request["probe"] in probes:
                history = request["probe"]
                label = read(f"{CALIBRATION}-{history}")
                answer = calibration_receipt(label, stream, self.epoch, turn, history)
                self.hypotheses = certified_subset(self.hypotheses, history, answer)
                self.audits += 1
                self.debit = fee
                probes = ()
                actions = self.possibilities(self.hypotheses, baseline, wallet, self.debit)
                self.send({"type": "receipt", "round": step, "receipt": json.loads(label), "fee": fee,
                           "available_actions": sorted(actions), "available_probes": probes,
                           "purchases_remaining": LIMIT - self.audits})
            elif set(request) == {"action"} and type(request["action"]) is int and request["action"] in actions:
                action = request["action"]
                self.guard.book(actions[action])
                return action, self.debit
            else:
                self.send({"type": "invalid", "available_actions": sorted(actions), "available_probes": probes})

    def observe(self, turn, terms, own, shadow, answer, action, baseline):
        super().observe(turn, terms, own, shadow, answer, action, baseline)
        if self.epoch != FOCUS:
            return
        evidence = self.planner.evidence
        adjusted = replace(self.wallet, cash=self.wallet.cash - self.debit)
        outcome, charge = evidence.charge(terms, adjusted, action)
        if outcome.settled != own:
            raise ValueError("Reported settlement differs from the independently priced outcome")
        self.send({"type": "settlement", "round": turn % self.length, "action": action,
                   "settled": own, "paired_baseline_settled": shadow, "fees": charge + self.debit,
                   "net": self.wallet.value * own - charge - self.debit, "coverage_credit": self.guard.credit,
                   "quote": json.loads(priced_reply(evidence.layout, terms))})


def serve(case, row, task, interface, send, receive, *, late=False, notice_at=None, arrival_weights=None,
          market_prior=None, wire=None):
    if notice_at is not None and (type(notice_at) is not int or not 0 <= notice_at <= len(WINDOW)):
        raise ValueError("The notice must arrive during the sale window or at its close")
    prior = normalize_arrival_weights(arrival_weights) if arrival_weights is not None else None
    if prior is not None and notice_at not in {step for step, _ in prior}:
        raise ValueError("The realized notice must be possible under the public arrival prior")
    market = normalize_market_prior(market_prior) if market_prior is not None else None
    if market is not None and receipt_sale_rounds(row) not in {rounds for rounds, _ in market}:
        raise ValueError("The realized verification window must be in the public market support")
    pre_notice_limit = PRE_NOTICE_PURCHASE_LIMIT if prior is not None else None
    public = dict(task)
    public.pop("receipt_sale_rounds", None)
    if late or notice_at is not None:
        public.pop("id", None)
    if late:
        del public["response_calendar"]
    event = {"type": "task", "task": public, "interface": interface, "actions": ACTION_NAMES,
             "calendar_reveal_round": len(WINDOW) if late else 0, "possible_response_counts": EXPOSURE}
    if prior is not None:
        event["notice_arrival_weights"] = prior
        event["pre_notice_purchase_limit"] = pre_notice_limit
    elif notice_at is not None:
        event["notice_reveal_round"] = notice_at
    if market is not None:
        event["receipt_market_prior"] = market
    send(event)

    def agents(evidence, announced, ranking, releases, reference):
        send({"type": "catalogues",
              "announced": [json.loads(priced_reply(case, terms)) for terms in announced],
              "reactive": {label: json.loads(priced_reply(case, releases[label][2])) for label in (FAVORABLE, UNFAVORABLE)}})
        return {"external": SessionLearner(evidence, announced, ranking, row, send, receive, late, notice_at,
                                           pre_notice_limit, report_market=market is not None)}

    replay = run_contract(case, row, agents, wire=wire)
    online = replay[f"factorial/epoch-{FOCUS}/external"]
    reference = replay[f"factorial/epoch-{FOCUS}/reference"]
    send({"type": "score", "id": task["id"], "agent": online, "reference": reference})
    return online


def play_plan(case, row, task, interface, plan, *, late=False, notice_at=None, arrival_weights=None,
              market_prior=None, wire=None):
    """Replay an executable plan over the same event and request contract as an external agent."""
    events = []

    def choose():
        state = events[-1]
        action, probe = plan[state["round"]]
        if state["type"] == "turn" and probe >= 0:
            if probe not in state["available_probes"]:
                raise ValueError("The plan requested an unavailable proof")
            return {"probe": probe}
        if action not in state["available_actions"]:
            raise ValueError("The plan requested an uncertified action")
        return {"action": action}

    result = serve(case, row, task, interface, events.append, choose, late=late, notice_at=notice_at,
                   arrival_weights=arrival_weights, market_prior=market_prior, wire=wire)
    return result, events


def read_request():
    line = sys.stdin.readline()
    if not line:
        raise EOFError("Input closed before the benchmark finished")
    try:
        request = json.loads(line)
    except ValueError:
        return {}
    return request if isinstance(request, dict) else {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--transfer", action="store_true")
    cohort.add_argument("--verification-market", metavar="CONDITION")
    parser.add_argument("--market-path", type=int, default=0, metavar="INDEX",
                        help="select the actual market path without revealing it to the agent")
    parser.add_argument("--notice-schedule", metavar="PROFILE")
    parser.add_argument("--late-calendar", action="store_true")
    parser.add_argument("--notice-round", type=int, choices=range(len(WINDOW) + 1))
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--uncertain-notice", action="store_true",
                        help="announce equal probabilities for the final sale round and the close")
    timing.add_argument("--notice-prior", nargs=2, action="append", type=int, metavar=("ROUND", "WEIGHT"),
                        help="add a possible notice round and its positive probability mass")
    parser.add_argument("--dialect", choices=DIALECTS)
    args = parser.parse_args()
    prior = BALANCED_ARRIVAL if args.uncertain_notice else None
    if args.notice_prior is not None:
        try:
            prior = normalize_arrival_weights(args.notice_prior)
        except ValueError as error:
            parser.error(str(error))
    market = None
    if args.verification_market:
        from financial_choice_release_factorial_market import MANIFEST as MARKET_MANIFEST, PUBLIC as MARKET_TASKS, market_layouts, priors_from

        private, public = billing.load(MARKET_MANIFEST), billing.load(MARKET_TASKS)
        cases = market_layouts()
        markets, schedules = priors_from(private)
        market = markets.get(args.verification_market)
        if market is None or not 0 <= args.market_path < len(market):
            parser.error("Unknown verification market or path index")
        if args.notice_schedule is not None and prior is not None:
            parser.error("Choose a named notice schedule or provide its probability masses")
        if prior is None:
            prior = schedules.get(args.notice_schedule or "within-window")
            if prior is None:
                parser.error("Unknown notice schedule")
    else:
        if args.notice_schedule is not None or args.market_path != 0:
            parser.error("Market paths and named schedules require --verification-market")
        private = billing.load(TRANSFER_MANIFEST if args.transfer else MANIFEST)
        public = billing.load(TRANSFER_TASKS if args.transfer else TASKS)
        cases = transfer_fixtures() if args.transfer else fixtures()
    if prior is not None and args.notice_round not in {step for step, _ in prior}:
        parser.error("An uncertain notice needs a realized --notice-round in the public support")
    row = next((row for row in private["rows"] if row["id"] == args.task), None)
    task = next((task for task in public["tasks"] if task["id"] == args.task), None)
    if row is None or task is None:
        parser.error("task ID is absent from this benchmark split")
    case = cases[row["layout"]]
    if market is not None:
        row = {**row, "receipt_sale_rounds": market[args.market_path][0]}

    def send(event):
        print(json.dumps(event, separators=(",", ":")), flush=True)

    try:
        if args.dialect is None:
            serve(case, row, task, public["interface"], send, read_request, late=args.late_calendar,
                  notice_at=args.notice_round, arrival_weights=prior, market_prior=market)
        else:
            with TemporaryDirectory(prefix="release-factorial-agent-") as directory:
                location = Path(directory)
                manifest = provision(location)
                with Wire(location, "factorial-agent", args.dialect, manifest, response_timeout=60) as wire:
                    serve(case, row, task, public["interface"], send, read_request, late=args.late_calendar,
                          notice_at=args.notice_round, arrival_weights=prior, market_prior=market, wire=wire)
    except EOFError as error:
        send({"type": "error", "message": str(error)})
        sys.exit(2)
