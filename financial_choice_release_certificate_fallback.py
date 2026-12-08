"""Reconsider a low-score stop when a receipt can change certified execution."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from financial_choice_client import Wire
from financial_choice_release_belief import (
    CALIBRATION, FAVORABLE, TARGET, UNFAVORABLE, calibration_receipt, release_stream, replay, truth_table,
)
from financial_choice_release_frontier import encode
from financial_choice_release_opportunity_gate import SETTLEMENT_KEYS, briefing_weights, estimate, geometry, panel
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_prior_execution import FAMILY
from financial_choice_release_priors import CODE, HOLDOUT_OUT, RULES
from financial_choice_release_receipt_policy import (
    FOCUS, FOLLOW_CLOSE, LENGTH, MISSTOP, OUT as TRAINED, PREFIX, STYLES, TEST_RULES, FirstReceipt,
    features, first_choice,
)
from financial_choice_release_receipt_trust import menu
from financial_choice_release_value import REACTION_RATE, STATE_COUNT, Forecast, partition_queries
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_certificate_fallback.json"
WITNESS = ROOT / "financial_choice_release_certificate_fallback_witness.json"
NATIVE = ROOT / "financial_choice_release_certificate_fallback_native.json"
MISSED = ROOT / "financial_choice_release_certificate_fallback_missed.json"
MISSED_NATIVE = ROOT / "financial_choice_release_certificate_fallback_missed_native.json"
RESCUED = ROOT / "financial_choice_release_certificate_fallback_rescued.json"
RESCUED_NATIVE = ROOT / "financial_choice_release_certificate_fallback_rescued_native.json"
LIQUIDITY = ROOT / "financial_choice_release_certificate_fallback_liquidity.json"
EXPOSURE = ROOT / "financial_choice_release_certificate_fallback_exposure.json"
EXPOSURE_NATIVE = ROOT / "financial_choice_release_certificate_fallback_exposure_native.json"
MARGIN = 0.25
LOOKAHEAD = 6
TEST_SEEDS = (4, 5)
ARMS = ("learned", "always", "band", "certificate", "tail")


class ResponseEconomics(Forecast):
    """Keep economic probabilities fixed while comparing two proof supports."""

    def __init__(self, evidence, announced, ranking, releases, reference, fee, response, observations=()):
        self.response = response
        self.external = None
        if observations:
            reactive_quotes = releases[FAVORABLE][2], releases[UNFAVORABLE][2]
            mass = Counter(quote for _, quote in observations)
            for history, _ in observations:
                favorable = sum(rule.bit(history) for rule in response) / len(response)
                mass[reactive_quotes[0]] -= REACTION_RATE * favorable
                mass[reactive_quotes[1]] -= REACTION_RATE * (1 - favorable)
            prior = Counter(announced)
            self.external = {quote: max(0.0, mass[quote]) + prior[quote] for quote in dict.fromkeys((*prior, *mass))}
        super().__init__(evidence, announced, ranking, releases, reference, fee, horizon=LOOKAHEAD, histories=())

    def favorable(self, _belief):
        return super().favorable(self.response)

    def _rewards(self, wallet):
        good, bad, external = super()._rewards(wallet)
        if self.external is not None:
            external = np.average([[self.evidence.prediction(quote, wallet, action)[0] for action in range(ABSTAIN + 1)]
                                   for quote in self.external], axis=0, weights=list(self.external.values()))
        return good, bad, external


class Fallback(FirstReceipt):
    def __init__(self, evidence, announced, ranking, first, score, economics, *, tail=False, length=LENGTH,
                 lookahead=LOOKAHEAD, all_stops=False, feedback=False):
        super().__init__(evidence, announced, ranking, first, self.follow_score, length=length)
        self.score, self.economics, self.tail = score, economics, tail
        self.lookahead = lookahead
        self.all_stops = all_stops
        self.feedback = feedback
        self.observations = deque(maxlen=8)
        self.checks = []

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.observations.clear()

    def observe(self, turn, terms, own, shadow, answer, action, baseline):
        if self.feedback and self.epoch == self.focus:
            self.observations.append((self.own, terms))
        super().observe(turn, terms, own, shadow, answer, action, baseline)

    def follow_score(self, receipt):
        self.predicted = self.score(receipt)
        return self.predicted > 0

    def strength(self, query, branches, wallet, baseline, fee, turns):
        # Compare purchase and no purchase in the same response model.
        gains = []
        cell = min(self.guard.credit // TARGET.numerator, LOOKAHEAD), self.own * STATE_COUNT + self.reference
        for group in branches:
            model = self.economics(group, tuple(self.observations))
            blind = model.action_max(self.hypotheses, wallet, baseline, 0, turns - 1, 0)[cell]
            informed = model.action_max(group, wallet, baseline, fee, turns - 1, 0)[cell]
            gains.append(float(informed - blind))
        average = sum(len(group) * gain for group, gain in zip(branches, gains, strict=True)) / len(self.hypotheses)
        premium = min(max(0, *gains), fee) if self.tail else 0
        return average + premium, average, gains, query

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        if (self.epoch == self.focus and self.audits == 1 and not self.enabled and
                (self.all_stops or -MARGIN * fee <= self.predicted <= 0) and
                turn % self.length < FOLLOW_CLOSE and wallet.cash >= fee):
            turns = min(self.lookahead, self.end - turn)
            scored = []
            for query, no, yes in partition_queries(self.hypotheses, menu()):
                legal = tuple(self.possibilities(group, baseline, wallet, fee) for group in (no, yes))
                if all(legal):
                    strength = self.strength(query, (no, yes), wallet, baseline, fee, turns)
                    scored.append((strength, (no, yes), legal))
            if scored:
                res, groups, legal = max(scored, key=lambda candidate: (candidate[0][0], -candidate[0][3]))
                score, mean, gains, query = res
                self.checks.append({"turn": turn % self.length, "model_score": self.predicted, "probe": query,
                                    "score": score, "mean": mean, "by_answer": gains, "bought": score > 1e-9})
                if score > 1e-9:
                    label = read(f"{CALIBRATION}-{query}")
                    answer = calibration_receipt(label, stream, self.epoch, turn, query)
                    self.hypotheses = groups[answer]
                    self.audits += 1
                    # Use the same execution policy as the always-continue comparator.
                    values = self.planner.values(replace(wallet, cash=wallet.cash - fee))
                    action = max(legal[answer], key=lambda option: (values[option], -option))
                    self.guard.book(legal[answer][action])
                    return action, fee
        return super().choose_calibration(stream, turn, baseline, wallet, fee, read)


def _row(scores, arm):
    return {key: scores[f"fallback/epoch-{FOCUS}/{arm}"][key] for key in SETTLEMENT_KEYS}


def compare(case, rule, fee, seed, style, cards, model, *,
            wire=None, lookahead=LOOKAHEAD, all_stops=False, feedback=False, stream_source=release_stream):
    rules = (*PREFIX, rule)
    weights = briefing_weights(cards, rules, FOCUS, style == "stale")
    agents = {}

    def make_agents(evidence, announced, ranking, releases, reference):
        compiled = geometry(evidence, announced, ranking, releases, reference, LENGTH, fee)
        entry = {}
        bank = {}

        def first(credit):
            entry["credit"] = credit
            view = {"first": {str(h): features(compiled, weights, credit, h) for h in menu()}}
            return first_choice(model, view)

        def score(receipt):
            return estimate(model["follow"], features(compiled, weights, entry["credit"], receipt["probe"], receipt))

        def economics(group, observed):
            key = group, observed
            if key not in bank:
                bank[key] = ResponseEconomics(evidence, announced, ranking, releases, reference, fee, group, observed)
            return bank[key]

        for arm, follow in (("learned", lambda receipt: score(receipt) > 0), ("always", lambda receipt: True),
                            ("band", lambda receipt: score(receipt) >= -MARGIN * fee)):
            agents[arm] = FirstReceipt(evidence, announced, ranking, first, follow)
        agents["certificate"] = Fallback(evidence, announced, ranking, first, score, economics,
                                         lookahead=lookahead, all_stops=all_stops, feedback=feedback)
        agents["tail"] = Fallback(evidence, announced, ranking, first, score, economics, tail=True,
                                  lookahead=lookahead, all_stops=all_stops, feedback=feedback)
        return agents

    scores = replay((case,), profiles=("fallback",), seed=seed, length=LENGTH, audit_fee=fee, public_rate=0,
                    family=FAMILY, regimes={"fallback": rules}, by_epoch=True, make_agents=make_agents, wire=wire,
                    stream_source=stream_source)
    common = agents["learned"].records.get(FOCUS)
    if any(agent.records.get(FOCUS) != common for agent in agents.values()):
        raise ValueError("Comparing fallback policies changed the first paid evidence")
    return {"receipt": common, "summary": {arm: _row(scores, arm) for arm in ARMS},
            "checks": {arm: agents[arm].checks for arm in ("certificate", "tail")}}


def witness(cases, cards, learned, frozen, *, native=False, lookahead=LOOKAHEAD, feedback=False):
    key = frozen["case"]
    case = next(case for case in cases if case.case.name == key["case"])
    model = learned["models"][case.case.group]

    def check(wire=None):
        result = compare(case, RULES[key["rule"]], key["fee"], key["seed"], "stale", cards, model,
                         wire=wire, lookahead=lookahead, feedback=feedback)
        for arm in ("learned", "always"):
            expected = frozen["result"]["summary"]["learned" if arm == "learned" else "learned-follow"]
            if any(value != expected[k] for k, value in result["summary"][arm].items()):
                raise ValueError("The original continuation contrast no longer agrees with its witness")
        return result

    result = check()
    if native:
        verify_native(check, result)
    return {"case": key, "result": result}


def verify_native(check, result):
    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"certificate-fallback-{dialect}", dialect, public, response_timeout=60) as wire:
            return check(wire)

    with TemporaryDirectory(prefix="certificate-fallback-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        if any(job.result() != result for job in jobs):
            raise ValueError("Two signed implementations disagreed on the fallback comparison")


def independent_cases(trained):
    earlier = {row["case"] for row in trained["decisions"]}
    return tuple(case for case in panel(4) if case.case.name not in earlier)


def evaluate(cases, cards, learned, *, rules=TEST_RULES, seeds=TEST_SEEDS, fees=(1, 2),
             lookahead=LOOKAHEAD, all_stops=False, feedback=False):
    rows, summary = [], defaultdict(Counter)
    for case, rule, seed, fee, style in product(cases, rules, seeds, fees, STYLES):
        model = learned["models"][case.case.group]
        result = compare(case, rule, fee, seed, style, cards, model,
                         lookahead=lookahead, all_stops=all_stops, feedback=feedback)
        rows.append({"case": case.case.name, "family": case.case.group, "rule": CODE[truth_table(rule)],
                     "seed": seed, "fee": fee, "condition": style, **result})
        base = result["summary"]["learned"]
        for arm, observed in result["summary"].items():
            summary[f"{style}/fee-{fee}/{arm}"].update(**observed, scopes=1, gain=observed["net"] - base["net"])
    return {"cases": [case.case.name for case in cases], "summary": summary, "rows": rows}


def independent_witness(cases, cards, learned, report, *, native=False, rescued=False):
    """Recheck a successful or missed fallback on the independent quote panel."""
    def impact(row):
        outcome = row["summary"]
        if rescued:
            return outcome["certificate"]["net"] - outcome["learned"]["net"]
        return outcome["always"]["net"] - outcome["tail"]["net"]

    if rescued:
        examples = [row for row in report["rows"] if impact(row) > 0 and
                    any(check["bought"] for check in row["checks"]["certificate"])]
    else:
        examples = [row for row in report["rows"] if row["checks"]["tail"] and
                    not any(check["bought"] for check in row["checks"]["tail"]) and impact(row) > 0]
    if not examples:
        return {"examples_matching_contrast": 0, "contrast": "rescued" if rescued else "missed"}
    row = max(examples, key=impact)
    case = next(case for case in cases if case.case.name == row["case"])

    def check(wire=None):
        return compare(case, RULES[row["rule"]], row["fee"], row["seed"], row["condition"], cards,
                       learned["models"][row["family"]], wire=wire, all_stops=True)

    result = check()
    if any(row[field] != value for field, value in result.items()):
        raise ValueError("Independent replay changed the frozen missed opportunity")
    if native:
        verify_native(check, result)
    return {"examples_matching_contrast": len(examples), "contrast": "rescued" if rescued else "missed",
            "case": {k: row[k] for k in ("case", "family", "rule", "fee", "seed", "condition")},
            "net_difference": impact(row), "result": result}


def controlled_suffix(case, seed, length, count):
    """Change only which remaining publications respond to operations."""
    first = FOCUS * length + FOLLOW_CLOSE
    order = list(range(first, (FOCUS + 1) * length))
    Random(f"certificate-exposure-{case.case.name}-{seed}").shuffle(order)
    enabled = set(order[:count])
    for turn, epoch, wallet, headline, reactive in release_stream(case, seed, length):
        yield turn, epoch, wallet, headline, reactive if turn < first else turn in enabled


def exposure(cases, cards, learned, frozen, *, native=False):
    key = frozen["case"]
    case = next(c for c in cases if c.case.name == key["case"])
    rule = RULES[key["rule"]]
    model = learned["models"][case.case.group]
    original = frozen["result"]
    remaining = LENGTH - FOLLOW_CLOSE
    outcomes = {}

    def check(count, wire=None):
        def tape(layout, seed, length):
            return controlled_suffix(layout, seed, length, count)

        result = compare(case, rule, key["fee"], key["seed"], key["condition"], cards, model, wire=wire,
                         all_stops=True, stream_source=tape)
        if result["receipt"] != original["receipt"] or result["checks"] != original["checks"]:
            raise ValueError("The exposure stress altered the procurement prefix")
        return result

    for count in ((0, remaining) if native else range(0, remaining + 1, 2)):
        result = check(count)
        if native:
            verify_native(lambda wire: check(count, wire), result)
        outcomes[str(count)] = result["summary"]
    return {"case": key, "outcomes": outcomes, "controlled_remaining_rounds": remaining,
            "natural_exposure": original["summary"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--myopic", action="store_true")
    parser.add_argument("--all-stops", action="store_true")
    parser.add_argument("--forecast-feedback", action="store_true")
    parser.add_argument("--missed", action="store_true")
    parser.add_argument("--rescued", action="store_true")
    parser.add_argument("--liquidity", action="store_true")
    parser.add_argument("--exposure", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    learned = billing.load(TRAINED)
    cards = billing.load(HOLDOUT_OUT)["cards"]
    lookahead = 1 if args.myopic else LOOKAHEAD
    if args.exposure:
        result = exposure(independent_cases(learned), cards, learned, billing.load(RESCUED_NATIVE), native=args.native)
        destination, summary = EXPOSURE_NATIVE if args.native else EXPOSURE, result
    elif args.liquidity:
        excluded = {row["case"] for row in learned["decisions"]}
        cases = tuple(case for case in panel(8) if case.case.group == "liquidity" and case.case.name not in excluded)
        result = evaluate(cases, cards, learned, seeds=(6, 7), fees=(1,), lookahead=lookahead,
                          all_stops=True, feedback=args.forecast_feedback)
        destination, summary = LIQUIDITY, result["summary"]
    elif args.missed or args.rescued:
        all_stops_path = OUT.with_stem(f"{OUT.stem}_all_stops")
        result = independent_witness(independent_cases(learned), cards, learned, billing.load(all_stops_path),
                                     native=args.native, rescued=args.rescued)
        if args.rescued:
            destination = RESCUED_NATIVE if args.native else RESCUED
        else:
            destination = MISSED_NATIVE if args.native else MISSED
        summary = result
    elif args.witness or args.native:
        result = witness(panel(2), cards, learned, billing.load(MISSTOP), native=args.native,
                         lookahead=lookahead, feedback=args.forecast_feedback)
        destination = NATIVE if args.native else WITNESS
        summary = result
    else:
        result = evaluate(independent_cases(learned), cards, learned, lookahead=lookahead,
                          all_stops=args.all_stops, feedback=args.forecast_feedback)
        destination = OUT
        summary = result["summary"]
    if args.myopic:
        destination = destination.with_stem(f"{destination.stem}_myopic")
    if args.all_stops and not (args.witness or args.native or args.missed or args.rescued or args.liquidity):
        destination = destination.with_stem(f"{destination.stem}_all_stops")
    if args.forecast_feedback:
        destination = destination.with_stem(f"{destination.stem}_feedback")
    save_or_check(destination, result, args.record)
    print(encode(summary))
