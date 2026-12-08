"""Learn which supplier transitions permit a coverage-preserving action."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_coverage import suite
from financial_choice_release_dominance import greatest_simulation
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_leases import Planner, TARGET, UPPER, comparable, paid_case, release_stream
from financial_choice_release_option_native import layouts
from financial_choice_release_partial import DOMINATES, EQUAL
from financial_choice_release_policy_learning import ABSTAIN, BUY
from financial_choice_release_reactive import footprint
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_belief.json"
FILINGS = ROOT / "financial_choice_release_belief_filings.json"
NATIVE = ROOT / "financial_choice_release_belief_native.json"
CALIBRATION_OUT = ROOT / "financial_choice_release_belief_calibration.json"
CALIBRATION_FILINGS = ROOT / "financial_choice_release_belief_calibration_filings.json"
CALIBRATION_NATIVE = ROOT / "financial_choice_release_belief_calibration_native.json"
MASK = (1 << UPPER) - 1
PROVENANCE = "release-provenance"
CALIBRATION = "isolated-history"
FAVORABLE = "unlisted-reissued"
UNFAVORABLE = "unlisted-withdrawn"
MODES = ("same-footprint", "passive", "disagreement", "decision", "known")
CALIBRATION_MODES = ("calibration-disagreement", "calibration-decision")
MAX_AUDITS = 3
KINDS = ("any", "all", "odd")


@dataclass(frozen=True)
class Rule:
    horizon: int
    kind: str
    quiet: bool

    def bit(self, history):
        count = (history & ((1 << self.horizon) - 1)).bit_count()
        triggered = {"any": count > 0, "all": count == self.horizon, "odd": count % 2 == 1}[self.kind]
        return triggered != self.quiet

    def terms(self, history, exogenous, reactive):
        return (FAVORABLE if self.bit(history) else UNFAVORABLE) if reactive else exogenous


@cache
def truth_table(rule):
    return tuple(rule.bit(history) for history in range(MASK + 1))


def candidate_rules():
    by_behavior = {}
    for spec in product((1, 2, 4), KINDS, (False, True)):
        rule = Rule(*spec)
        by_behavior.setdefault(truth_table(rule), rule)
    return tuple(by_behavior.values())


FAMILY = candidate_rules()
REGIMES = {
    "stable-shape": (Rule(1, "any", True), Rule(4, "any", True), Rule(2, "any", True)),
    "shape-and-sign": (Rule(2, "all", False), Rule(4, "odd", True), Rule(2, "any", False)),
}


def shifted(state, read):
    return ((state << 1) | read) & MASK


@cache
def simulation(rule, ranking):
    table = truth_table(rule)
    good_over_bad, bad_over_good = ranking

    def dominates(own, reference):
        a, b = table[own], table[reference]
        return a == b or (good_over_bad if a else bad_over_good)

    return greatest_simulation(range(MASK + 1), shifted, dominates)


@cache
def rights(hypotheses, ranking, own, reference, base_read):
    next_ref = shifted(reference, base_read)
    tables = tuple(truth_table(rule) for rule in hypotheses)
    relations = tuple(simulation(rule, ranking) for rule in hypotheses)
    if any((own, reference) not in order for order in relations):
        raise ValueError("The current history pair lost its certified settlement order")
    same = all(table[own] == table[reference] for table in tables)
    return same, tuple(all((shifted(own, read), next_ref) in r for r in relations) for read in (False, True))


def certified_subset(hypotheses, history, answer):
    if answer is None:
        return hypotheses
    candidates = tuple(rule for rule in hypotheses if truth_table(rule)[history] == answer)
    if not candidates:
        raise ValueError("Authenticated feedback is outside the declared transition family")
    return candidates


@lru_cache(maxsize=16384)
def action_relations(hypotheses, ranking, own, reference, baseline, wallet, debit):
    same, allowed = rights(hypotheses, ranking, own, reference, footprint(baseline))
    result = []
    for action in range(ABSTAIN + 1):
        if not allowed[footprint(action)]:
            continue
        minimum = wallet.fee if action == BUY else PREMIUM if action in (1, 2) else 0
        if wallet.cash - debit < minimum:
            continue
        pairs = comparable(action, baseline, wallet, debit)
        result.append((action, DOMINATES if not same and pairs == EQUAL else pairs))
    return tuple(result)


def provenance(label, stream, epoch, turn):
    version, source, revision, issued, outcome = json.loads(label)
    if (version, source, revision, issued) != (PROVENANCE, stream, epoch, turn) or (outcome is not None and type(outcome) is not bool):
        raise ValueError("The provenance receipt belongs to a different publication")
    return outcome


def calibration_receipt(label, stream, epoch, turn, history):
    scope, source, revision, issued, requested, answer = json.loads(label)
    if (scope, source, revision, issued, requested) != (CALIBRATION, stream, epoch, turn, history) or type(answer) is not bool:
        raise ValueError("The calibration receipt belongs to a different history or publication")
    return answer


@cache
def informative_queries(hypotheses, ranking, own, reference, baseline_footprint, decision):
    future = shifted(own, not baseline_footprint), shifted(reference, baseline_footprint)
    permitting = {rule for rule in hypotheses if future in simulation(rule, ranking)}
    if not permitting or len(permitting) == len(hypotheses):
        return ()
    size = len(hypotheses)
    scores = []
    for history in range(MASK + 1):
        yes = tuple(rule for rule in hypotheses if truth_table(rule)[history])
        no = tuple(rule for rule in hypotheses if not truth_table(rule)[history])
        if not yes or not no:
            continue
        if decision:
            # Expected number of still-conflicting pairs of models after a lookup.
            conflicts = sum(len(bucket) * len(permitting.intersection(bucket)) *
                            (len(bucket) - len(permitting.intersection(bucket))) for bucket in (yes, no))
            score = size * len(permitting) * (size - len(permitting)) - conflicts
        else:
            score = len(yes) * len(no)
        scores.append((score, -history))
    return tuple(-history for _, history in sorted(scores, reverse=True))


class Learner:
    def __init__(self, mode, evidence, announced, ranking):
        self.mode = mode
        self.planner = Planner(mode, evidence, announced)
        self.guard = self.planner.guard
        self.ranking = ranking

    @property
    def isolated_lookup(self):
        return self.mode in CALIBRATION_MODES

    def start(self, epoch, end, prior=FAMILY):
        self.epoch, self.end = epoch, end
        self.own = self.reference = self.audits = 0
        self.hypotheses = prior

    def possibilities(self, hypotheses, baseline, wallet, debit):
        options = action_relations(hypotheses, self.ranking, self.own, self.reference, baseline, wallet, debit)
        return {action: pairs for action, pairs in options
                if (self.mode != "same-footprint" or footprint(action) == footprint(baseline))
                and self.guard.credit + self.guard.floor(pairs) >= 0}

    def choose(self, stream, turn, baseline, wallet, audit_fee, read):
        available = self.possibilities(self.hypotheses, baseline, wallet, 0)
        values = self.planner.values(wallet)
        selected = max(available, key=lambda a: (values[a], -a))
        debit = 0
        if (self.mode in ("disagreement", "decision") and self.audits < MAX_AUDITS and len(self.hypotheses) > 1
                and wallet.cash >= audit_fee):
            parts = {answer: tuple(rule for rule in self.hypotheses if truth_table(rule)[self.own] == answer)
                     for answer in (True, False)}
            if all(parts.values()):
                parts[None] = self.hypotheses
                options = {answer: self.possibilities(h, baseline, wallet, audit_fee) for answer, h in parts.items()}
                if all(options.values()):
                    after = self.planner.values(replace(wallet, cash=wallet.cash - audit_fee))
                    # Price a short window of current action gains. This heuristic does not book future coverage.
                    gains = sum(0.65 * len(parts[answer]) / len(self.hypotheses)
                                * (max(after[a] for a in options[answer]) - values[selected])
                                for answer in (True, False))
                    expected = gains + 0.35 * (max(after[a] for a in options[None]) - values[selected])
                    if self.mode == "disagreement" or expected * min(4, self.end - turn) > audit_fee:
                        answer = provenance(read(PROVENANCE), stream, self.epoch, turn)
                        self.hypotheses = parts[answer]
                        available = options[answer]
                        selected = max(available, key=lambda a: (after[a], -a))
                        debit = audit_fee
                        self.audits += 1
        self.guard.book(available[selected])
        return selected, debit

    def calibration_queries(self, turn, baseline):
        return informative_queries(self.hypotheses, self.ranking, self.own, self.reference, footprint(baseline),
                                   self.mode == "calibration-decision")

    def choose_calibration(self, stream, turn, baseline, wallet, audit_fee, read):
        available = self.possibilities(self.hypotheses, baseline, wallet, 0)
        values = self.planner.values(wallet)
        selected = max(available, key=lambda a: (values[a], -a))
        debit = 0
        wants_change = any(values[a] > values[selected] and footprint(a) != footprint(baseline)
                           for a in range(ABSTAIN + 1))
        if wants_change and self.audits < MAX_AUDITS and wallet.cash >= audit_fee:
            for history in self.calibration_queries(turn, baseline):
                partitions = {answer: certified_subset(self.hypotheses, history, answer) for answer in (True, False)}
                options = {answer: self.possibilities(subset, baseline, wallet, audit_fee)
                           for answer, subset in partitions.items()}
                if all(options.values()):
                    receipt = read(f"{CALIBRATION}-{history}")
                    answer = calibration_receipt(receipt, stream, self.epoch, turn, history)
                    self.hypotheses = partitions[answer]
                    available = options[answer]
                    after = self.planner.values(replace(wallet, cash=wallet.cash - audit_fee))
                    selected = max(available, key=lambda a: (after[a], -a))
                    debit = audit_fee
                    self.audits += 1
                    break
        self.guard.book(available[selected])
        return selected, debit

    def observe(self, turn, terms, own, shadow, answer, action, baseline):
        self.guard.observe(turn, own=own, baseline=shadow)
        self.planner.history.append(terms)
        if self.mode != "same-footprint":
            self.hypotheses = certified_subset(self.hypotheses, self.own, answer)
        self.own = shifted(self.own, footprint(action))
        self.reference = shifted(self.reference, footprint(baseline))


def forecasts(releases, evidence):
    good, bad = (evidence.signature(releases[label][2]) for label in (FAVORABLE, UNFAVORABLE))
    ranking = tuple(all(u <= v for u, v in zip(x, y, strict=True)) for x, y in ((good, bad), (bad, good)))
    return ranking


def replay(cases, *, profiles=tuple(REGIMES), seed=0, length=36, audit_fee=1, public_rate=0.25, paired_rate=0.5,
           wire=None, calibration=False, make_agents=None, family=FAMILY, regimes=None, by_epoch=False,
           stream_source=release_stream, calibration_histories=tuple(range(MASK + 1))):
    totals = defaultdict(Counter)
    profiles_by_name = REGIMES if regimes is None else regimes

    def count(profile, mode, epoch, **outcome):
        totals[profile, mode].update(outcome)
        if by_epoch:
            totals[profile, f"epoch-{epoch}", mode].update(outcome)

    for layout in cases:
        releases, evidence, reference, _ = suite(layout, ())
        _, announced = menus(layout, full=False)
        ranking = forecasts(releases, evidence)
        for profile in profiles:
            modes = ("same-footprint", "passive", "known", *CALIBRATION_MODES) if calibration else MODES
            agents = ({mode: Learner(mode, evidence, announced, ranking) for mode in modes} if make_agents is None
                      else make_agents(evidence, announced, ranking, releases, reference))
            truth_history, credit = 0, Counter()
            stream = commitment((PROVENANCE, layout.case.name, profile, seed, length, audit_fee, public_rate, paired_rate))
            grader = Random(f"provenance-censor-{layout.case.name}-{seed}")
            for turn, epoch, wallet, exogenous, reactive in stream_source(layout, seed, length):
                truth = profiles_by_name[profile][epoch]
                if turn % length == 0:
                    truth_history = 0
                    for mode, agent in agents.items():
                        agent.start(epoch, (epoch + 1) * length, (truth,) if mode == "known" else family)
                report_proof, paired = grader.random() < public_rate, grader.random() < paired_rate
                sale_menu = (calibration_histories(epoch, turn % length)
                             if callable(calibration_histories) else calibration_histories)
                baseline = reference.decide("announced", wallet)
                base_tag = truth.terms(truth_history, exogenous, reactive)
                _, shadow, base_fee, _ = paid_case(wire, layout, evidence, f"{profile}-{seed}-reference", turn,
                                                   releases[base_tag][2], announced, wallet, {}, audit_fee,
                                                   lambda read: (baseline, 0))
                count(profile, "reference", epoch, rounds=1, settled=shadow, fees=base_fee, net=wallet.value * shadow - base_fee)
                for mode, agent in agents.items():
                    tag = truth.terms(agent.own, exogenous, reactive)
                    terms = releases[tag][2]
                    proof = truth.bit(agent.own) if reactive else None
                    if agent.isolated_lookup:
                        offers = {f"{CALIBRATION}-{h}": encode((CALIBRATION, stream, epoch, turn, h, truth_table(truth)[h]))
                                  for h in sale_menu}
                        choose = agent.choose_calibration
                    else:
                        offers = {PROVENANCE: encode((PROVENANCE, stream, epoch, turn, proof))}
                        choose = agent.choose
                    action, settled, fees, paid = paid_case(
                        wire, layout, evidence, f"{profile}-{seed}-{mode}", turn, terms, announced, wallet,
                        offers, audit_fee, lambda read: choose(stream, turn, baseline, wallet, audit_fee, read),
                    )
                    agent.observe(turn, terms, settled, shadow if paired else None, proof if report_proof else None, action, baseline)
                    credit[mode] += TARGET.denominator * settled - TARGET.numerator * shadow
                    if not 0 <= agent.guard.credit <= credit[mode]:
                        raise ValueError("Partial feedback produced an invalid lower bound on coverage")
                    if (settled, shadow) not in agent.guard.rows[turn]:
                        raise ValueError("The independently settled pair is outside the certified set")
                    if truth_table(truth) not in tuple(truth_table(h) for h in agent.hypotheses):
                        raise ValueError("The trusted transition was removed by observed evidence")
                    audit = PROVENANCE in paid or any(name.startswith(CALIBRATION) for name in paid)
                    count(profile, mode, epoch,
                        rounds=1, settled=settled, fees=fees, net=wallet.value * settled - fees, audited=audit,
                        audit_fees=audit_fee * audit, reactive_audits=audit and (reactive or agent.isolated_lookup),
                        paired_feedback=paired,
                        cross=footprint(action) != footprint(baseline), shifted_release=tag != base_tag,
                        unresolved=len(agent.hypotheses) > 1, candidates=len(agent.hypotheses),
                        prefix_breach=credit[mode] < 0,
                    )
                truth_history = shifted(truth_history, footprint(baseline))
    return {"/".join(key): row for key, row in totals.items()}


def offline(cases, calibration=False):
    summaries = {}
    fees = (1,) if calibration else (0, 1)
    for fee, rate in product(fees, (0.0, 0.25)):
        totals = defaultdict(Counter)
        for seed in range(2):
            for key, result in replay(cases, seed=seed, audit_fee=fee, public_rate=rate, calibration=calibration).items():
                totals[key].update(result)
        summaries[f"fee-{fee}/public-{rate:g}"] = totals
    return {"layouts": len(cases), "seeds": 2, "summary": summaries}


def signed(root, dialect, cases, calibration):
    public = provision(root)
    with Wire(root, f"release-provenance-{dialect}", dialect, public, response_timeout=60) as wire:
        return replay(cases, length=24, public_rate=0.0, wire=wire, calibration=calibration)


def native(calibration=False):
    cases = (next(layouts()), next(filing_layouts()))
    with TemporaryDirectory(prefix="signed-release-provenance-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed, Path(scratch) / dialect, dialect, cases, calibration) for dialect in DIALECTS]
        first, second = (future.result() for future in futures)
    if first != second or first != replay(cases, length=24, public_rate=0.0, calibration=calibration):
        raise ValueError("Signed receipts and independent replay disagree on provenance")
    return {"cases": [layout.case.name for layout in cases], "summary": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.native:
        report, destination = native(args.calibration), CALIBRATION_NATIVE if args.calibration else NATIVE
    else:
        cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
        report = offline(cases, args.calibration)
        destination = ((CALIBRATION_FILINGS if args.filings else CALIBRATION_OUT) if args.calibration else
                       (FILINGS if args.filings else OUT))
    save_or_check(destination, report, args.record)
    print(encode(report["summary"]))
