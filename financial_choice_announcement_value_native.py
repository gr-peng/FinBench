"""Measure the value of buying a version check before a proof eviction."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from financial_choice_announcement_check import CheckMarket, authenticated_branch, authenticated_price
from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_announcement_native import Contract
from financial_choice_semantic_proof_archive_native import execute
from financial_choice_semantic_proof_history_native import panel
from financial_choice_semantic_proof_retention_native import PAIR_LIMITS, TAPE, fixed_issuance
from financial_choice_supplier import DIALECTS, provision

MATRIX = ROOT / "financial_choice_announcement_value_matrix_native.json"
OFFLINE = ROOT / "financial_choice_announcement_value_offline_native.json"
ONLINE = ROOT / "financial_choice_announcement_value_online_native.json"
CONTINUATION = ROOT / "financial_choice_announcement_value_continuation_native.json"
HOLDOUT = ("reserve-1", "settlement-1", "filing-16", "filing-22", "filing-28", "filing-34")
MODES = ("skip", "fixed", "entropy", "switch", "value", "oracle")
ABSTAIN = 2
WALLET_CAP = 256


@dataclass(frozen=True)
class Decision:
    workflow: str
    sources: tuple
    targets: tuple
    features: tuple
    savings: tuple
    probabilities: tuple


def fingerprint(trial, roles):
    return sha256(Contract.published(trial, roles).signature).hexdigest()


def collect(root, order, *, capture=None, public_key=None):
    catalogue = {name: (name, family, trial) for name, family, trial in panel()}
    snapshots = [] if capture is None else capture
    events = fixed_issuance(root, order, [catalogue[name] for name in HOLDOUT], capture=snapshots, public_key=public_key)
    return {"events": events, "contracts": [fingerprint(trial, roles) for trial, roles, _ in snapshots]}


def matrix():
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="release-check-labels-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(collect, Path(scratch) / order[0], order) for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Release-check labels depended on the first tool interface")
    return first


def class_of(comparison):
    return int(comparison["public_resources"]) + int(comparison["public_scope"])


def train(events):
    """Estimate signed savings using only public compatibility classes on development workflows."""
    values = defaultdict(list)
    for event in events:
        for comparison in event["comparisons"]:
            values[class_of(comparison)].append(event["planning"] - comparison["planning"])
    return {level: Fraction(sum(samples), len(samples)) for level, samples in values.items()}


def menus(evidence):
    events, contracts = evidence["events"], evidence["contracts"]
    by_workflow = defaultdict(list)
    by_source = [{row["source"]: row for row in event["comparisons"]} for event in events]
    for index, event in enumerate(events):
        by_workflow[event["workflow"]].append(index)
    for workflow, versions in by_workflow.items():
        for a, b, first, second in combinations(versions, 4):
            if contracts[first] == contracts[second]:
                continue
            pairs = [[by_source[t][s] for s in (a, b)] for t in (first, second)]
            features = tuple(tuple(class_of(row) for row in pair) for pair in pairs)
            values = tuple(tuple(events[t]["planning"] - row["planning"] for row in pair) + (0,)
                           for t, pair in zip((first, second), pairs, strict=True))
            # Use both balanced and asymmetric priors, shared across treatments.
            probabilities = ((2, 2), (3, 1), (1, 3))[(a + b + first + second) % 3]
            yield Decision(workflow, (a, b), (first, second), features, values, probabilities)


def expected(values, probabilities):
    total = Fraction(sum(probabilities))
    return tuple(sum(p * row[i] for p, row in zip(probabilities, values, strict=True)) / total
                 for i in range(len(values[0])))


def best(values):
    return max(range(len(values)), key=lambda i: (values[i], i == ABSTAIN, -i))


def value_of_check(values, probabilities):
    with_check = sum(p * max(row) for p, row in zip(probabilities, values, strict=True)) / Fraction(sum(probabilities))
    return with_check - max(expected(values, probabilities))


def prediction(decision, model):
    return tuple(tuple(model.get(level, 0) for level in features) + (0,) for features in decision.features)


def policy(mode, probabilities, values, fee):
    gain = value_of_check(values, probabilities)
    buy = ((mode == "fixed") or (mode == "entropy" and min(probabilities) == 2)
           or (mode == "switch" and gain > 0) or (mode in ("value", "oracle") and gain > fee))
    return buy, best(expected(values, probabilities)), tuple(best(row) for row in values)


def study(evidence, model):
    totals, divergence, labels = defaultdict(Counter), Counter(), defaultdict(Counter)
    for decision in menus(evidence):
        predicted = prediction(decision, model)
        actual_gain = value_of_check(decision.savings, decision.probabilities)
        estimated_gain = value_of_check(predicted, decision.probabilities)
        divergence.update(menus=1, action_conflicts=int(actual_gain > 0), predicted_conflicts=int(estimated_gain > 0),
                          detected_conflicts=int(actual_gain > 0 and estimated_gain > 0))
        labels[decision.workflow].update(menus=1, action_conflicts=int(actual_gain > 0))
        for fee in (0, 1, 2, 4):
            for mode in MODES:
                values = decision.savings if mode == "oracle" else predicted
                buy, fallback, contingent = policy(mode, decision.probabilities, values, fee)
                for branch, weight in enumerate(decision.probabilities):
                    chosen = contingent[branch] if buy else fallback
                    saving = decision.savings[branch][chosen]
                    totals[fee, mode].update(planning_saved=weight * saving, reads=weight * int(buy),
                                             ticks=weight * fee * int(buy), net=weight * (saving - fee * int(buy)))
    return {"training_means": {level: [value.numerator, value.denominator] for level, value in model.items()},
            "diagnostics": divergence, "by_workflow": labels,
            "quarters": {str(fee): {mode: totals[fee, mode] for mode in MODES} for fee in (0, 1, 2, 4)}}


def optimal_suffix(events, path, sources):
    """Allow immediate fallback and replacement once each version is independently signed."""
    comparisons = [{row["source"]: row["planning"] for row in events[target]["comparisons"]} for target in path]

    @cache
    def solve(offset, held):
        if offset == len(path):
            return 0
        target = path[offset]
        fresh = events[target]["planning"]
        saving = max(0, fresh - comparisons[offset].get(held, fresh))
        return saving + max(solve(offset + 1, held), solve(offset + 1, target))

    return tuple(solve(0, source) for source in sources)


def continuation(evidence):
    events = evidence["events"]
    results, totals = [], Counter()
    for decision in menus(evidence):
        later = tuple(i for i in range(max(decision.targets) + 1, len(events))
                      if events[i]["workflow"] == decision.workflow)
        paths = tuple((target, *later) for target in decision.targets)
        sources = (*decision.sources, None)
        immediate = tuple(optimal_suffix(events, path[:1], sources) for path in paths)
        extended = tuple(optimal_suffix(events, path, sources) for path in paths)
        immediate_gain = value_of_check(immediate, decision.probabilities)
        continued_gain = value_of_check(extended, decision.probabilities)
        totals.update(menus=1, with_suffix=int(bool(later)), immediate_positive=int(immediate_gain > 0),
                      continued_positive=int(continued_gain > 0),
                      strengthened=int(continued_gain > immediate_gain),
                      weakened=int(continued_gain < immediate_gain),
                      immediate_quarters=int(4 * immediate_gain), continued_quarters=int(4 * continued_gain))
        if continued_gain != immediate_gain:
            results.append({"workflow": decision.workflow, "sources": decision.sources, "paths": paths,
                            "probabilities": decision.probabilities, "immediate_savings": immediate,
                            "continued_savings": extended, "immediate_gain_quarters": int(4 * immediate_gain),
                            "continued_gain_quarters": int(4 * continued_gain)})
    return {"summary": totals, "changes": results}


def calibration():
    evidence = json.loads(TAPE.read_text(encoding="utf-8"))
    events = evidence["events"]
    if {row["workflow"] for row in events} & set(HOLDOUT):
        raise ValueError("Holdout workflow appeared in announcement calibration")
    return train(events)


def signed_sample(evidence):
    """Take one invariant control and the largest positive witness per workflow."""
    selected = {}
    for decision in menus(evidence):
        gain = value_of_check(decision.savings, decision.probabilities)
        key = decision.workflow, gain > 0
        if key not in selected or gain > selected[key][0]:
            selected[key] = gain, decision
    return tuple((changes, decision, fee) for (_, changes), (_, decision) in selected.items()
                 for fee in ((0, 1, 2) if changes else (1,)))


def signed_replay(root, order, evidence, model):
    snapshots = []
    public = provision(root)
    if collect(root, order, capture=snapshots, public_key=public) != evidence:
        raise ValueError("The independent training labels disagreed with the signed holdout reissue")
    market = CheckMarket(root / ".announcement-checks.db", WALLET_CAP)
    events = evidence["events"]
    totals, grouped, trace = defaultdict(Counter), defaultdict(Counter), []
    audit_bills = defaultdict(Counter)
    for index, (changes, decision, fee) in enumerate(signed_sample(evidence)):
        predicted = prediction(decision, model)
        label = "decision_changes" if changes else "invariant"
        choices = tuple(evidence["contracts"][target] for target in decision.targets)
        for branch, weight in enumerate(decision.probabilities):
            chosen, purchased = {}, {}
            for mode in MODES:
                offer = market.offer(uuid4().hex, mode, choices, branch, fee)
                values = decision.savings if mode == "oracle" else predicted
                quote_price = authenticated_price(market.public, offer, choices)
                buy, fallback, contingent = policy(mode, decision.probabilities, values, quote_price)
                if buy:
                    answer = authenticated_branch(market.public, market.buy(offer), offer)
                    chosen[mode] = contingent[answer]
                else:
                    chosen[mode] = fallback
                purchased[mode] = buy
                market.close(offer)
            target = decision.targets[branch]
            current, roles, _ = snapshots[target]
            dialect = order[(index + branch) % len(order)]
            outcomes, stats = {}, {}
            with Wire(root, f"check-{index}-{branch}-{dialect}", dialect, public, response_timeout=60) as wire:
                _, fresh_effect, fresh = execute(wire, f"live-{index}-{branch}-fresh", current, transport=True,
                                                  dominance=True, proof_history=PAIR_LIMITS)
                if (fresh["planning_runs"], fresh["fee"], fresh["settled"]) != (
                    events[target]["planning"], events[target]["fee"], events[target]["settled"],
                ):
                    raise ValueError("The post-decision execution changed its independent fresh control")
                for mode, selected in chosen.items():
                    history = None
                    if selected != ABSTAIN:
                        _, old_roles, saved = snapshots[decision.sources[selected]]
                        mapping = {old_roles[role]: new for role, new in roles.items()}
                        history = [(saved, mapping if any(a != b for a, b in mapping.items()) else None)]
                    _, effect, result = execute(wire, f"live-{index}-{branch}-{mode}", current, transport=True,
                                                 dominance=True, proof_history=PAIR_LIMITS, semantic_history=history)
                    outcomes[mode] = effect, result["fee"]
                    saved = fresh["planning_runs"] - result["planning_runs"]
                    if saved != decision.savings[branch][selected]:
                        raise ValueError("The selected proof departed from its signed counterfactual effect")
                    debit = fee if purchased[mode] else 0
                    row = {"states": weight, "planning_saved": weight * saved, "reads": weight * int(purchased[mode]),
                           "ticks": weight * debit, "business_ticks": weight * result["fee"],
                           "settled": weight * int(result["settled"]), "net": weight * (saved - debit)}
                    stats[mode] = row
                    totals[mode].update(row)
                    grouped[label, mode].update(row)
                    audit_bills[mode].update(purchases=int(purchased[mode]), ticks=debit)
            if any(outcome != (fresh_effect, fresh["fee"]) for outcome in outcomes.values()):
                raise ValueError("Buying announcement information changed the business execution")
            trace.append({"workflow": decision.workflow, "kind": label, "targets": decision.targets,
                          "sources": decision.sources, "price": fee, "branch": branch, "prior_weight": weight,
                          "selected": chosen, "weighted": stats})
    with closing(sqlite3.connect(market.path)) as db:
        bills = {wallet: {"purchases": buys, "ticks": ticks} for wallet, buys, ticks in db.execute("""
            SELECT wallet, SUM(bought), SUM(CASE WHEN bought THEN fee ELSE 0 END)
            FROM release_checks GROUP BY wallet
        """)}
        if db.execute("SELECT COUNT(*) FROM release_checks WHERE closed=0").fetchone() != (0,):
            raise ValueError("Announcement checks remained open after a retention decision")
    if bills != audit_bills:
        raise ValueError("The signed notice wallet disagreed with the harness trace")
    return {"quarter_totals": totals, "quarter_groups": {label: {mode: grouped[label, mode] for mode in MODES}
             for label in ("decision_changes", "invariant")}, "wallets": bills, "branches": trace}


def online(evidence, model):
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-eviction-choice-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed_replay, Path(scratch) / order[0], order, evidence, model)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("The paid announcement benchmark depended on the tool interface")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--matrix", action="store_true")
    operation.add_argument("--online", action="store_true")
    operation.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    if args.matrix:
        report = matrix()
        save_or_check(MATRIX, report, args.record)
        print(json.dumps({"signed_releases": len(report["events"]),
                          "comparison_pairs": sum(len(event["comparisons"]) for event in report["events"])}))
    elif args.online:
        report = online(json.loads(MATRIX.read_text(encoding="utf-8")), calibration())
        save_or_check(ONLINE, report, args.record)
        print(json.dumps({"branches": len(report["branches"]), "quarter_totals": report["quarter_totals"],
                          "wallets": report["wallets"]}))
    elif args.continuation:
        report = continuation(json.loads(MATRIX.read_text(encoding="utf-8")))
        save_or_check(CONTINUATION, report, args.record)
        print(json.dumps(report["summary"]))
    else:
        report = study(json.loads(MATRIX.read_text(encoding="utf-8")), calibration())
        save_or_check(OFFLINE, report, args.record)
        print(json.dumps(report))
