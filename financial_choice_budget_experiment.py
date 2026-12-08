"""Shared-cap replay with paid-prefix reserves and complete-evidence substitution."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget import (
    BRANCH_STAGES,
    BUDGET_STAGES,
    DEFERRED_STAGE,
    HYBRID_STAGE,
    RELEASE_STAGE,
    RELEASE_STAGES,
)
from financial_choice_client import Wire
from financial_choice_delegate_experiment import key, sample
from financial_choice_demand_experiment import (
    PROFILES,
    covered,
    make_bundles,
    scenarios,
)
from financial_choice_market_experiment import CAPS
from financial_choice_rpc_experiment import ROOT
from financial_choice_schedule_experiment import TRACES as SCHEDULE_TRACES
from financial_choice_supplier import DIALECTS, provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget.json"
TRACES = ROOT / "financial_choice_budget_traces.json"
TARGET = ("budget_base", "budget_packed", "budget_complete")
FULL = ("budget_base", "budget_greedy", "budget_packed", "budget_complete")
DEFERRED = ("budget_base", "budget_complete", DEFERRED_STAGE)
BRANCHING = ("budget_base", "budget_packed", *BRANCH_STAGES)
RELEASE = ("budget_base", "budget_packed", RELEASE_STAGE)
HYBRID = ("budget_base", HYBRID_STAGE)


def shared_ceiling(rates, premium):
    return premium + (4 * sum(rates.values()) + 4) // 5


def remaining_high_cases():
    return {key(row) for row in billing.load(SCHEDULE_TRACES)
            if row["cap"] == 15 and not row["modes"]["isolate_cover"]["correct"]}


def replay(root, dialect, bundles, modes, caps, *, residual, full):
    public = provision(root)
    rows = []
    with Wire(root, f"verification-{dialect}", dialect, public) as wire:
        for i, bundle in enumerate(bundles):
            for profile in PROFILES:
                rates = covered(bundle, profile)
                for scenario, (before, after) in scenarios(bundle).items():
                    for cap in caps:
                        row = {"quote": bundle.quote.name, "profile": profile, "scenario": scenario, "cap": cap}
                        if residual and key(row) not in residual:
                            continue
                        total = sum(rates.values()) + cap if residual or full else shared_ceiling(rates, cap)
                        observed = {}
                        for mode in modes:
                            case = f"{i}-{profile}-{scenario.replace('_', '-')}-{cap}-{mode.replace('_', '-')}"
                            observed[mode] = sample(wire, case, bundle, rates, before, after, cap, mode, verification_cap=total)
                        rows.append(row | {"total_cap": total, "modes": observed})
    return rows


def summarize(rows):
    overall = defaultdict(Counter)
    deviations = []
    deferral = Counter()
    for row in rows:
        baseline = row["modes"]["budget_base"]
        reference = [entry[:-1] for entry in baseline["ledger"]]
        for label, result in row["modes"].items():
            dropped = int(baseline["correct"] and not result["correct"])
            if dropped:
                deviations.append({"case": key(row), "policy": label, "base_debits": baseline["ledger"],
                                   "policy_debits": result["ledger"], "read_debits": result["verification_debits"]})
            if label in ("budget_reserve", "budget_packed", *BRANCH_STAGES) or (
                label in ("budget_complete", DEFERRED_STAGE) and not result["market_certificate_paths"]
            ) or label in RELEASE_STAGES:
                paid = [entry[:-1] for entry in result["ledger"]]
                certified_stop = label in RELEASE_STAGES and result["market_released_products"]
                if dropped or paid != reference[:len(paid)] or (
                        not certified_stop and not result["correct"] and len(paid) != len(reference)):
                    raise ValueError("Reserved spending disturbed the baseline paid path")
                if certified_stop and not result["correct"] and result["status"] != baseline["status"]:
                    raise ValueError("Retiring redundant products changed the baseline's inconclusive outcome")
            if label in ("budget_complete", DEFERRED_STAGE) and dropped:
                raise ValueError("A certified complete route lost a baseline effect")
            for group in (f'{row["cap"]}/{label}', f'{row["cap"]}/{row["profile"]}/{label}'):
                overall[group].update(cases=1, lost=dropped, gained=int(not baseline["correct"] and result["correct"]),
                                      **{name: value for name, value in result.items() if type(value) is int})
        if DEFERRED_STAGE in row["modes"]:
            eager, later = (row["modes"][policy] for policy in ("budget_complete", DEFERRED_STAGE))
            if eager["correct"] and not later["correct"]:
                raise ValueError("A deferred plan lost an affordable complete fallback")
            difference = later["total_fee"] - eager["total_fee"]
            deferral.update(cheaper=int(difference < 0), tied=int(difference == 0), dearer=int(difference > 0),
                            fee_change=difference, extra_correct=later["correct"] - eager["correct"])
    result = {"outcomes": {name: dict(counts) for name, counts in sorted(overall.items())}, "deviations": deviations}
    if deferral:
        result["deferral"] = dict(deferral)
    return result


def run(residual=False, *, full=False, deferred=False, branch=False, release=False, hybrid=False):
    comparisons = ((residual, TARGET), (deferred, DEFERRED), (branch, BRANCHING), (release, RELEASE), (hybrid, HYBRID), (full, FULL))
    modes = next((modes for enabled, modes in comparisons if enabled), BUDGET_STAGES)
    caps = (15,) if any(enabled for enabled, _ in comparisons) else CAPS
    watched = remaining_high_cases() if residual else ()
    panel = make_bundles()
    with TemporaryDirectory(prefix="shared-verification-budget-") as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        work = [pool.submit(replay, Path(tmp) / dialect, dialect, [p for p in panel if p.dialect == dialect],
                            modes, caps, residual=watched, full=full or deferred) for dialect in DIALECTS]
        rows = [item for pending in work for item in pending.result()]
    return json.loads(json.dumps(summarize(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--residual", action="store_true", help="Revisit the five historical holdouts")
    variants.add_argument("--full-read-cap", action="store_true", help="Sweep all cases at the full read tariff and premium cap 15")
    variants.add_argument("--defer", action="store_true", help="Compare buying complete coverage upfront and reserving it as fallback")
    variants.add_argument("--branch", action="store_true", help="Compare witness reads and bounded lookahead at the strict ceiling")
    variants.add_argument("--release", action="store_true", help="Release the reserve after certifying redundant future products")
    variants.add_argument("--hybrid", action="store_true", help="Combine certified reserve release and bounded branch search")
    args = parser.parse_args()
    report, traces = run(args.residual, full=args.full_read_cap, deferred=args.defer, branch=args.branch,
                         release=args.release, hybrid=args.hybrid)
    stem = "financial_choice_budget"
    if args.residual:
        stem += "_residual"
    if args.full_read_cap:
        stem += "_full"
    if args.defer:
        stem += "_defer"
    if args.branch:
        stem += "_branch"
    if args.release:
        stem += "_release"
    if args.hybrid:
        stem += "_hybrid"
    out = OUT.with_name(stem + ".json")
    raw = TRACES.with_name(stem + "_traces.json")
    if args.record:
        billing.save(out, report)
        billing.save(raw, traces)
    elif billing.load(out) != report or billing.load(raw) != traces:
        raise ValueError("Shared verification budget replay changed")
    print(json.dumps({key: value for key, value in report["outcomes"].items() if key.count("/") == 1}))
