"""Measure term reservations made before a single-supplier-product catalogue shock."""

import argparse
import json
from collections import Counter, defaultdict

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_migration import historical_support, least_extra_limit, migrate
from financial_choice_catalog_shocks import SHOCKS, change, republish
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_reservations.json"
BUFFERS = (0, 1, 2, 3)


def assess(snapshot, history, *, curve=False):
    failures = defaultdict(list)
    needed = defaultdict(set)
    planner = compile_snapshot(snapshot)
    prefix = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
    policies = [history[arm]["plan"] for arm in ("fixed", *VERSIONS)]
    protected = historical_support(planner, snapshot.offers, policies, min(snapshot.caps), prefix)
    for offer in snapshot.offers:
        for shape in SHOCKS:
            new = change(snapshot, offer.name, shape)
            _, plan, _ = migrate(planner, new, snapshot.caps, snapshot.rates, protected)
            if plan is None:
                failures[offer.name].append(shape)
                if curve:
                    delta, _ = least_extra_limit(planner, new, snapshot.caps, snapshot.rates, protected)
                    for buffer in BUFFERS:
                        if delta is None or buffer < delta:
                            needed[buffer].add(offer.name)
                repaired = republish(snapshot.offers, new)
                _, feasible, _ = migrate(planner, repaired, snapshot.caps, snapshot.rates, protected)
                if feasible is None:
                    raise ValueError("A single explicit term reservation did not restore the original policy class")
    priority = sorted(failures, key=lambda name: (-len(failures[name]), name))
    result = {"minimum_robust_reservations": len(priority), "failure_types_by_offer": dict(failures),
              "option_priority": priority, "scenarios": len(snapshot.offers) * len(SHOCKS)}
    if curve:
        counts = {str(buffer): len(needed[buffer]) for buffer in BUFFERS}
        if counts["0"] != len(priority):
            raise ValueError("Zero contingency allowance disagrees with the fixed-budget reservation requirement")
        result["slots_by_buffer"] = counts
    return result


def run(*, curve=False):
    historical = billing.load(PRIOR)["layout_results"]
    rows, totals, required, tradeoff = {}, Counter(), Counter(), defaultdict(Counter)
    for snapshot in holdout():
        result = assess(snapshot, historical[snapshot.name]["arms"], curve=curve)
        rows[snapshot.name] = result
        terms = result["option_priority"]
        failures = result["failure_types_by_offer"]
        count = result["minimum_robust_reservations"]
        required[str(count)] += 1
        totals.update(layouts=1, scenarios=result["scenarios"],
                      no_reservation_failures=sum(map(len, failures.values())))
        for available in (1, 2, 3):
            totals[f"failures_with_{available}_reservations"] += sum(len(failures[name]) for name in terms[available:])
            totals[f"robust_at_{available}_reservations"] += count <= available
        if curve:
            for buffer, needed in result["slots_by_buffer"].items():
                tradeoff[buffer]["total_slots"] += needed
                for k in range(4):
                    tradeoff[buffer][f"robust_at_{k}_reservations"] += needed <= k
    result = {"summary": totals, "reservation_count": required, "layouts": rows}
    if curve:
        result["buffer_tradeoff"] = tradeoff
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--curve", action="store_true")
    args = parser.parse_args()
    data = run(curve=args.curve)
    output = OUT.with_name(f"{OUT.stem}_curve.json") if args.curve else OUT
    save_or_check(output, data, args.record)
    print(json.dumps({"summary": data["summary"], "reservation_count": data["reservation_count"]}))
    if args.curve:
        print(json.dumps(data["buffer_tradeoff"]))
