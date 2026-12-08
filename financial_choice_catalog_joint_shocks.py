"""Test single-product reservations under two simultaneous supplier withdrawals."""

import argparse
import json
from collections import Counter
from itertools import combinations

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_migration import historical_support, migrate
from financial_choice_catalog_reservations import OUT as RESERVATIONS
from financial_choice_catalog_shocks import SHOCKS, change, republish
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_joint_shocks.json"
BUFFER = 1


def analyze(snapshot, history, expected):
    planner = compile_snapshot(snapshot)
    caps = tuple(b + BUFFER for b in snapshot.caps)
    prefix = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
    choices = [history[arm]["plan"] for arm in ("fixed", *VERSIONS)]
    required = historical_support(planner, snapshot.offers, choices, min(snapshot.caps), prefix)

    def survives(offers):
        return migrate(planner, offers, caps, snapshot.rates, required)[1] is not None

    single = {offer.name for offer in snapshot.offers
              if any(not survives(change(snapshot, offer.name, shock)) for shock in SHOCKS)}
    if len(single) != expected:
        raise ValueError("The single-change reservation frontier changed")
    labels = tuple(p.name for p in snapshot.offers)
    failures = []
    unprotected = residual = 0
    for a, b in combinations(labels, 2):
        gone = {a, b}
        offered = tuple(p for p in snapshot.offers if p.name not in gone)
        if survives(offered):
            continue
        unprotected += 1
        restores = []
        for held in (a, b):
            renewed = republish(tuple(p for p in snapshot.offers if p.name == held), offered)
            if survives(renewed):
                restores.append(frozenset((held,)))
        if not restores:
            restores.append(frozenset((a, b)))
        failures.append(restores)
        residual += not any(option <= single for option in restores)

    for size in range(len(single), len(labels) + 1):
        solution = next((reserved for choice in combinations(labels, size)
                         if single <= (reserved := set(choice))
                         and all(any(option <= reserved for option in repairs) for repairs in failures)), None)
        if solution is not None:
            return {"single_slots": len(single), "combined_slots": size, "both_failures": unprotected,
                    "failures_using_single_plan": residual, "newly_required": sorted(solution - single),
                    "joint_cases": len(labels) * (len(labels) - 1) // 2}
    raise ValueError("Reserving all historical terms did not preserve the historical policies")


def run():
    past = billing.load(PRIOR)["layout_results"]
    one = billing.load(RESERVATIONS.with_name(f"{RESERVATIONS.stem}_curve.json"))["layouts"]
    totals, cases = Counter(), {}
    for case in holdout():
        result = analyze(case, past[case.name]["arms"], one[case.name]["slots_by_buffer"][str(BUFFER)])
        cases[case.name] = result
        totals.update(layouts=1, **{k: v for k, v in result.items() if type(v) is int})
        totals["layouts_with_joint_gap"] += bool(result["failures_using_single_plan"])
    return {"repair_limit": BUFFER, "summary": totals, "layouts": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
