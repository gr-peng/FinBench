"""Bound new settlements if the incumbent verification path is fixed across a menu change."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict

from financial_choice_access_bound import minimum_certificate
from financial_choice_access_experiment import classify
from financial_choice_access_native import OUT as FACTORIAL
from financial_choice_access_native import variants
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_TERMINAL_PLAN
from sqlite_financial_contract_transfer import billing

OUT = FACTORIAL.with_name("financial_choice_scope_migration_bound.json")
TRACES = FACTORIAL.with_name("financial_choice_access_native_terminal_traces.json")
ARMS = ("discounted", "expanded", "expanded-discounted")


def upper_bound(case, incumbent, menu):
    if any(not 0 < menu.get(role, 0) <= fee for role, fee in case.rates.items()):
        raise ValueError("The proposed menu does not preserve incumbent authorization and affordability")
    if incumbent["correct"]:
        return {"status": "incumbent_completed"}
    phase = case.phases[-1]
    known, rates = terminal_evidence(case, incumbent)
    fee_delta = 0
    for role, _, paid_fee in incumbent["chain"][-1]["verification_debits"]:
        if paid_fee != rates[role] or not 0 < menu[role] <= paid_fee:
            raise ValueError("The proposed tariff does not fund the incumbent path")
        fee_delta += paid_fee - menu[role]
    room = case.ceiling - incumbent["total_fee"] + fee_delta
    before = tuple(phase.after[i] if role in known else UNKNOWN for i, role in enumerate(case.bundle.quote.required))
    bound = minimum_certificate(case.bundle.quote, case.choices, before, phase.after, menu, trim=True)
    return {"status": classify(bound, room), "refunded_read_cost": fee_delta, "remaining_room": room,
            "hindsight_bound": asdict(bound)}


def run():
    cases = {case.name: case for case in widened_filing_panel()}
    rows = defaultdict(dict)
    for trace in billing.load(TRACES):
        case, arm = trace["episode"].rsplit("--", 1)
        rows[case][arm] = trace["modes"][RETRY_TERMINAL_PLAN]
    summary = defaultdict(Counter)
    evidence = {}
    for name, outcomes in rows.items():
        baseline = outcomes["current"]
        menus = {variant.name.rsplit("--", 1)[1]: variant.phases[-1].coverage for variant in variants(cases[name])}
        comparisons = {}
        for arm in ARMS:
            bound = upper_bound(cases[name], baseline, menus[arm])
            changed = outcomes[arm]
            summary[arm].update(episodes=1, upgraded_coverage=changed["correct"],
                                upgraded_losses=baseline["correct"] and not changed["correct"])
            summary[arm][bound["status"]] += 1
            comparisons[arm] = bound
        evidence[name] = comparisons
    return json.loads(json.dumps({"summary": dict(summary), "episodes": evidence}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif result != billing.load(OUT):
        raise ValueError("The frozen reference-menu feasibility bound changed")
    print(json.dumps(result["summary"]))
