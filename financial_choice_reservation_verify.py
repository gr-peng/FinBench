"""Verify paid reservation scenarios using finite quote-world enumeration."""

import json
from collections import Counter
from dataclasses import replace

from financial_choice_branch_native import TRACES as BEFORE, terminal_snapshot
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_market import Product
from financial_choice_reservation_ledger import OPTION_PREFIX
from financial_choice_reservations_native import TRACES, panel_requests
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_route_transfer_native import panel
from sqlite_financial_contract_transfer import billing


def run():
    previous = {r["episode"]: r["modes"][RETRY_MENU_BUNDLE_MINIMUM] for r in billing.load(BEFORE)
                if r["arm"] == "adaptive_all"}
    original = {case.name: terminal_snapshot(case, previous[case.name]) for case in panel(terminal_evidence=True)}
    by_attempt = {(r["episode"], r["arm"]): r["modes"][RETRY_MENU_BUNDLE_MINIMUM] for r in billing.load(TRACES)}
    tables, historical, verified = {}, {}, Counter()
    for regime, arm, case, _, old, _ in panel_requests():
        name = case.name.removesuffix(f"-{regime}")
        snapshot = original[name]
        if name not in tables:
            tables[name] = table = Worlds(snapshot)
            anchor = 0
            for policy in case.catalogue_history["policies"]:
                support, _ = table.check_plan(snapshot.offers, policy, case.catalogue_history["cap"])
                anchor |= support
            historical[name] = anchor
        table, required = tables[name], historical[name]
        result = by_attempt[case.name, arm]
        final = result["chain"][-1]
        trace = final["bundle_symbolic"]
        condition = trace["migration"]
        active = [Product(*p) for p in case.phases[0].catalog]
        by_name = {p.name: p for p in active}
        initial = {p.name: p for p in snapshot.offers}
        lease = case.initial_revisions
        for alias, name, issued, expires, _, _, _ in result["reservations"]:
            if not issued < lease <= expires:
                continue
            source = initial[name]
            current = by_name.get(name)
            if current != source:
                active.append(replace(source, name=alias))
        prefix = sum(fee for _, _, fee in final["verification_debits"])
        ordinary = case.phases[0].ordinary - sum(fee for _, kind, fee in final["verification_debits"] if kind == "base")
        cap = min(case.ceiling - prefix, ordinary, case.premium)
        if table.possible(active, cap, required) != (condition["status"] == "certified"):
            raise ValueError(f"{case.name} failed independent feasibility verification")
        if (result["reservation_fee"], result["all_in_fee"]) != (
            len(case.reserved_products) * case.reservation_terms["premium"],
            result["total_fee"] + len(case.reserved_products) * case.reservation_terms["premium"],
        ):
            raise ValueError("Signed all-in fees do not include exactly the option premiums")
        if condition["status"] == "certified":
            covered, _ = table.check_plan(active, condition["policy"], cap)
            if required & ~covered or covered.bit_count() != trace["covered"] or (old and not result["correct"]):
                raise ValueError(f"{case.name} disproved its reservation retention certificate")
        if sum(p[0].startswith(OPTION_PREFIX) for p in final["purchases"]) != sum(
            row[-2] is not None for row in result["reservations"]
        ):
            raise ValueError("Signed reservation exercise did not match purchases")
        verified.update(cases=1, compatible_worlds=len(table.worlds))
    return verified


if __name__ == "__main__":
    print(json.dumps(run()))
