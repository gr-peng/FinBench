"""Find contingent upgrades that preserve the union of deployed-policy worlds."""

import argparse
import json
from collections import Counter

from financial_choice_branch_policy import BranchOrders
from financial_choice_branch_transfer import OUT as TRANSFER
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout
from sqlite_financial_contract_transfer import billing

OUT = TRANSFER.with_name(f"{TRANSFER.stem}_history.json")
VERSIONS = ("structure/2", "fit_from_traces/2", "flash_prior/2", "flash_from_traces/2")


def supports(plan, tree, products):
    if "fixed" in plan:
        return tree.support(tuple(products[p] for p in plan["fixed"]))
    diagram = tree.diagram
    first = products[plan["first"]]
    yes = diagram.node(tree.positions[plan["condition"]], 0, 1)
    region = 0
    for mask, name in ((diagram.negate(yes), plan["no"]), (yes, plan["yes"])):
        order = (first, products[name]) if name is not None else (first,)
        region = diagram.unite(region, diagram.intersect(mask, tree.support(order)))
    return region


def compare(snapshot, routes):
    planner = compile_snapshot(snapshot)
    diagram = planner.diagram
    _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
    tree = BranchOrders(planner, snapshot.offers, snapshot.caps, snapshot.rates, fixed)
    products = {item.name: item for item in snapshot.offers}
    full = supports(routes["complete"]["plan"], tree, products)
    retain = tree.protected
    for arm in VERSIONS:
        region = supports(routes[arm]["plan"], tree, products)
        if diagram.intersect(tree.protected, diagram.negate(region)):
            raise ValueError("An archived version lost fixed-policy worlds")
        retain = diagram.unite(retain, region)
    desired = planner.count(retain)
    missing = planner.count(diagram.intersect(retain, diagram.negate(full)))
    best = None
    if missing:
        _, static, scopes = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
        for order in static:
            value = planner.route_value(order, scopes, retain)
            if value is not None and (best is None or value[:2] < best):
                best = value[:2]
        for first, guard in tree.candidates:
            plan = tree.verify(first, guard, protected=retain)
            if plan is not None:
                value = -plan.coverage, plan.cost
                if best is None or value < best:
                    best = value
    else:
        best = -routes["complete"]["coverage"], routes["complete"]["fee"]
    return {"worlds": planner.worlds, "fixed": tree.fixed_support, "union": desired, "missing_from_complete": missing,
            "strong_coverage": None if best is None else -best[0], "strong_fee": None if best is None else best[1]}


def run():
    training = billing.load(TRANSFER)["layout_results"]
    details, total = {}, Counter()
    for snapshot in holdout():
        result = compare(snapshot, training[snapshot.name]["arms"])
        details[snapshot.name] = result
        total.update(layouts=1, displaces=bool(result["missing_from_complete"]),
                     old_successes_at_risk=result["missing_from_complete"],
                     infeasible=result["strong_coverage"] is None)
    return {"summary": dict(total), "layouts": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
