"""Bound gains from branching on one paid fact before a possible second order."""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from itertools import product

from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import OUT as STATIC
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout, renamed
from financial_choice_route_transfer_resource import route_support
from sqlite_financial_contract_transfer import billing

OUT = STATIC.with_name(f"{STATIC.stem}_adaptive.json")


def search(snapshot):
    planner = compile_snapshot(snapshot)
    diagram = planner.diagram
    anchor, orders, scopes = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
    protected = route_support(planner, anchor, scopes)
    _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
    fixed_coverage, fixed_fee, names = planner.route_value(fixed, scopes, protected)
    best = (fixed_coverage, fixed_fee)
    route = {"fixed": names}
    options = defaultdict(list)
    for order in orders:
        if order:
            options[order[0]].append(order)
    base = route_support(planner, (), scopes)
    for first, alternatives in options.items():
        before_second = route_support(planner, (first,), scopes)
        undetermined = diagram.negate(before_second)
        initial_fee = first.fee * (planner.worlds - planner.count(base))
        for tested in sorted(scopes[first.name]):
            position = planner.positions[tested]
            yes = diagram.node(position, 0, 1)
            split = (diagram.negate(yes), yes)
            branches = []
            for side in split:
                required = diagram.intersect(protected, side)
                can_add = diagram.intersect(undetermined, side)
                eligible = []
                for order in alternatives:
                    support = diagram.intersect(side, route_support(planner, order, scopes))
                    if diagram.intersect(required, diagram.negate(support)):
                        continue
                    extra = order[-1].fee * planner.count(can_add) if len(order) == 2 else 0
                    eligible.append((-planner.count(support), extra, tuple(p.name for p in order[1:])))
                branches.append(min(eligible) if eligible else None)
            if any(p is None for p in branches):
                continue
            low, high = branches
            value = low[0] + high[0], initial_fee + low[1] + high[1]
            if value < best:
                best = value
                route = dict(first=first.name, paid_condition=tested, no=low[2], yes=high[2])
    return dict(worlds=planner.worlds, protected=planner.count(protected),
                fixed_coverage=-fixed_coverage, fixed_fee=fixed_fee, adaptive_coverage=-best[0], adaptive_fee=best[1],
                route=route)


def run():
    reference = billing.load(STATIC)["layout_results"]
    totals, rows = defaultdict(Counter), {}
    for snapshot in holdout():
        result = search(snapshot)
        alias = search(renamed(snapshot))
        if any(result[k] != alias[k] for k in result if k != "route"):
            raise ValueError(f"Evidence aliases changed the adaptive frontier for {snapshot.name}")
        fixed_value = [-result["fixed_coverage"], result["fixed_fee"]]
        if fixed_value != reference[snapshot.name]["values"]["all"]:
            raise ValueError("The fixed-order frontier changed")
        rows[snapshot.name] = result
        counts = totals[snapshot.family]
        worlds = result["worlds"]
        counts.update(layouts=1, fixed=result["fixed_coverage"] / worlds, adaptive=result["adaptive_coverage"] / worlds,
                      fixed_cost=result["fixed_fee"] / worlds, adaptive_cost=result["adaptive_fee"] / worlds,
                      larger=result["adaptive_coverage"] > result["fixed_coverage"],
                      cheaper=result["adaptive_coverage"] == result["fixed_coverage"] and result["adaptive_fee"] < result["fixed_fee"])
    return {"families": totals, "layouts": rows}


def verify_worlds(result):
    """Replay every predicted branch with a finite quote-price oracle."""
    checked = 0
    for snapshot in holdout():
        record = result["layouts"][snapshot.name]
        quote = snapshot.quote
        indices = {role: i for i, role in enumerate(quote.required)}
        catalogue = {p.name: p for p in snapshot.offers}
        worlds = tuple(product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in snapshot.state)))
        possible = []
        for world in worlds:
            prices = quote.prices(world)
            possible.append({a for a in snapshot.actions if prices[a] == min(prices.values())})
        paid_prefix = frozenset(i for i, bit in enumerate(snapshot.state) if bit != UNKNOWN)

        @cache
        def decisiveness(visible):
            classes = {}
            for world, optimal in zip(worlds, possible, strict=True):
                key = tuple(world[i] for i in visible)
                if key in classes:
                    classes[key] &= optimal
                else:
                    classes[key] = set(optimal)
            return {key for key, actions in classes.items() if actions}

        def execute(world, orders):
            visible, paid = paid_prefix, 0
            for order in orders:
                if tuple(world[i] for i in sorted(visible)) in decisiveness(tuple(sorted(visible))):
                    return True, paid
                offer = catalogue[order]
                visible = visible.union(indices[role] for role in offer.roles)
                paid += offer.fee
                if paid > min(snapshot.caps):
                    raise ValueError(f"{snapshot.name} replay exceeded a signed balance")
            return tuple(world[i] for i in sorted(visible)) in decisiveness(tuple(sorted(visible))), paid

        planner = compile_snapshot(snapshot)
        reference, _, _ = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
        incumbent = tuple(p.name for p in reference)
        recovered, expenditure = 0, 0
        route = record["route"]
        for world in worlds:
            if "fixed" in route:
                orders = route["fixed"]
            else:
                fact = world[indices[route["paid_condition"]]]
                orders = (route["first"], *route["yes" if fact else "no"])
            admitted, fee = execute(world, orders)
            if execute(world, incumbent)[0] and not admitted:
                raise ValueError(f"{snapshot.name} lost a compatible world in exhaustive replay")
            recovered += admitted
            expenditure += fee
        if (recovered, expenditure) != (record["adaptive_coverage"], record["adaptive_fee"]):
            raise ValueError(f"{snapshot.name} symbolic predictions differ from exhaustive quote-price replay")
        checked += len(worlds)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--verify-worlds", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["families"]))
    if args.verify_worlds:
        print(f"Verified exact fees, settlements and retention in {verify_worlds(result)} worlds.")
