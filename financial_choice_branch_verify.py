"""Verify frozen contingent policies using individual quote worlds instead of BDDs."""

import json
from collections import Counter
from functools import cache
from itertools import product

from financial_choice_branch_transfer import OUT
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer_panel import holdout
from sqlite_financial_contract_transfer import billing

ARMS = ("fixed", "complete", "structure/2", "fit_from_traces/2", "flash_prior/2", "flash_from_traces/2")


def verify():
    report = billing.load(OUT)["layout_results"]
    totals = Counter()
    for case in holdout():
        rows = report[case.name]["arms"]
        quote = case.quote
        permission = set(case.actions)
        positions = {r: i for i, r in enumerate(quote.required)}
        products = {p.name: p for p in case.offers}
        worlds = tuple(product(*((0, 1) if value == UNKNOWN else (value,) for value in case.state)))
        initial = frozenset(i for i, bit in enumerate(case.state) if bit != UNKNOWN)
        min_actions = []
        for world in worlds:
            prices = quote.prices(world)
            cheapest = min(prices.values())
            min_actions.append({a for a in permission if prices[a] == cheapest})

        @cache
        def decidable(positions):
            cells = {}
            for world, signed in zip(worlds, min_actions, strict=True):
                cell = tuple(world[i] for i in positions)
                cells[cell] = cells[cell] & signed if cell in cells else signed
            return {key for key, allowed in cells.items() if allowed}

        def settled(world, evidence):
            fields = tuple(sorted(evidence))
            return tuple(world[i] for i in fields) in decidable(fields)

        def replay(world, plan):
            visible = initial
            cost = 0
            if settled(world, visible):
                return True, cost
            if "fixed" in plan:
                orders = plan["fixed"]
            else:
                first = products[plan["first"]]
                if plan["condition"] not in first.roles:
                    raise ValueError(f"{case.name} took an unpaid branch")
                # The simulator exposes this bit only after the first bundle is bought.
                visible = visible.union(positions[r] for r in first.roles)
                cost = first.fee
                bit = world[positions[plan["condition"]]]
                chosen = plan["yes" if bit else "no"]
                orders = (chosen,) if chosen else ()
            for name in orders:
                if settled(world, visible):
                    break
                item = products[name]
                visible = visible.union(positions[r] for r in item.roles)
                cost += item.fee
            if any(cost > cap for cap in case.caps):
                raise ValueError(f"{case.name} spent past a signed cap")
            return settled(world, visible), cost

        incumbent = [replay(world, rows["fixed"]["plan"])[0] for world in worlds]
        for arm in ARMS:
            recovered = fees = 0
            for world, preserved in zip(worlds, incumbent, strict=True):
                admitted, fee = replay(world, rows[arm]["plan"])
                if arm != "fixed" and preserved and not admitted:
                    raise ValueError(f"{case.name} regressed a fixed success in {arm}")
                recovered += admitted
                fees += fee
            if (recovered, fees) != (rows[arm]["coverage"], rows[arm]["fee"]):
                raise ValueError(f"{case.name} disagreed with the symbolic fee or support in {arm}")
            totals[arm] += len(worlds)
    return totals


if __name__ == "__main__":
    print(json.dumps(verify()))
