"""Development-only contingent quote mechanisms with randomized evidence menus."""

from random import Random

from financial_choice_market import Product
from financial_choice_proof import UNKNOWN, Alternative, Quote
from financial_choice_route_transfer_panel import Snapshot, tier


def snapshots():
    rng = Random(202611472)
    for family in ("switch", "threshold_switch", "portfolio_switch"):
        for index in range(8):
            roles = tuple(f"r{i}" for i in range(11))
            g, x, y, z, u, v, anchor, decoy, *spare = rng.sample(list(range(len(roles))), len(roles))
            premium = rng.randrange(2, 5)
            if family == "switch":
                shared = [(premium, 1, {x: 1}, (g,)), (10, 1, {y: 1}, ())]
            elif family == "threshold_switch":
                shared = [(premium, 2, {x: 1, z: 1}, (g,)), (10, 2, {y: 1, u: 1}, ())]
            else:
                shared = [(premium, 3, {x: 2, z: 1, v: 1}, (g,)), (10, 2, {y: 2, u: 1}, ())]
            a = Alternative("lower", 4, tuple(tier(roles, *spec) for spec in shared))
            b = Alternative("guard", 3, (tier(roles, 7, 1, {g: 1}),))
            fallback = Alternative("fallback", 2, (tier(roles, 15, 1, {anchor: 1}),))
            quote = Quote(f"dev-{family}-{index}", roles, 20, (a, b, fallback))
            menus = [(g, decoy, spare[0]), (x, z, v), (y, u), (x, u, decoy), (spare[0], spare[1], spare[2]),
                     (z, y, decoy, spare[1])]
            rng.shuffle(menus)
            offers = tuple(Product(f"box-{j}", "aggregate", tuple(roles[i] for i in scope),
                                   2 if g in scope else rng.choice((2, 2, 3))) for j, scope in enumerate(menus))
            state = tuple(1 if i == anchor else UNKNOWN for i in range(len(roles)))
            cash, ordinary, aggregate = rng.choice(((5, 5, 5), (6, 5, 5), (5, 6, 5), (6, 6, 5)))
            yield Snapshot(quote.name, family, quote, quote.actions, state,
                           {roles[anchor]: 1, roles[decoy]: 2}, offers, (cash, ordinary, aggregate))
