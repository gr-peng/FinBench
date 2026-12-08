"""Synthetic holdout contracts with structural and presentation-level variation."""

from dataclasses import dataclass, replace
from random import Random

from financial_choice_market import Product
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier

FAMILIES = ("collateral", "renewal", "liquidity", "rebate")
HOLDOUT_SEED = 604217
LAYOUTS_PER_FAMILY = 16


@dataclass(frozen=True)
class Snapshot:
    name: str
    family: str
    quote: Quote
    actions: tuple
    state: tuple
    rates: dict
    offers: tuple
    caps: tuple


def tier(roles, price, floor, scores, mandatory=()):
    return Tier(price, floor, tuple(scores.get(i, 0) for i in range(len(roles))),
                tuple(roles[i] for i in mandatory))


def layout(family, number, rng):
    width = rng.randrange(9, 14)
    roles = tuple(f"fact-{i:02d}" for i in range(width))
    idx = rng.sample(range(width), width)
    a, b, c, d, e, f, g, h = idx[:8]
    first, second, third = rng.sample(range(2, 12), 3)
    if family == "collateral":
        specs = (((first, 2, {a: 1, b: 1, c: 1}, (d, e)), (15, 1, {a: 1, f: 1}, (d,))),
                 ((second, 2, {f: 1, g: 1, h: 1}, (e,)), (17, 1, {b: 1, h: 1}, (e,))))
    elif family == "renewal":
        specs = (((first, 4, {a: 2, b: 2, c: 1, d: 1}, (h,)), (13, 2, {a: 2, b: 2, c: 1, d: 1}, (h,))),
                 ((second, 1, {a: 1, e: 1}, (f, g)),))
    elif family == "liquidity":
        specs = (((first, 6, {a: 5, b: 2, c: 2, d: 1}, ()),),
                 ((second, 6, {d: 2, e: 5, f: 2, g: 1}, ()),),
                 ((third, 5, {g: 2, h: 4, b: 2, f: 1}, ()),))
    elif family == "rebate":
        specs = (((first, 1, {a: 1, b: 1}, (c, d)), (12, 1, {e: 1, h: 1}, ())),
                 ((second, 2, {c: 1, f: 1, g: 1}, (a,)), (14, 1, {b: 1, e: 1}, ())),
                 ((third, 1, {h: 1, g: 1}, (d, e)),))
    else:
        raise ValueError(f"Unknown contract family {family}")
    options = tuple(Alternative(f"option-{j}", 2 + j, tuple(tier(roles, *item) for item in proposal))
                    for j, proposal in enumerate(specs))
    quote = Quote(f"{family}-{number:02d}", roles, 20, options)
    observed = rng.sample(range(width), rng.randrange(1, 4))
    state = tuple(rng.randrange(2) if i in observed else UNKNOWN for i in range(width))
    rates = {roles[i]: rng.randrange(1, 4) for i in rng.sample(range(width), width // 2)}
    scopes = [rng.sample(range(width), rng.randrange(2, min(8, width))) for _ in range(5)]
    scopes.extend(([a, b, c, d], [e, f, g, h]))
    rng.shuffle(scopes)
    offers = tuple(Product(f"evidence-{j}", "aggregate", tuple(roles[i] for i in scope), rng.randrange(1, 5))
                   for j, scope in enumerate(scopes))
    ordinary = rng.randrange(3, 7)
    caps = ordinary + rng.randrange(2), ordinary, rng.randrange(3, 8)
    return Snapshot(quote.name, family, quote, quote.actions, state, rates, offers, caps)


def holdout():
    rng = Random(HOLDOUT_SEED)
    return tuple(layout(family, number, rng) for family in FAMILIES for number in range(LAYOUTS_PER_FAMILY))


def renamed(snapshot):
    """Change visible labels and input order, preserving terms and baseline tie order."""
    rng = Random(snapshot.name)
    quote = snapshot.quote
    width = len(quote.required)
    aliases = {role: f"source-{i:02d}" for i, role in enumerate(quote.required)}
    order = list(range(width))
    rng.shuffle(order)
    options = tuple(replace(a, tiers=tuple(replace(t, weights=tuple(t.weights[i] for i in order),
                                                  mandatory=tuple(aliases[r] for r in t.mandatory))
                                            for t in a.tiers)) for a in quote.choices)
    remapped = replace(quote, required=tuple(aliases[quote.required[i]] for i in order), choices=options)
    offers = tuple(replace(p, name=f"supplier-{i}", roles=tuple(aliases[r] for r in reversed(p.roles)))
                   for i, p in reversed(list(enumerate(snapshot.offers))))
    return replace(snapshot, name=f"{snapshot.name}-renamed", quote=remapped, offers=offers,
                   rates={aliases[r]: fee for r, fee in snapshot.rates.items()}, state=tuple(snapshot.state[i] for i in order))
