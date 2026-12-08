"""Cross-check joint price proofs and measure dense symbolic capacity."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from random import Random

from financial_choice_proof import (
    UNKNOWN,
    Alternative,
    Certificate,
    Quote,
    Tier,
    corner_permission,
    interval_permission,
)
from financial_choice_rpc_experiment import ROOT, panels
from finch_symbolic_exposure import DiagramCapacity
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_proof_audit.json"


def earnings(quote, state):
    alternatives = product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in state))
    endpoints = [quote.prices(world) for world in alternatives]
    regrets = {action: [row[action] - min(row.values()) for row in endpoints] for action in quote.actions}
    return regrets


def check(quote, states):
    solver = Certificate(quote)
    results = Counter()
    for state in states:
        observed = earnings(quote, state)
        for action, regrets in observed.items():
            highest = max(regrets)
            wanted = True if highest == 0 else False if min(regrets) > 0 else None
            actual = solver.permission(action, state)
            if actual is not wanted or highest != solver.worst_regret(action, state):
                raise ValueError("Symbolic authorization disagrees with enumeration of concrete invoice outcomes")
            interval = interval_permission(quote, action, state)
            corners = corner_permission(quote, action, state)
            results.update(checked=1, definite_permit=int(wanted is True),
                           extra_joint_permits=int(wanted is True and interval is not True),
                           interval_false_permits=int(interval is True and wanted is not True),
                           corner_false_permits=int(corners is True and wanted is not True))
    return results


def dense(width, seed, shared):
    rng = Random(seed)
    roles = tuple(f"source-{i}" for i in range(width))

    def new_tiers(prices):
        tiers = []
        for price in prices:
            weights = tuple(rng.randint(1, 4) for _ in roles)
            mandatory = (rng.choice(roles),)
            tiers.append(Tier(price, sum(weights) // 2, weights, mandatory))
        return tuple(tiers)

    first = new_tiers((31, 47, 64))
    second = tuple(replace(t, price=t.price + 1) for t in first) if shared else new_tiers((37, 45, 62))
    return Quote(f"wide-{width}-{seed}", roles, 100,
                 (Alternative("a", 10, first), Alternative("b", 15, second)))


def run():
    heldout = defaultdict(Counter)
    corpus = panels()["heldout"]
    for bundle in corpus:
        q = bundle.quote
        active = {i for i in range(len(q.required)) if any(t.weights[i] or q.required[i] in t.mandatory
                                                         for c in q.choices for t in c.tiers)}
        universe = product(*((0, 1, UNKNOWN) if i in active else (0,) for i in range(len(q.required))))
        heldout[bundle.family].update(check(q, universe))
    scaled = {}
    for n in (8, 16, 32, 64):
        for shared in (True, False):
            totals = Counter()
            for seed in range(6):
                quote = dense(n, seed, shared)
                try:
                    compiled = Certificate(quote)
                    for action in quote.actions:
                        compiled.decidable(action, quote.required[::2])
                except DiagramCapacity:
                    totals.update(resource_bounded=1)
                    continue
                totals.update(fit=1)
                totals["maximum_nodes"] = max(totals["maximum_nodes"], len(compiled.diagram.nodes) - 2)
            scaled[f"{n}/{'shared' if shared else 'crossing'}"] = dict(totals)
    return {"checked": {family: dict(counts) for family, counts in heldout.items()}, "dense_scale": scaled}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    audited = run()
    if args.record:
        billing.save(OUT, audited)
    elif billing.load(OUT) != audited:
        raise ValueError("The proof audit changed")
    print(json.dumps(audited))
