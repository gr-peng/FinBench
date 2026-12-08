"""Find and replay a finite witness for early allocation under the same hard cap."""

import argparse
import json
from itertools import product
from random import Random

from financial_choice_menu_plan import CoverageMenu, verified_probes
from financial_choice_possible_plan import PossibleCertificate
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_menu_witness.json"


def replay(quote, actions, menu, before, truth, reference_room, cash, *, early=False, first=None):
    remaining = cash
    active = list(before)
    index = {role: i for i, role in enumerate(quote.required)}
    paid, reserves, fallback = [], [], []

    def buy(role, kind):
        nonlocal remaining
        fee = menu.live[role]
        if fee > remaining:
            raise ValueError("The example exceeded the physical cap")
        remaining -= fee
        paid.append((role, kind, fee))
        i = index[role]
        active[i] = truth[i]
        return active[i]

    selected, shared = None, {}
    if early:
        selected, shared, reserves = verified_probes(
            quote, actions, menu, active, reference_room, lambda: remaining,
            lambda role: buy(role, "early"), max_nodes=50_000, first=first,
        )
    if selected is None:
        def incumbent(role):
            fallback.append(role)
            return shared[role] if role in shared else buy(role, "reference")
        baseline = PossibleCertificate(quote, actions, menu.reference, fixed=before)
        selected, _, _ = baseline.replay(before, incumbent, reference_room)
    if selected is None:
        extension = PossibleCertificate(quote, actions, menu.live, fixed=active)
        selected, _, _ = extension.replay(active, lambda role: buy(role, "extension"), remaining)
    if selected is not None:
        values = quote.prices(truth)
        if values[selected] != min(values.values()):
            raise ValueError("The simulated terminal effect is invalid")
    return {"posted": selected, "cost": cash - remaining, "paid": paid, "reserve": reserves, "fallback": fallback}


def configs(max_seeds=160, *, start=0):
    roles = ("r0", "r1", "r2", "r3", "r4")
    for seed in range(start, start + max_seeds):
        rnd = Random(seed + 805)
        offers = []
        for name in ("a", "b"):
            tiers = []
            for i in range(2):
                weights = tuple(rnd.randrange(1, 4) for _ in roles)
                vetoes = tuple(rnd.sample(roles, rnd.randrange(0, 2)))
                tiers.append(Tier(3 + i * 7 + rnd.randrange(0, 5), rnd.randrange(3, sum(weights) + 1), weights, vetoes))
            offers.append(Alternative(name, 3, tuple(tiers)))
        quote = Quote(f"menu-probe-{seed}", roles, 20, tuple(offers))
        reference = {role: rnd.randrange(1, 5) for role in sorted(rnd.sample(roles, 4))}
        live = {role: max(1, reference.get(role, 1) - rnd.randrange(0, 3)) for role in roles}
        menu = CoverageMenu.compare(reference, live)
        before = (UNKNOWN,) * len(roles)
        for room in (3, 4, 5, 6):
            yield quote, menu, before, room


def run():
    for quote, menu, before, room in configs():
        for truth in product((0, 1), repeat=len(before)):
            tail = replay(quote, quote.actions, menu, before, truth, room, room)
            if tail["posted"] is not None:
                continue
            early = replay(quote, quote.actions, menu, before, truth, room, room, early=True)
            if early["posted"] is None:
                continue
            checked = []
            for world in product((0, 1), repeat=len(before)):
                reference = replay(quote, quote.actions, CoverageMenu.compare(menu.reference, menu.reference),
                                   before, world, room, room)
                delayed = replay(quote, quote.actions, menu, before, world, room, room)
                advance = replay(quote, quote.actions, menu, before, world, room, room, early=True)
                if reference["posted"] is not None and advance["posted"] is None:
                    raise ValueError("Early exploration lost a reference effect in a compatible world")
                checked.append({"truth": world, "reference": reference, "delayed": delayed, "early": advance})
            return json.loads(json.dumps({"quote": quote.body, "before": before, "room": room,
                                          "menu": {"reference": menu.reference, "live": menu.live},
                                          "first_witness": truth, "checked": checked}))
    raise ValueError("No budget-compatible early exploration witness was found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    if args.record:
        billing.save(OUT, report)
    elif report != billing.load(OUT):
        raise ValueError("The finite menu witness changed")
    print(json.dumps({"quote": report["quote"]["name"], "room": report["room"], "first_witness": report["first_witness"],
                      "counts": {arm: sum(row[arm]["posted"] is not None for row in report["checked"])
                                 for arm in ("reference", "delayed", "early")}}))
