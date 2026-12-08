"""Transfer feasibility proofs when paid facts or current catalogue scopes change."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks import republish
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_client import Wire
from financial_choice_market_experiment import market_offer
from financial_choice_proof import UNKNOWN
from financial_choice_release_option_native import layouts
from financial_choice_reservation_shared_budget import semantic_menu
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import audit
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT, register, update
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_paid_proof_transfer.json"
NATIVE = ROOT / "financial_choice_paid_proof_transfer_native.json"


@dataclass(frozen=True)
class Request:
    obligation: str
    paid: tuple
    terms: tuple
    cash: int


def implies(new, old):
    """Every compatible world under new observations also agrees with the old."""
    return all(former == UNKNOWN or former == current for current, former in zip(new, old, strict=True))


def feasible_refines(source, target):
    """A source recipe can run from the target's stronger paid state."""
    if (source.obligation != target.obligation or target.cash < source.cash
            or not implies(target.paid, source.paid)):
        return False
    # Terms use indices only through the caller's fixed obligation's role order.
    unknown = {i for i, bit in enumerate(target.paid) if bit == UNKNOWN}
    for scope, fee in source.terms:
        needed = set(scope) & unknown
        if needed and not any(needed <= set(available) and price <= fee for available, price in target.terms):
            return False
    return True


class ProofBook:
    def __init__(self, mode):
        self.mode = mode
        self.facts = {}
        self.eligible = defaultdict(list)
        self.count = Counter()

    def answer(self, request, verify):
        previous = self.facts.get(request)
        if previous is not None:
            self.count["identity"] += 1
            return previous
        if self.mode == "blind":
            for prior, feasible in reversed(self.eligible[request.obligation]):
                if (prior.terms == request.terms
                        and (request.cash >= prior.cash if feasible else request.cash <= prior.cash)):
                    self.count["reuse"] += 1
                    return feasible
        if self.mode == "guarded":
            for prior, feasible in reversed(self.eligible[request.obligation]):
                works = feasible_refines(prior, request) if feasible else feasible_refines(request, prior)
                if works:
                    self.count["positive" if feasible else "negative"] += 1
                    return feasible
        self.count["exact"] += 1
        feasible = verify()
        if self.mode != "fresh":
            self.facts[request] = feasible
            self.eligible[request.obligation].append((request, feasible))
        return feasible


class Obligation:
    """Independently enumerate protected worlds and condition on newly paid facts."""

    def __init__(self, layout):
        self.layout = layout
        self.roles = layout.snapshot.quote.required
        self.indices = {role: i for i, role in enumerate(self.roles)}
        self.prefix = frozenset(role for role, value in zip(self.roles, layout.snapshot.state, strict=True)
                                if value != UNKNOWN)
        self.scope = commitment((layout.snapshot.quote.body, layout.snapshot.actions,
                                 sorted(self.prefix), tuple(term.body for term in layout.old), layout.price))
        self.contexts = {}

    @cached_property
    def protected(self):
        # The historical policy can observe its original prefix and its original ordered fields.
        archived_scope = self.prefix | {role for term in self.layout.old for role in term.roles}
        unconditioned = Worlds(replace(self.layout.snapshot, state=(UNKNOWN,) * len(self.roles)))
        mask = unconditioned.support(archived_scope)
        return frozenset(world for i, world in enumerate(unconditioned.worlds) if mask & (1 << i))

    def request(self, paid, menu, cash):
        unknown = frozenset(role for role, value in zip(self.roles, paid, strict=True) if value == UNKNOWN)
        terms = tuple((tuple(sorted(self.indices[r] for r in scope)), price)
                      for scope, price in semantic_menu(menu, unknown, self.layout.price))
        return Request(self.scope, paid, terms, cash)

    def truth(self, paid, menu, cash):
        if paid not in self.contexts:
            worlds = Worlds(replace(self.layout.snapshot, state=paid))
            mask = sum(1 << i for i, row in enumerate(worlds.worlds) if row in self.protected)
            self.contexts[paid] = worlds, mask
        worlds, required = self.contexts[paid]
        return worlds.possible(menu, cash, required)


def paid_variants(layout):
    base = layout.snapshot.state
    known = [i for i, bit in enumerate(base) if bit != UNKNOWN]
    unknown = [i for i, bit in enumerate(base) if bit == UNKNOWN]
    actual = layout.case.phases[0].after
    yield "same", base
    for i in unknown[:2]:
        yield "added", (*base[:i], actual[i], *base[i + 1:])
    for i in known[:2]:
        yield "removed", (*base[:i], UNKNOWN, *base[i + 1:])
        yield "replaced", (*base[:i], 1 - base[i], *base[i + 1:])


def menu_variants(layout):
    a, b = layout.old
    yield "same", layout.old
    yield "same", ()
    yield "same", (a,)
    yield "same", (b,)
    yield "same", layout.snapshot.offers
    yield "changed", (a, replace(b, fee=b.fee + 1))
    yield "changed", republish(layout.old, (a,))
    yield "changed", tuple(p for p in layout.snapshot.offers if p not in layout.old)


def run(cases):
    scores, errors = defaultdict(Counter), []
    for layout in cases:
        obligation = Obligation(layout)
        books = {mode: ProofBook(mode) for mode in ("fresh", "identity", "blind", "guarded")}
        menus = tuple(menu_variants(layout))
        states = tuple(paid_variants(layout))
        sample = []
        # Exercise the old context first, then cross the same and modified releases with new observations.
        for (change, paid), (catalogue_change, menu), cash in product(states, menus,
                                                                     (layout.price - 1, layout.price)):
            r = obligation.request(paid, menu, cash)
            expect = obligation.truth(paid, menu, cash)
            for mode, book in books.items():
                before = book.count.copy()
                answer = book.answer(r, lambda: expect)
                scores[change, catalogue_change, mode].update(book.count - before)
                scores[change, catalogue_change, mode].update(cases=1, positive_errors=answer and not expect,
                                                               negative_errors=expect and not answer)
                if mode == "blind" and answer != expect and len(sample) < 2:
                    sample.append({"layout": layout.case.name, "paid_change": change, "catalogue": catalogue_change,
                                   "paid": paid, "cash": cash, "expected": expect, "borrowed": answer})
                if mode in ("identity", "guarded") and expect != answer:
                    raise ValueError(f"Transport changed feasibility in {layout.case.name}: {r}")
        errors.extend(sample)
    return {"layouts": len(cases), "scores": {f"{state}/{menu}": {m: scores[state, menu, m]
                          for m in ("fresh", "identity", "blind", "guarded")} for state, menu, _ in scores},
            "blind_examples": errors}


def execute_case(wire, obligation, identity, paid, menu, cash):
    layout = obligation.layout
    original = layout.case
    bundle = replace(original.bundle, dialect=wire.dialect)
    phase, = original.phases
    live = tuple(actual if value == UNKNOWN else value for actual, value in zip(phase.after, paid, strict=True))
    prefix = tuple(r for r, bit in zip(obligation.roles, paid, strict=True) if bit != UNKNOWN)
    rates, coverage = dict.fromkeys(prefix, 2), dict.fromkeys(prefix, 1)
    old = tuple(term.body for term in layout.old)
    history = {"cap": layout.price, "prefix": sorted(obligation.prefix), "current_prefix": prefix,
               "prefix_recovery": "reread", "counterfactual_prefix": True,
               "policies": [{"fixed": [term.name for term in layout.old]}]}
    phase = replace(phase, ordinary=cash + len(prefix), catalog=tuple(p.body for p in menu), after=live, coverage=coverage)
    episode = replace(original, bundle=bundle, phases=(phase,), rates=rates, premium=cash, headroom=0,
                      initial_catalogue=old, catalogue_history=history)
    h = register(wire, identity, bundle, rates, "demand_fixed", catalog=old,
                 procurement={"cap": cash, "rank": "witness", "allowed": ("aggregate",),
                              "defer_aggregate": True, "catalogue_history": history},
                 delegation={"actions": episode.choices, "stage": RETRY_MENU_BUNDLE_MINIMUM},
                 verification_cap=episode.ceiling, retry_plan=episode.plan)
    h.scoped("revise_catalog", catalog=phase.catalog)
    h.scoped("set_coverage", rates=coverage)
    update(h, bundle, (1,) * len(obligation.roles), phase.before)
    attempt = h.prepare(phase.name, choices=episode.choices)
    h.submit(attempt)
    offer = market_offer(h, attempt)
    update(h, bundle, phase.before, live)
    result = h.result("execute", attempt, market_offer=offer)
    fee = audit(wire.root, identity, episode, [result])
    observed = result["verification_debits"]
    if len(observed) != len(prefix) or {role: value for role, _, value in observed} != coverage:
        raise ValueError(f"The live paid prefix escaped its forecast in {identity}: {observed}")
    migration = result.get("conditional_proof", {}).get("market_bundle_symbolic", {}).get("migration", {})
    certified = migration.get("status") == "certified" or (not migration and result["state"] == "committed")
    truth = obligation.truth(paid, menu, cash)
    if certified != truth or (not truth and result["purchases"]):
        raise ValueError(f"Signed migration disagreed with protected worlds in {identity}: {migration}, {truth}")
    settled = result["state"] == "committed"
    if truth and live in obligation.protected and not settled:
        raise ValueError(f"A protected realization did not settle in {identity}")
    return {"certified": int(certified), "settled": int(settled), "fee": fee}


def replay(root, order, selected):
    public = provision(root)
    rows, counts = {}, defaultdict(Counter)
    for j, layout in enumerate(selected):
        obligation = Obligation(layout)
        states = {}
        for name, state in paid_variants(layout):
            states.setdefault(name, state)
        # Keep the old terms, a smaller menu, and an independent alternative catalogue.
        menu_set = (("old", layout.old), ("reduced", layout.old[1:]),
                    ("alternative", tuple(p for p in layout.snapshot.offers if p not in layout.old)))
        books = {mode: ProofBook(mode) for mode in ("blind", "guarded")}
        for i, (change, paid) in enumerate(states.items()):
            dialect = order[(j + i) % len(order)]
            with Wire(root, f"paid-proof-{j}-{i}-{dialect}", dialect, public, response_timeout=60) as wire:
                for menu_name, menu in menu_set:
                    for cash in (layout.price - 1, layout.price):
                        r = obligation.request(paid, menu, cash)
                        reference = obligation.truth(paid, menu, cash)
                        guesses = {mode: book.answer(r, lambda: reference) for mode, book in books.items()}
                        identity = f"{layout.case.name}-{change}-{menu_name}-{cash}"
                        row = execute_case(wire, obligation, identity, paid, menu, cash)
                        row.update(blind_error=int(guesses["blind"] != reference),
                                   guarded_error=int(guesses["guarded"] != reference))
                        rows[identity] = row
                        counts[change].update(cases=1, **row)
    return {"layouts": [l.case.name for l in selected], "summary": counts, "rows": rows}


def native(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-paid-proof-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()))
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Paid proof transitions depended on the signed interface")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    report = (native if args.native else run)(tuple(layouts()))
    save_or_check(NATIVE if args.native else OUT, report, args.record)
    print(json.dumps(report["summary" if args.native else "scores"]))
