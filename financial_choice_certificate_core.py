"""Test whether smaller semantic witnesses travel farther across supplier changes."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from financial_choice_catalog_proof_transfer import (
    CHAINS,
    PRIOR,
    Witness,
    changes,
    check_witness,
    context,
    make_terms,
    make_witness,
    sequence,
    transport,
)
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_certificate_core.json"
FROZEN_SEQUENCE = "certificate-core-v1"
ARMS = ("original", "projected", "greedy", "frontier")
NO_ROLES = frozenset()


@dataclass(frozen=True)
class Core:
    guard: str | None
    branches: tuple


def witness_scope(witness):
    first = witness.first.scope if witness.first is not None else NO_ROLES
    sides = (witness.low,) if witness.guard is None else (witness.low, witness.high)
    return tuple((first | side.scope if side is not None else first) - {witness.guard} for side in sides)


class CoreProof:
    def __init__(self, table, protected, witness):
        self.table = table
        self.guard = witness.guard
        self.upper = witness_scope(witness)
        if self.guard is None:
            self.flag = NO_ROLES
            self.regions = (protected,)
        else:
            self.flag = frozenset({self.guard})
            yes = table.true(self.guard)
            self.regions = (protected & ~yes, protected & yes)

    def miss(self, branch, scope):
        return self.regions[branch] & ~self.table.support(scope | self.flag)

    def accepts(self, branches):
        return len(branches) == len(self.upper) and all(
            scope <= upper and not self.miss(idx, scope)
            for idx, (scope, upper) in enumerate(zip(branches, self.upper, strict=True))
        )

    def as_core(self, branches):
        return Core(self.guard, tuple((scope,) for scope in branches))

    def greedy(self, priority):
        reduced = []
        counts = 0
        for branch, upper in enumerate(self.upper):
            scope = upper
            for role in sorted(upper, key=priority):
                trial = scope - {role}
                counts += 1
                if not self.miss(branch, trial):
                    scope = trial
            reduced.append(scope)
        return tuple(reduced), counts

    def frontier(self):
        reduced = []
        counts = 0
        for branch, upper in enumerate(self.upper):
            smaller = []
            for size in range(len(upper) + 1):
                for symbols in combinations(sorted(upper), size):
                    scope = frozenset(symbols)
                    if any(earlier <= scope for earlier in smaller):
                        continue
                    counts += 1
                    if not self.miss(branch, scope):
                        smaller.append(scope)
            reduced.append(tuple(smaller))
        return Core(self.guard, tuple(reduced)), counts


def procure_core(core, terms, cap):
    if core.guard is None and NO_ROLES in core.branches[0]:
        return Witness(None)
    best = None
    for first in terms:
        if first.fee > cap or (core.guard is not None and core.guard not in first.scope):
            continue
        branches = []
        for alternatives in core.branches:
            residual = tuple(scope - first.scope for scope in alternatives)
            if NO_ROLES in residual:
                branches.append(None)
                continue
            continuation = min((term for term in terms if any(missing <= term.scope for missing in residual)),
                               key=lambda term: term.fee, default=None)
            if continuation is None or first.fee + continuation.fee > cap:
                break
            branches.append(continuation)
        if len(branches) != len(core.branches):
            continue
        fee = first.fee + max((p.fee for p in branches if p is not None), default=0)
        if best is None or fee < best[0]:
            best = fee, Witness(first, core.guard, branches[0], branches[-1])
    return best[1] if best is not None else None


def structural_priority(quote):
    weight = Counter()
    for option in quote.choices:
        for tier in option.tiers:
            weight.update(dict(zip(quote.required, tier.weights, strict=True)))
            weight.update({role: tier.floor + 1 for role in tier.mandatory})
    return lambda role: (weight[role], role)


def public_relevance(snapshot, proof):
    prior = {role: bit for role, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit in (0, 1)}
    proposals = []
    for branch, upper in enumerate(proof.upper):
        known = prior if proof.guard is None else {**prior, proof.guard: branch}
        active = set()
        for option in snapshot.quote.choices:
            for tier in sorted(option.tiers, key=lambda row: row.price):
                weights = dict(zip(snapshot.quote.required, tier.weights, strict=True))
                mandatory = set(tier.mandatory)
                if any(known.get(role) == 0 for role in mandatory):
                    continue
                minimum = sum(weights[role] for role, bit in known.items() if bit == 1)
                remaining = {role for role, weight in weights.items() if weight and role not in known}
                if minimum + sum(weights[role] for role in remaining) < tier.floor:
                    continue
                unknown_mandatory = mandatory - known.keys()
                active.update(unknown_mandatory)
                if minimum < tier.floor:
                    active.update(remaining)
                elif not unknown_mandatory:
                    break
        proposals.append(upper & active)
    return tuple(proposals)


def future(snapshot, unknown, *, seed=FROZEN_SEQUENCE):
    choices = changes(snapshot)
    for chain in range(CHAINS):
        versions = sequence(snapshot, choices, chain, "catalogue_and_cash", seed=seed)
        next(versions)
        for menu, cap in versions:
            yield menu, make_terms(menu, unknown, cap), cap


def prepare(snapshot, history):
    table, protected, unknown = context(snapshot, history)
    original, proof = anchor_proof(snapshot, table, protected, unknown)
    return table, protected, unknown, original, proof


def anchor_proof(snapshot, table, protected, unknown):
    cap = min(snapshot.caps)
    original = make_witness(table, protected, make_terms(snapshot.offers, unknown, cap), cap)
    if original is None:
        raise ValueError("A historical reference must have a valid witness in the old catalogue")
    proof = CoreProof(table, protected, original)
    if not proof.accepts(proof.upper):
        raise ValueError("Projection from the lawful historical witness failed")
    return original, proof


def size(terms):
    return sum(map(len, terms))


def describe(core):
    return [[sorted(scope) for scope in branch] for branch in core.branches]


def evaluate(snapshot, history):
    table, protected, unknown, original, proof = prepare(snapshot, history)
    projected = proof.as_core(proof.upper)
    greedy, deletions = proof.greedy(structural_priority(snapshot.quote))
    greedy_core = proof.as_core(greedy)
    frontier, subset_checks = proof.frontier()
    counters = {arm: Counter() for arm in ("exact", *ARMS)}
    for menu, terms, cap in future(snapshot, unknown):
        feasible = table.possible(menu, cap, protected)
        counters["exact"].update(versions=1, transfer=feasible)
        witnesses = {"original": transport(original, terms, cap),
                     "projected": procure_core(projected, terms, cap),
                     "greedy": procure_core(greedy_core, terms, cap),
                     "frontier": procure_core(frontier, terms, cap)}
        ordered = [witnesses[arm] is not None for arm in ARMS] + [feasible]
        if ordered != sorted(ordered):
            raise ValueError(f"{snapshot.name} certified an invalid reduction or lost a reusable witness")
        for label, witness in witnesses.items():
            counters[label].update(versions=1, transfer=witness is not None)
            if witness is not None:
                check_witness(table, protected, terms, cap, witness)
    counters["projected"].update(fields=size(proof.upper))
    counters["greedy"].update(fields=size(greedy), proof_checks=deletions)
    counters["frontier"].update(alternatives=sum(map(len, frontier.branches)), proof_checks=subset_checks)
    return {"summary": counters, "guard": original.guard, "projected": describe(projected),
            "greedy": describe(greedy_core), "frontier": describe(frontier)}


def run():
    old = billing.load(PRIOR)["layout_results"]
    totals, layouts = defaultdict(Counter), {}
    for snapshot in holdout():
        data = evaluate(snapshot, old[snapshot.name]["arms"])
        layouts[snapshot.name] = data
        for label, outcome in data["summary"].items():
            totals[label].update(outcome)
    return {"summary": totals, "layouts": layouts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["summary"]))
