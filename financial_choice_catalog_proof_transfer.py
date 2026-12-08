"""Replay portable procurement certificates over evolving catalogues."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from random import Random
from statistics import median
from time import process_time_ns

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_shocks import SHOCKS, change
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_shared_budget import semantic_menu
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_proof_transfer.json"
REGIMES = "identifiers", "catalogue", "catalogue_and_cash"
CHAINS = 5
VERSIONS_PER_CHAIN = 12


@dataclass(frozen=True)
class Term:
    scope: frozenset
    fee: int


@dataclass(frozen=True)
class Witness:
    first: Term | None
    guard: str | None = None
    low: Term | None = None
    high: Term | None = None


def dominates(offered, required):
    return required.scope <= offered.scope and offered.fee <= required.fee


def transport(witness, terms, cap):
    if witness.first is None:
        return witness
    for first in terms:
        if first.fee > cap or not witness.first.scope <= first.scope:
            continue
        branches = []
        for suffix in (witness.low, witness.high):
            if suffix is None or suffix.scope <= first.scope:
                branches.append(None)
                continue
            residual = suffix.scope - first.scope
            replacement = min((term for term in terms if residual <= term.scope),
                              key=lambda term: term.fee, default=None)
            if replacement is None or first.fee + replacement.fee > cap:
                break
            branches.append(replacement)
        if len(branches) == 2:
            return Witness(first, witness.guard, *branches)
    return None


def make_witness(table, protected, terms, cap):
    if not protected & ~table.support(frozenset()):
        return Witness(None)
    for first in terms:
        after = [(None, table.support(first.scope))]
        after.extend((second, table.support(first.scope | second.scope)) for second in terms
                     if second != first and first.fee + second.fee <= cap)
        for second, supported in after:
            if not protected & ~supported:
                return Witness(first, None, second, second)
        for role in sorted(first.scope):
            mask = table.true(role)
            sides = []
            for region in (protected & ~mask, protected & mask):
                for second, supported in after:
                    if not region & ~supported:
                        sides.append(second)
                        break
            if len(sides) == 2:
                return Witness(first, role, *sides)
    return None


def check_witness(table, protected, terms, cap, witness):
    available = {term: f"evidence-{i}" for i, term in enumerate(terms)}
    menu = tuple(Product(name, "aggregate", tuple(sorted(term.scope)), term.fee)
                 for term, name in available.items())
    if witness.guard is None:
        fixed = [available[term] for term in (witness.first, witness.low) if term is not None]
        policy = {"fixed": fixed}
    else:
        policy = {"first": available[witness.first], "condition": witness.guard,
                  "no": available.get(witness.low), "yes": available.get(witness.high)}
    actual, _ = table.check_plan(menu, policy, cap)
    if protected & ~actual:
        raise ValueError("A transported procurement witness lost a protected world")


class ProofReplay:
    def __init__(self, prove, *, transport_positive=False, transport_negative=False):
        self.equal = {}
        self.positive = {}
        self.negative = []
        self.prove = prove
        self.transport_positive = transport_positive
        self.transport_negative = transport_negative
        self.counts = Counter()

    def remember(self, key, witness, kind):
        self.counts[kind] += 1
        self.equal[key] = witness
        if witness is not None and self.transport_positive:
            self.positive[witness] = None
        if witness is None and self.transport_negative and kind == "exact":
            self.negative.append(key)
        return witness

    def verify(self, terms, cap):
        key = terms, cap
        if key in self.equal:
            self.counts["equal"] += 1
            return self.equal[key]
        if self.transport_positive:
            for witness in self.positive:
                self.counts["positive_checks"] += 1
                replacement = transport(witness, terms, cap)
                if replacement is not None:
                    return self.remember(key, replacement, "positive")
        if self.transport_negative:
            for prior, ceiling in self.negative:
                if ceiling >= cap:
                    self.counts["negative_checks"] += 1
                    if all(any(dominates(richer, term) for richer in prior) for term in terms):
                        return self.remember(key, None, "negative")
        return self.remember(key, self.prove(terms, cap), "exact")


def changes(snapshot):
    interventions = {}
    for p in snapshot.offers:
        rows = [p]
        for shock in SHOCKS:
            rows.append(next((q for q in change(snapshot, p.name, shock) if q.name == p.name), None))
        interventions[p.name] = rows
    return interventions


def sequence(snapshot, choices, chain, regime, *, seed="catalog-proof-transfer-v1"):
    rng = Random(f"{seed}:{snapshot.name}:{chain}")
    base = min(snapshot.caps)
    vendor = {p.name: 0 for p in snapshot.offers}
    for revision in range(VERSIONS_PER_CHAIN):
        change_id = rng.choice(tuple(vendor))
        new_state = rng.choice([i for i in range(len(SHOCKS) + 1) if i != vendor[change_id]])
        if revision:
            vendor[change_id] = new_state
        offset = rng.choice((-1, 0, 0, 1))
        limit = max(0, base + offset) if regime == "catalogue_and_cash" and revision else base
        active = (choices[name][state if regime != "identifiers" else 0] for name, state in vendor.items())
        yield tuple(replace(offer, name=f"{offer.name}@{revision}") for offer in active if offer is not None), limit


def context(snapshot, history):
    table = Worlds(snapshot)
    protected = 0
    for label in ("fixed", *VERSIONS):
        proved, _ = table.check_plan(snapshot.offers, history[label]["plan"], min(snapshot.caps))
        protected |= proved
    unknown = frozenset(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit == UNKNOWN)
    return table, protected, unknown


def proof_arms(prove):
    return {"equal": ProofReplay(prove), "positive": ProofReplay(prove, transport_positive=True),
            "bidirectional": ProofReplay(prove, transport_positive=True, transport_negative=True)}


def make_terms(menu, unknown, cap):
    return tuple(Term(frozenset(scope), price) for scope, price in semantic_menu(menu, unknown, cap))


def evaluate(snapshot, history):
    table, protected, unknown = context(snapshot, history)
    choices = changes(snapshot)
    totals = {}
    for regime in REGIMES:
        sums = defaultdict(Counter)
        for chain in range(CHAINS):
            arms = proof_arms(lambda terms, cap: make_witness(table, protected, terms, cap))
            for menu, cap in sequence(snapshot, choices, chain, regime):
                cold = table.possible(menu, cap, protected)
                sums["cold"]["exact"] += 1
                sums["cold"]["feasible"] += cold
                terms = make_terms(menu, unknown, cap)
                for arm in arms.values():
                    witness = arm.verify(terms, cap)
                    if (witness is not None) != cold:
                        raise ValueError(f"{snapshot.name} {regime} disagreed with raw-catalogue verification")
                    if witness is not None:
                        check_witness(table, protected, terms, cap, witness)
            for name, arm in arms.items():
                sums[name].update(arm.counts)
        totals[regime] = sums
    return totals


def run():
    old = billing.load(PRIOR)["layout_results"]
    results, totals = {}, {name: defaultdict(Counter) for name in REGIMES}
    for snapshot in holdout():
        data = evaluate(snapshot, old[snapshot.name]["arms"])
        results[snapshot.name] = data
        for regime, counts in data.items():
            for arm, outcome in counts.items():
                totals[regime][arm].update(outcome)
    return {"summary": totals, "layouts": results}


def time_arms(repeats):
    history = billing.load(PRIOR)["layout_results"]
    samples = defaultdict(list)
    for _ in range(repeats):
        totals = Counter()
        for snapshot in holdout():
            choices = changes(snapshot)
            queries = {regime: [list(sequence(snapshot, choices, chain, regime)) for chain in range(CHAINS)]
                       for regime in REGIMES}
            for label in ("cold", "equal", "positive", "bidirectional"):
                for regime in REGIMES:
                    table, protected, unknown = context(snapshot, history[snapshot.name]["arms"])
                    start = process_time_ns()
                    for chain in queries[regime]:
                        if label == "cold":
                            for menu, cap in chain:
                                table.possible(menu, cap, protected)
                        else:
                            arm = proof_arms(lambda terms, cap: make_witness(table, protected, terms, cap))[label]
                            for menu, cap in chain:
                                arm.verify(make_terms(menu, unknown, cap), cap)
                    totals[regime, label] += process_time_ns() - start
        for key, elapsed in totals.items():
            samples[key].append(elapsed / 1_000_000)
    return {regime: {label: round(median(values), 1) for (category, label), values in samples.items()
                     if category == regime}
            for regime in REGIMES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--timing", type=int, default=0, metavar="REPEATS")
    args = parser.parse_args()
    if args.timing > 0:
        print(json.dumps({"cpu_ms_median": time_arms(args.timing)}))
    else:
        result = run()
        save_or_check(OUT, result, args.record)
        print(json.dumps(result["summary"]))
