"""Independent, paired catalogue-width and paid-prefix scaling experiments."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from random import Random
from statistics import median
from time import process_time_ns

from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_catalog_migration import certify_proposal, historical_support, migrate
from financial_choice_catalog_proof_transfer import make_terms, make_witness
from financial_choice_catalog_screening import proof_roles, screen_migration
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_certificate_bound import price_bounds
from financial_choice_certificate_core import Core, CoreProof, procure_core, structural_priority
from financial_choice_certificate_core_native import live_route
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import FAMILIES, Snapshot, layout
from financial_choice_rpc_experiment import ROOT

OUT = ROOT / "financial_choice_wide_catalogue.json"
ANTICHAIN = OUT.with_name(f"{OUT.stem}_antichain.json")
WIDTHS = (8, 16, 32)
REGIMES = "distinct", "overlap"
LAYOUTS = 4
ARMS = "exact", "shared_space", "always_bound", "gated_bound", "projected", "envelope", "both"


@dataclass(frozen=True)
class Case:
    reference: Snapshot
    snapshot: Snapshot
    policies: tuple
    history_cap: int
    truth: tuple
    core: Core | None
    proposal: dict | None
    debit: int
    regime: str
    stage: int

    @property
    def group(self):
        return f"{self.regime}-{len(self.snapshot.offers)}"


def unobserved(snapshot):
    return frozenset(role for role, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit == UNKNOWN)


def prepare(snapshot):
    return SymbolicBundles(snapshot.quote, snapshot.actions, snapshot.state, max_nodes=250000, minimum=True)


def original(snapshot):
    planner = prepare(snapshot)
    cap = min(snapshot.caps)
    _, optimum, _ = migrate(planner, snapshot.offers, snapshot.caps, snapshot.rates, 0)
    _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
    policies = (optimum.description, {"fixed": [p.name for p in fixed]})
    table = Worlds(snapshot)
    required = protected_worlds(table, snapshot.offers, policies, cap)
    witness = make_witness(table, required, make_terms(snapshot.offers, unobserved(snapshot), cap), cap)
    if witness is None:
        return policies, None
    proof = CoreProof(table, required, witness)
    scopes, _ = proof.greedy(structural_priority(snapshot.quote))
    return policies, proof.as_core(scopes)


def protected_worlds(table, offers, policies, cap):
    result = 0
    for policy in policies:
        covered, _ = table.check_plan(offers, policy, cap)
        result |= covered
    return result


def update_core(core, snapshot):
    if core is None:
        return None
    state = dict(zip(snapshot.quote.required, snapshot.state, strict=True))
    flag = state.get(core.guard, UNKNOWN)
    unknown = unobserved(snapshot)
    branches = tuple(tuple(scope & unknown for scope in group) for group in core.branches)
    return Core(None, (branches[flag],)) if flag != UNKNOWN else Core(core.guard, branches)


def remap(core, snapshot):
    active = update_core(core, snapshot)
    if active is None:
        return None
    unknown = unobserved(snapshot)
    cap = min(snapshot.caps)
    candidate = procure_core(active, make_terms(snapshot.offers, unknown, cap), cap)
    return live_route(candidate, snapshot.offers, unknown) if candidate is not None else None


def products(reference, regime, stage):
    random = Random(f"wide-menu-v1:{reference.name}:{regime}:{stage}")
    inherited = list(reference.offers)
    if stage:
        index = random.randrange(len(inherited))
        changed = inherited.pop(index)
        inherited.append(replace(changed, fee=changed.fee + 2))
        inherited.pop(random.randrange(len(inherited) - 1))
    used = {frozenset(p.roles) for p in inherited}
    while len(inherited) < max(WIDTHS):
        if regime == "overlap" and len(inherited) % 3 == 0:
            scope = frozenset(random.choice(inherited).roles)
        else:
            scope = frozenset(random.sample(reference.quote.required, random.randrange(2, 7)))
            if scope in used:
                continue
        used.add(scope)
        inherited.append(Product("new", "aggregate", tuple(sorted(scope)), 1 + len(scope) // 3 + random.randrange(3)))
    return tuple(replace(product, name=f"v{stage}-offer-{index:02d}") for index, product in enumerate(inherited))


def fixtures():
    random = Random(9157720)
    for family in FAMILIES:
        for i in range(LAYOUTS):
            base = layout(family, 100 + i, random)
            reference = replace(base, caps=tuple(c + 2 for c in base.caps))
            policies, core = original(reference)
            truth = tuple(bit if bit != UNKNOWN else random.randrange(2) for bit in reference.state)
            future_roles = random.sample(sorted(unobserved(reference)), 2)
            costs = tuple(random.randrange(1, 3) for _ in future_roles)
            for stage in range(3):
                debit = sum(costs[:stage])
                paid = set(future_roles[:stage])
                state = tuple(value if role in paid else bit
                              for role, value, bit in zip(reference.quote.required, truth, reference.state, strict=True))
                cash, ordinary, premium = reference.caps
                caps = cash - debit, ordinary - debit, premium
                for regime in REGIMES:
                    menu = products(reference, regime, stage)
                    for width in WIDTHS:
                        snapshot = replace(reference, state=state, caps=caps, offers=menu[:width])
                        yield Case(reference, snapshot, policies, min(reference.caps), truth, core,
                                   remap(core, snapshot), debit, regime, stage)


def check_gate(case):
    snapshot = case.snapshot
    cap = min(snapshot.caps)
    relevant = unobserved(snapshot)
    sizes = [len(relevant.intersection(p.roles)) for p in snapshot.offers if p.fee <= cap]
    return len(sizes) >= 16 and sum(sizes) >= 80


def solve(case, arm):
    snapshot = case.snapshot
    planner = prepare(snapshot)
    historical_prefix = set(case.reference.quote.required) - unobserved(case.reference)
    target = historical_support(planner, case.reference.offers, case.policies, case.history_cap, historical_prefix)
    offers, caps, rates = snapshot.offers, snapshot.caps, snapshot.rates
    if arm in ("shared_space", "projected", "envelope", "both"):
        _, plan, stats = screen_migration(planner, offers, caps, rates, target,
                                          reduce=arm in ("projected", "both"), bound=arm in ("envelope", "both"))
    else:
        stats = Counter()
        plan = None
        if arm == "always_bound" or arm == "gated_bound" and check_gate(case):
            proposal = remap(case.core, snapshot)
            if proposal is not None:
                stats["bound_attempted"] += 1
                candidate = certify_proposal(planner, offers, caps, target, proposal)
                if candidate is not None:
                    _, _, floor = price_bounds(planner, offers, min(caps), candidate)
                    if floor == candidate.cost:
                        plan = candidate
                        stats["bound_accepted"] += 1
        if plan is None:
            _, plan, stats["checked"] = migrate(planner, offers, caps, rates, target)
    return plan, target, planner, stats


def outcome(plan):
    return None if plan is None else (plan.coverage, plan.cost)


def actual_fee(worlds, index, menu, policy):
    if "fixed" in policy:
        orders = policy["fixed"]
    else:
        guard = worlds.worlds[index][worlds.roles[policy["condition"]]]
        orders = (policy["first"], policy["yes"] if guard else policy["no"])
    known, fee = frozenset(), 0
    for name in orders:
        if name is None or worlds.support(known) & (1 << index):
            break
        known |= frozenset(menu[name].roles)
        fee += menu[name].fee
    return bool(worlds.support(known) & (1 << index)), fee


def exhaustive_worlds(worlds, products, cap, required, unknown, *, must_observe=frozenset()):
    affordable = tuple(p for p in products if p.fee <= cap)
    before = worlds.support(frozenset())
    best = (-before.bit_count(), 0) if not must_observe and not required & ~before else None
    upfront = len(worlds.worlds) if must_observe else (worlds.all & ~before).bit_count()
    for first in affordable:
        initial = frozenset(first.roles)
        paid = worlds.support(initial) if must_observe <= initial else 0
        offers = [(paid, 0)] if must_observe <= initial else []
        for second in affordable:
            combined = initial.union(second.roles)
            if second != first and first.fee + second.fee <= cap and must_observe <= combined:
                offers.append((worlds.support(combined), second.fee))
        for guard in (None, *unknown.intersection(first.roles)):
            yes = 0 if guard is None else worlds.true(guard)
            branches = []
            for side in (worlds.all ^ yes, yes):
                owed = (side & ~paid).bit_count()
                goals = required & side
                choices = ((-(side & after).bit_count(), charge * owed) for after, charge in offers
                           if not goals & ~after)
                chosen = min(choices, default=None)
                if chosen is None:
                    break
                branches.append(chosen)
            if len(branches) == 2:
                value = (sum(x[0] for x in branches),
                         first.fee * upfront + sum(x[1] for x in branches))
                if best is None or value < best:
                    best = value
    return (-best[0], best[1]) if best is not None else None


def check(case, arm, plan, target, planner, world_rows, old):
    index, worlds, required = world_rows
    if planner.count(target) != required.bit_count():
        raise ValueError("Historical success changed after conditioning on new paid evidence")
    covered_truth = bool(required & (1 << index))
    if planner.diagram.value(target, case.truth) != covered_truth:
        raise ValueError("Symbolic history disagreed on the held-out truth")
    if outcome(old) != outcome(plan):
        raise ValueError(f"{case.snapshot.name} {case.group} stage {case.stage}: {arm} changed the exact objective")
    if plan is None:
        return Counter(settled=0, actual_fee=case.debit)
    coverage, expected = worlds.check_plan(case.snapshot.offers, plan.description, min(case.snapshot.caps))
    if (coverage.bit_count(), expected) != outcome(plan) or required & ~coverage:
        raise ValueError(f"{case.snapshot.name} {case.group} {arm} failed raw-world route audit")
    settled, fee = actual_fee(worlds, index, {p.name: p for p in case.snapshot.offers}, plan.description)
    if covered_truth and not settled:
        raise ValueError("A policy lost a historical settlement in the realized world")
    return Counter(settled=settled, actual_fee=fee + case.debit,
                   coverage=plan.coverage, world_fee=plan.cost)


def run(cases):
    totals = defaultdict(lambda: defaultdict(Counter))
    archived = {}
    for case in cases:
        snapshot = case.snapshot
        initial = case.reference
        if initial.name not in archived:
            table = Worlds(initial)
            old_success = protected_worlds(table, initial.offers, case.policies, case.history_cap)
            archived[initial.name] = {world for i, world in enumerate(table.worlds) if old_success & (1 << i)}
        worlds = Worlds(snapshot)
        required = sum(1 << i for i, world in enumerate(worlds.worlds) if world in archived[initial.name])
        audit = worlds.worlds.index(case.truth), worlds, required
        exact, target, planner, stats = solve(case, "exact")
        independent = exhaustive_worlds(worlds, snapshot.offers, min(snapshot.caps), required, unobserved(snapshot))
        if independent != outcome(exact) or any(planner.diagram.value(target, world) != bool(required & (1 << i))
                                                 for i, world in enumerate(worlds.worlds)):
            raise ValueError("Raw enumeration disagreed with the paid history or exact procurement objective")
        for arm in ARMS:
            plan, target, planner, stats = (exact, target, planner, stats) if arm == "exact" else solve(case, arm)
            cell = totals[case.group][arm]
            cell.update(cases=1, feasible=plan is not None, proposed=case.proposal is not None,
                        aggregate_products=len(snapshot.offers), absolute_debits=case.debit)
            cell.update(check(case, arm, plan, target, planner, audit, exact))
            cell.update(stats)
    return {group: dict(cols) for group, cols in sorted(totals.items())}


def time_arms(cases, repeats):
    collected = defaultdict(list)
    for trial in range(repeats):
        totals = Counter()
        arms = ARMS[trial % len(ARMS):] + ARMS[:trial % len(ARMS)]
        for case in cases:
            for arm in arms:
                begin = process_time_ns()
                solve(case, arm)
                totals[case.group, arm] += process_time_ns() - begin
        for key, elapsed in totals.items():
            collected[key].append(elapsed / 1_000_000)
    return {group: {arm: round(median(collected[group, arm]), 2) for arm in ARMS}
            for group in sorted({case.group for case in cases})}


def antichain(cases):
    """Generate diagnostic menus where projected products cannot dominate one another."""
    for case in cases:
        snapshot = case.snapshot
        if case.regime != "distinct" or len(snapshot.offers) != max(WIDTHS):
            continue
        planner = prepare(snapshot)
        history = set(case.reference.quote.required) - unobserved(case.reference)
        target = historical_support(planner, case.reference.offers, case.policies, case.history_cap, history)
        roles = sorted(proof_roles(planner, target))
        if len(roles) < 5:
            continue
        samples = list(combinations(roles, len(roles) // 2))
        random = Random(f"antichain-v1:{snapshot.name}:{case.stage}")
        random.shuffle(samples)
        fee = max(1, min(snapshot.caps) // 2)
        menu = tuple(Product(f"independent-{i:02d}", "aggregate", scope, fee)
                     for i, scope in enumerate(samples[:max(WIDTHS)]))
        live = replace(snapshot, offers=menu)
        yield replace(case, snapshot=live, proposal=remap(case.core, live), regime="antichain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--antichain", action="store_true")
    parser.add_argument("--timing", type=int, default=0, metavar="REPEATS")
    args = parser.parse_args()
    cases = list(fixtures())
    if args.antichain:
        cases = list(antichain(cases))
    if args.timing > 0:
        print(json.dumps({"cpu_ms_median": time_arms(cases, args.timing)}))
    else:
        result = run(cases)
        save_or_check(ANTICHAIN if args.antichain else OUT, result, args.record)
        print(json.dumps(result))
