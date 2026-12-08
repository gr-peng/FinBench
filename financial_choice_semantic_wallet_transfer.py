"""Hold out quote layouts when evaluating the cost of resolving a schema dispute."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_catalog_migration import migrate
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import FAMILIES, layout
from financial_choice_rpc_experiment import ROOT
from financial_choice_wide_catalogue import exhaustive_worlds, unobserved

OUT = ROOT / "financial_choice_semantic_wallet_transfer.json"
FEES = ROOT / "financial_choice_semantic_fee_ablation.json"
ARMS = "union", "always", "exhaustive", "adaptive", "one_proposal"
LAYOUTS = 3
CATALOGUES = 12


@dataclass(frozen=True)
class Contract:
    source: object
    current: object
    catalogue_history: dict
    bridges: dict
    worlds: Worlds
    masks: dict


@dataclass(frozen=True)
class MarketCase:
    contract: Contract
    name: str
    market: tuple
    probes: dict
    cash: int
    stratum: str


def project_old_world(world, source, current, bridge):
    values = dict(zip(current.quote.required, world, strict=True))
    return tuple(int(all(bool(values[r]) == sign for r, sign in bridge[role])) for role in source.quote.required)


def cases():
    seed = Random(5215043)
    for family in FAMILIES:
        for index in range(LAYOUTS):
            snapshot = layout(family, 500 + index, seed)
            permitted = min(4, *snapshot.caps)
            compiler = SymbolicBundles(snapshot.quote, snapshot.actions, snapshot.state, minimum=True)
            _, old, _ = migrate(compiler, snapshot.offers, (permitted,) * 3, snapshot.rates, 0)
            paid = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
            history = {"cap": permitted, "prefix": paid, "policies": [old.description]}
            archival = counterfactual_worlds(snapshot, history)
            # Pick three semantically active source fields while keeping reserve anchors out of the substitutions.
            active = sorted({role for option in snapshot.quote.choices for tier in option.tiers for role, weight in
                             zip(snapshot.quote.required, tier.weights, strict=True) if weight})
            disputed, alternate, gate = seed.sample(active, 3)
            unchanged = {role: ((role, True),) for role in snapshot.quote.required}
            bridges = {"prior": unchanged, "alias": {**unchanged, disputed: ((alternate, True),)},
                       "split": {**unchanged, disputed: ((disputed, True), (gate, True))}}
            current = replace(snapshot, state=(UNKNOWN,) * len(snapshot.state), offers=(),
                              quote=replace(snapshot.quote, evidence_schema="registry-v2"))
            worlds = Worlds(current)
            masks = {name: sum(1 << i for i, world in enumerate(worlds.worlds)
                                if project_old_world(world, snapshot, current, bridge) in archival)
                     for name, bridge in bridges.items()}
            contract = Contract(snapshot, current, history, bridges, worlds, masks)
            for draw in range(CATALOGUES):
                # Cross wide bundles with granular bundles and a fixed cash grid without checking any outcomes.
                size = 1 if draw % 2 else 3
                groups = tuple(combinations(active, size))
                products = tuple(Product(f"quote-{i}", "aggregate", scope, seed.randint(1, 3))
                                 for i, scope in enumerate(seed.sample(groups, min(len(groups), 5))))
                cash = 2 + draw % 4
                probes = {f"audit-{name}": {"fee": seed.randint(1, 2), "answers": {
                    bridge: bridge == name for bridge in bridges
                }} for name in bridges}
                yield MarketCase(contract, f"{snapshot.name}-{draw:02d}", products, probes, cash, "sparse")
                extra = Random(f"expanded-market-v1:{snapshot.name}:{draw}")
                sizes = extra.sample(range(2, min(len(active), 6) + 1), 2)
                scope = [tuple(sorted(extra.sample(active, size))) for size in sizes]
                scoped = tuple(Product(f"restated-{i}", "aggregate", roles, extra.randint(2, 4))
                               for i, roles in enumerate(scope))
                history = tuple(replace(p, name=f"restated-{i + 2}", fee=p.fee + extra.randrange(2))
                                for i, p in enumerate(extra.sample(list(snapshot.offers), 3)))
                top = (Product("comprehensive", "aggregate", tuple(active), extra.randint(4, 6)),) if draw % 3 == 0 else ()
                yield MarketCase(contract, f"{snapshot.name}-expanded-{draw:02d}", (*scoped, *history, *top),
                                 probes, cash + 1, "expanded")


class Proofs:
    def __init__(self, case, *, use_bound=True):
        self.case = case
        self.cache = {}
        self.searches = 0
        self.rejected_by_scope = 0
        self.use_bound = use_bound
        self.envelopes = {}

    def mask(self, names):
        combined = 0
        for name in names:
            combined |= self.case.contract.masks[name]
        return combined

    def partial(self, name, answer):
        return tuple(key for key, value in self.case.probes[name]["answers"].items() if value is answer)

    def solve(self, names, cap):
        target = self.mask(names)
        key = target, cap
        if key not in self.cache:
            contract = self.case.contract
            if self.use_bound and cap not in self.envelopes:
                scope = frozenset(r for p in self.case.market if p.fee <= cap for r in p.roles)
                self.envelopes[cap] = contract.worlds.support(scope)
            if self.use_bound and target & ~self.envelopes[cap]:
                self.rejected_by_scope += 1
                self.cache[key] = None
            else:
                self.searches += 1
                self.cache[key] = exhaustive_worlds(contract.worlds, self.case.market, cap, target,
                                                    unobserved(contract.current))
        return self.cache[key]


def quality(plans, fee, worlds):
    if any(plan is None for plan in plans):
        return (-1, 0)
    return min(plan[0] for plan in plans), -max(plan[1] for plan in plans) - fee * len(worlds.worlds)


def propose(case, proof):
    # An inexpensive upper bound for each branch ignores the two-order purchase limit.
    table = case.contract.worlds
    nominees = []
    for name, probe in case.probes.items():
        cap = case.cash - probe["fee"]
        if cap < 0:
            continue
        roles = frozenset(r for p in case.market if p.fee <= cap for r in p.roles)
        visible = table.support(roles)
        if all(not proof.mask(proof.partial(name, bit)) & ~visible for bit in (False, True)):
            nominees.append((-visible.bit_count(), probe["fee"], name))
    return min(nominees)[-1] if nominees else None


def judge(case, arm, proposal=None):
    proof = Proofs(case, use_bound=arm in ("adaptive", "one_proposal", "ranked"))
    world = case.contract.worlds
    tests = sorted((name for name, p in case.probes.items() if arm == "free_query" or p["fee"] <= case.cash),
                   key=lambda name: (case.probes[name]["fee"], name))
    selected, fee = None, 0
    if arm == "always":
        branches = (None, None)
        tests = tests[:1]
    else:
        initial = proof.solve(tuple(case.contract.bridges), case.cash)
        branches = (initial, initial)
        if arm == "one_proposal":
            proposed = propose(case, proof)
            tests = [proposed] if proposed is not None else []
        elif arm == "ranked":
            tests = [proposal] if proposal in tests else []
        elif arm == "union":
            tests = []
    value = quality(branches, fee, world)
    for name in tests:
        debit = 0 if arm == "free_query" else case.probes[name]["fee"]
        low = proof.solve(proof.partial(name, False), case.cash - debit)
        if arm in ("adaptive", "one_proposal", "ranked") and low is None:
            continue
        after = low, proof.solve(proof.partial(name, True), case.cash - debit)
        score = quality(after, debit, world)
        if arm == "always" or score > value:
            selected, branches, fee, value = name, after, debit, score
    return {"query": selected, "certified": value[0] >= 0, "coverage": max(0, value[0]),
            "worst_world_fee": -value[1], "planning_runs": proof.searches, "rejected_by_scope": proof.rejected_by_scope,
            "query_fee": fee, "solved_outcomes": sum(plan is not None for plan in branches)}


def run():
    totals, strata, detail = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter)), {}
    for case in cases():
        variants = {arm: judge(case, arm) for arm in ARMS}
        arms = (variants["union"], variants["adaptive"])
        if arms[0]["certified"] and not arms[1]["certified"]:
            raise ValueError("The optimizing strategy lost a no-query guarantee")
        exact = variants["exhaustive"]
        if any(exact[field] != arms[1][field] for field in ("certified", "query", "coverage", "worst_world_fee")):
            raise ValueError("A proof precheck changed an optimal settlement decision")
        for arm, row in variants.items():
            metrics = {"cases": 1, **{key: count for key, count in row.items() if key != "query"}}
            metrics["purchased"] = row["query"] is not None
            totals[arm].update(metrics)
            strata[case.stratum][arm].update(metrics)
        detail[case.name] = variants
    return {"summary": totals, "catalogues": strata, "layouts": detail}


def fees():
    grouped, details = defaultdict(Counter), {}
    for case in cases():
        proof = Proofs(case)
        normal = judge(case, "union")
        free = judge(case, "free_query")
        paid = judge(case, "adaptive")
        compatible = [proof.solve((key,), case.cash) for key in case.contract.bridges]
        statistics = Counter(cases=1, distinct_promises=len(set(case.contract.masks.values())) > 1,
                             without_query=normal["certified"], free_query=free["query"] is not None,
                             free_unlocks=free["certified"] and not normal["certified"],
                             perfect_information_unlocks=all(p is not None for p in compatible) and not normal["certified"],
                             paid_query=paid["query"] is not None)
        grouped[case.stratum].update(statistics)
        details[case.name] = statistics
    return {"summary": grouped, "layouts": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--fee-ablation", action="store_true")
    args = parser.parse_args()
    outcome = fees() if args.fee_ablation else run()
    save_or_check(FEES if args.fee_ablation else OUT, outcome, args.record)
    print(json.dumps(outcome["summary"]))
