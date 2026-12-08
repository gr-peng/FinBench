"""Score one semantic-query nomination under the same exact admission budget."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_market import Product
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_schema_migration_native import offer, snapshot
from financial_choice_semantic_wallet_transfer import Contract, MarketCase, Proofs, judge, project_old_world, propose
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_semantic_wallet_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
ARMS = "flash", "flash_scope"


def panel():
    for regime in ("partition", "cheap-decoy", "direct", "unfunded"):
        for seed in range(4):
            rng = Random(f"paid-semantic-nomination-v1:{regime}:{seed}")
            name = f"{regime}-{seed}"
            fields = tuple(rng.sample([f"role-{i}" for i in range(4)], 4))
            first, second = fields[:2], fields[2:]
            labels = tuple(rng.sample([f"schema-{i}" for i in range(4)], 4))
            old = offer(f"{name}-archived", ("x", "y", "z", "w"), ("x", "y", "z", "w"), "archived-v1")
            new = offer(f"{name}-current", fields, fields, "current-v2")
            source = snapshot(old, (), 0, {})
            current = snapshot(new, (), 5, {})
            history = {"cap": 0, "prefix": ["x"], "policies": [{"fixed": []}]}
            archived = counterfactual_worlds(source, history)
            worlds = Worlds(current)
            fixed = {name: ((role, True),) for name, role in zip(old.required, fields, strict=True)}
            bridges = {label: {**fixed, "x": ((role, True),)} for label, role in zip(labels, fields, strict=True)}
            masks = {label: sum(1 << i for i, world in enumerate(worlds.worlds)
                                if project_old_world(world, source, current, bridge) in archived)
                     for label, bridge in bridges.items()}
            tariff = 2 + (seed % 2)
            correct_fee = 2 if regime == "cheap-decoy" else 1
            cash = (tariff + correct_fee) if regime != "unfunded" else tariff
            base = [(first, tariff), (second, tariff)]
            if regime == "direct":
                base.append((fields, cash))
            base += [((role,), tariff) for role in rng.sample(list(fields), 2)]
            rng.shuffle(base)
            market = tuple(Product(f"document-{i}", "aggregate", roles, price) for i, (roles, price) in enumerate(base))
            splits = [({0, 1}, correct_fee), ({0, 2}, 1), ({0, 3}, 1)]
            rng.shuffle(splits)
            probes = {f"review-{i}": {"fee": fee, "answers": {label: n in positive for n, label in enumerate(labels)}}
                      for i, (positive, fee) in enumerate(splits)}
            contract = Contract(source, current, history, bridges, worlds, masks)
            yield regime, MarketCase(contract, name, market, probes, cash, regime)


def scope_check(case, proof, name):
    probe = case.probes[name]
    cap = case.cash - probe["fee"]
    visible = frozenset(role for line in case.market if line.fee <= cap for role in line.roles)
    possible = case.contract.worlds.support(visible)
    return cap >= 0 and all(not (proof.mask(proof.partial(name, bit)) & ~possible) for bit in (False, True))


def fixed_proposal(case, proof):
    table = case.contract.worlds
    scores = []
    for name, probe in case.probes.items():
        cap = case.cash - probe["fee"]
        purchasable = [p for p in case.market if p.fee <= cap]
        plans = [(frozenset(), 0), *((frozenset(p.roles), p.fee) for p in purchasable)]
        plans.extend((frozenset(a.roles).union(b.roles), a.fee + b.fee) for a, b in combinations(purchasable, 2)
                     if a.fee + b.fee <= cap)
        targets = (proof.mask(proof.partial(name, bit)) for bit in (False, True))
        upper = []
        for mask in targets:
            options = [table.support(scope).bit_count() for scope, _ in plans if not mask & ~table.support(scope)]
            if options:
                upper.append(max(options))
        if len(upper) == 2:
            scores.append((-min(upper), probe["fee"], name))
    return min(scores)[-1] if scores else None


def prompts():
    output = {}
    for _, case in panel():
        data = {"old_quote": case.contract.source.quote.body, "current_quote": case.contract.current.quote.body,
                "historical_policy": case.contract.catalogue_history,
                "authorized_bridges": case.contract.bridges, "current_packages": [p.body for p in case.market],
                "semantic_probes": case.probes, "shared_cash": case.cash, "order_limit": 2}
        first = (
            "Nominate at most one semantic probe for an exact planner, or choose union. Output only "
            '{"nomination":"union"} or {"nomination":"review-0"}. Historical observations and the old '
            "policy define the worlds that could settle under each bridge. With unresolved semantics, protect "
            "the union of those worlds. A semantic probe partitions the authorized bridges, but its fee uses "
            "the SAME wallet as evidence. Every possible response must leave an affordable route covering the "
            "union of remaining historical promises. Up to two packages may be acquired and the second may "
            "depend on one paid field. No actual bridge or current truth is available to you. An exact verifier "
            "will compare your prefix against union, first maximizing worst-response coverage, then minimizing "
            "the worst-response evidence cost including the probe. If no probe improves that objective choose union. "
            "Treat all Boolean fields as independent. The tier qualifies only if the weighted floor and mandatory "
            "fields hold. A nonqualifying bid costs skip plus the fee. Safely settle only if some action is cheapest "
            "in every compatible world. Details:\n"
        ) + json.dumps(data, separators=(",", ":"))
        output[f"{case.name}--flash"] = first
        proof = Proofs(case)
        hints = {name: scope_check(case, proof, name) for name in case.probes}
        output[f"{case.name}--flash_scope"] = first + (
            "\nNecessary scope checks (true is not sufficient): " + json.dumps(hints)
        )
    return output


def nomination(text, permitted):
    try:
        predicted = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(predicted, dict) or type(predicted.get("nomination")) is not str:
        return None
    return predicted["nomination"] if predicted["nomination"] in permitted else None


def score(paid):
    if paid and billing.load(INPUT) != prompts():
        raise ValueError("Frozen semantic-query prompts changed")
    totals, rows, spend = defaultdict(Counter), {}, 0.0
    for regime, case in panel():
        proof = Proofs(case)
        proposals = {"scope": propose(case, proof), "fixed": fixed_proposal(case, proof)}
        if paid:
            for arm in ARMS:
                event = billing.load(REPLIES / f"{case.name}--{arm}.json")
                token = event["usage"]
                spend += cost(token["prompt_tokens"], token["completion_tokens"], FLASH)
                proposals[arm] = nomination(event["text"], case.probes)
        exact = judge(case, "adaptive")
        results = {"exhaustive": exact, "union": judge(case, "union")}
        results.update({name: judge(case, "ranked", pick) for name, pick in proposals.items()})
        for name, result in results.items():
            totals[name].update(cases=1, certified=result["certified"], planning_runs=result["planning_runs"],
                                purchased=result["query"] is not None, coverage=result["coverage"],
                                oracle_match=(result["coverage"], result["worst_world_fee"]) == (
                                    exact["coverage"], exact["worst_world_fee"]
                                ))
        rows[case.name] = {"regime": regime, "nominations": proposals, "results": results}
    return {"summary": totals, "layouts": rows, "estimated_rmb": spend}


def live():
    REPLIES.mkdir(exist_ok=True)
    client = None
    for key, prompt in billing.load(INPUT).items():
        path = REPLIES / f"{key}.json"
        if path.exists():
            continue
        if client is None:
            client = Campus(FLASH)
        billing.save(path, client.complete(prompt, f"paid-schema-query-{key}", limit=180))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--baseline", action="store_true")
    action.add_argument("--live", action="store_true")
    action.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        live()
    else:
        result = score(not args.baseline)
        if not args.baseline:
            save_or_check(OUT, result, args.record)
        print(json.dumps(result["summary"]))
