"""Verify a proposed query tree without letting the proposer authorize spending."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, product
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_tree_native import ep, fixture, oracle, pareto, trials
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_semantic_tree_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = OUT.with_name(f"{OUT.stem}_replies")
ARMS = "flash", "flash_scope"


def presented(trial, rendering):
    rng = Random(f"semantic-tree-presentation-v1:{trial.name}:{rendering}")
    fields = dict(zip(trial.fields, rng.sample([f"field-{i}" for i in range(len(trial.fields))], len(trial.fields)),
                      strict=True))
    labels = dict(zip(trial.probes, rng.sample([f"review-{i}" for i in range(len(trial.probes))], len(trial.probes)),
                      strict=True))
    probes = {labels[name]: {"fee": probe["fee"], "answers": {
        fields[role]: possible for role, possible in probe["answers"].items()
    }} for name, probe in trial.probes.items()}
    historical = None if trial.historical_x is None else {fields[key]: tuple((fields[r], sign) for r, sign in meaning)
                                                          for key, meaning in trial.historical_x.items()}
    offers = tuple((name, kind, tuple(fields[role] for role in scope), fee)
                   for name, kind, scope, fee in trial.offers)
    return replace(trial, name=f"{trial.name}-{rendering}", fields=tuple(fields.values()),
                   hypothesis=tuple(fields[r] for r in trial.hypothesis), offers=offers,
                   probes=probes, historical_x=historical)


def cases():
    diagnostics = (
        fixture("similar-group-size", (("ab", 2), ("cd", 2)),
                (("group", 1, ("0", "0", "1", "1")), ("cross", 1, ("0", "1", "0", "1"))), 3),
        fixture("cheaper-but-wrong-group", (("ab", 2), ("cd", 2)),
                (("group", 2, ("0", "0", "1", "1")), ("cross", 1, ("0", "1", "0", "1"))), 4),
    )
    for original, rendering in product((*trials(), *diagnostics), range(2)):
        trial = presented(original, rendering)
        actual = trial.hypothesis[0]
        illustrative = {name: probe["answers"][actual][0] for name, probe in trial.probes.items()}
        row, old, bridges = ep(trial, actual, illustrative, "invoice", "tree")
        yield original.name, trial, row, old, bridges, oracle(trial, row, old, bridges)


def outcomes(trial, group, probe):
    return {str(bit).lower(): tuple(key for key in group if bit in trial.probes[probe]["answers"][key])
            for bit in (False, True)}


def hints_for(trial, row, retained, worlds, offers):
    horizon = row.catalogue_history["semantic_uncertainty"]["max_queries"]
    output = {}

    def hint(group, cash):
        observable = frozenset(role for offer in offers if offer.fee <= cash for role in offer.roles)
        return not (retained(group) & ~worlds.support(observable))

    output["stop"] = hint(trial.hypothesis, trial.cash)
    if horizon:
        for name, probe in trial.probes.items():
            cash = trial.cash - probe["fee"]
            if cash >= 0:
                output[name] = {answer: hint(group, cash) for answer, group in outcomes(trial, trial.hypothesis, name).items()
                                if group}
    return output


def prompts():
    data = {}
    for _, trial, row, old, bridges, (_, retained, worlds, offers, _) in cases():
        current = {
            "current_quote": row.bundle.quote.body, "historical_quote": old.body,
            "historical_prefix": ["x"], "historical_orders": [],
            "evidence_catalogue": [{"name": p[0], "fields": p[2], "fee": p[3]} for p in trial.offers],
            "possible_old_meanings": bridges, "signed_probes": trial.probes,
            "cash": trial.cash, "max_queries": row.catalogue_history["semantic_uncertainty"]["max_queries"],
        }
        task = (
            "Propose one decision tree for paid semantic verification. Submit JSON only. A leaf is the string "
            '"stop". A query is {"probe":"review-0","false":"stop","true":"stop"}, with recursive '
            "branches for every possible answer. All current fields are independent Boolean values. The old "
            "commitment protects exactly worlds where knowing the old historical prefix x made the old quote "
            "settle with no orders. A bridge maps an old field to a conjunction of signed current literals. "
            "At an answer, keep every candidate whose possible answers contain it, including candidates "
            "consistent with both true and false. The probe costs cash before purchase. The terminal planner "
            "has at most two evidence orders (second can depend on a paid field) and must preserve the union "
            "of the remaining candidates' old guarantees. In every compatible world it needs a common cheapest "
            "quote action. Among feasible complete trees maximize the minimum coverage across answers, then "
            "minimize worst query plus world-summed evidence fees at that coverage. No manufactured third "
            "outcome or repeated probe. You do not know the actual bridge. Input:\n"
        )
        prompt = task + json.dumps(current, separators=(",", ":"))
        data[f"{trial.name}--flash"] = prompt
        scoped = hints_for(trial, row, retained, worlds, offers)
        data[f"{trial.name}--flash_scope"] = prompt + "\nNecessary but insufficient scope checks: " + json.dumps(scoped)
    return data


def split_only(trial, horizon):
    def choose(group, names, cash, depth):
        if not depth or len(group) == 1:
            return "stop"
        choices = []
        for name in names:
            probe = trial.probes[name]
            children = outcomes(trial, group, name)
            worst = max(map(len, children.values()))
            if probe["fee"] <= cash and worst < len(group):
                choices.append((worst, probe["fee"], name, children))
        if not choices:
            return "stop"
        _, fee, name, children = min(choices)
        future = tuple(n for n in names if n != name)
        return {"probe": name, **{key: choose(child, future, cash - fee, depth - 1)
                                 for key, child in children.items() if child}}

    return choose(trial.hypothesis, tuple(trial.probes), trial.cash, horizon)


def fixed_tree(trial, horizon, retained, worlds, offers):
    def can_settle(group, cash):
        target = retained(group)
        available = tuple(offer for offer in offers if offer.fee <= cash)
        fixed = [frozenset(), *(frozenset(offer.roles) for offer in available)]
        fixed.extend(frozenset((*left.roles, *right.roles)) for left, right in combinations(available, 2)
                     if left.fee + right.fee <= cash)
        return any(not target & ~worlds.support(scope) for scope in fixed)

    def choose(group, names, cash, depth):
        if not depth or can_settle(group, cash):
            return "stop"
        choices = []
        for name in names:
            fee = trial.probes[name]["fee"]
            children = {answer: subset for answer, subset in outcomes(trial, group, name).items() if subset}
            worst = max(map(len, children.values()))
            if fee <= cash and worst < len(group):
                no_route = sum(not can_settle(subset, cash - fee) for subset in children.values())
                choices.append((no_route, worst, fee, name, children))
        if not choices:
            return "stop"
        _, _, fee, name, children = min(choices)
        future = tuple(item for item in names if item != name)
        return {"probe": name, **{answer: choose(subset, future, cash - fee, depth - 1)
                                 for answer, subset in children.items()}}

    return choose(trial.hypothesis, tuple(trial.probes), trial.cash, horizon)


def read_tree(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def feasible_tree(tree, trial, horizon, retained, world_count, terminal):
    proved = {}

    def leaf(group, cash):
        key = (retained(group), cash)
        if key not in proved:
            proved[key] = terminal(*key)
        return proved[key]

    def verify(node, group, untested, cash, depth):
        if node == "stop":
            return leaf(group, cash)
        if not isinstance(node, dict) or not depth or type(node.get("probe")) is not str or node["probe"] not in untested:
            return ()
        probe = node["probe"]
        fee = trial.probes[probe]["fee"]
        children = {key: subset for key, subset in outcomes(trial, group, probe).items() if subset}
        if fee > cash or not children.keys() <= node.keys() - {"probe"} <= {"false", "true"}:
            return ()
        options = [verify(node[answer], names, untested - {probe}, cash - fee, depth - 1)
                   for answer, names in children.items()]
        return pareto((min(value[0] for value in combination),
                       max(value[1] for value in combination) + world_count * fee)
                      for combination in product(*options))

    chosen = verify(tree, trial.hypothesis, frozenset(trial.probes), trial.cash, horizon)
    default = leaf(trial.hypothesis, trial.cash)
    value = pareto((*default, *chosen))
    return (value[0] if value else None), len(proved), bool(chosen)


def evaluate(with_replies):
    if with_replies and billing.load(INPUT) != prompts():
        raise ValueError("Frozen multistep prompts changed")
    totals, layouts, spend = defaultdict(Counter), {}, 0.0
    for mechanism, trial, row, _, _, (best, retained, table, offers, terminal) in cases():
        depth = row.catalogue_history["semantic_uncertainty"]["max_queries"]
        proposals = {"balanced": split_only(trial, depth), "union": "stop",
                     "fixed_scope": fixed_tree(trial, depth, retained, table, offers)}
        if with_replies:
            for label in ARMS:
                reply = billing.load(REPLIES / f"{trial.name}--{label}.json")
                usage = reply["usage"]
                spend += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
                proposals[label] = read_tree(reply["text"])
        target = best[0] if best else None
        cells = {}
        for arm, tree in proposals.items():
            result, checks, valid = feasible_tree(tree, trial, depth, retained, len(table.worlds), terminal)
            if result is not None and (target is None or (result[0], -result[1]) > (target[0], -target[1])):
                raise ValueError("A proposed tree exceeded the full-policy oracle")
            totals[arm].update(presentations=1, feasible=result is not None, exact=result == target,
                               verified_proposal=valid, portfolio_checks=checks)
            cells[arm] = {"tree": tree, "outcome": result, "valid": valid, "checks": checks}
        totals["oracle"].update(presentations=1, feasible=target is not None)
        layouts[trial.name] = {"mechanism": mechanism, "arms": cells, "oracle": target}
    return {"summary": totals, "layouts": layouts, "estimated_rmb": spend}


def live():
    REPLIES.mkdir(exist_ok=True)
    client = None
    for label, prompt in billing.load(INPUT).items():
        path = REPLIES / f"{label}.json"
        if not path.exists():
            client = client if client is not None else Campus(FLASH)
            billing.save(path, client.complete(prompt, f"schema-query-tree-{label}", limit=220))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        live()
    else:
        result = evaluate(not args.baseline)
        if not args.baseline:
            save_or_check(OUT, result, args.record)
        print(json.dumps(result["summary"]))
