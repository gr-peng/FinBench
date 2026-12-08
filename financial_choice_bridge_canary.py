"""Measure when paid canaries suffice under an explicitly bounded schema language."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from random import Random

from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_bridge_model import fixtures, formulas

OUT = ROOT / "financial_choice_bridge_canary.json"
BUDGETS = (3, 6, 10, 16)
ARMS = ("cheapest", "hypothesis_split", "decision_split")
NO_BRIDGE = ()


@dataclass(frozen=True)
class Hypothesis:
    table: tuple
    deploy: tuple


def language(keys, worlds):
    conjunctions = tuple(formulas(keys))
    disjunctions = tuple(tuple(zip(pair, signs, strict=True)) for pair in combinations(keys, 2)
                         for signs in product((False, True), repeat=2))
    catalogue = {}
    for candidates, joint in ((conjunctions, True), (disjunctions, False)):
        for rule in candidates:
            resolve = all if joint else any
            table = tuple(resolve(world[keys.index(role)] == positive for role, positive in rule) for world in worlds)
            catalogue[table] = Hypothesis(table, rule if joint else NO_BRIDGE)
    return tuple(catalogue.values())


def disagreements(space, *, decision_only):
    count = len(space)
    if not decision_only:
        return count * (count - 1) // 2
    group_sizes = Counter(h.deploy for h in space)
    return (count * count - sum(n * n for n in group_sizes.values())) // 2


def halves(space, index):
    values = [], []
    for state in space:
        values[state.table[index]].append(state)
    return values


def buy_one(space, pending, costs, arm):
    prior = disagreements(space, decision_only=arm == "decision_split")
    eligible = []
    for i in pending:
        left, right = halves(space, i)
        if not left or not right:
            continue
        residual = max(disagreements(g, decision_only=arm == "decision_split") for g in (left, right))
        eligible.append((i, left, right, (prior - residual) / costs[i]))
    if not eligible:
        return None
    if arm == "cheapest":
        return min(eligible, key=lambda record: (costs[record[0]], record[0]))
    return min(eligible, key=lambda record: (-record[3], costs[record[0]], record[0]))


def calibrate(space, observed, costs, truth, budget, arm):
    candidates = tuple(h for h in space if all(h.table[i] == truth[i] for i in observed))
    pending = set(range(len(truth))) - observed
    trace = []
    remaining = budget
    while len({h.deploy for h in candidates}) > 1:
        available = {i for i in pending if costs[i] <= remaining}
        choice = buy_one(candidates, available, costs, arm)
        if choice is None:
            break
        i, low, high, _ = choice
        candidates = high if truth[i] else low
        pending.remove(i)
        remaining -= costs[i]
        trace.append((i, costs[i], truth[i]))
    options = {h.deploy for h in candidates}
    if len(options) == 1:
        proposal, = options
        state = "certified" if proposal else "unsupported"
    else:
        proposal, state = None, "ambiguous" if options else "outside_language"
    return state, proposal, trace


def run():
    totals = defaultdict(lambda: defaultdict(Counter))
    rows = {}
    for label, keys, worlds, values, initial, _ in fixtures():
        hypotheses = language(keys, worlds)
        actual = next(h for h in hypotheses if h.table == values)
        observed = {worlds.index(w) for w in initial}
        random = Random(f"semantic-canary-cost-v1:{label}")
        costs = tuple(random.randint(1, 4) for _ in worlds)
        variants = {"in_language": values}
        if actual.deploy:
            index = random.choice(sorted(set(range(len(worlds))) - observed))
            changed = tuple(not answer if i == index else answer for i, answer in enumerate(values))
            if all(h.table != changed for h in hypotheses):
                variants["one_hidden_exception"] = changed
        for design, values in variants.items():
            key = f"{design}-{label}"
            rows[key] = {}
            for budget in BUDGETS:
                bucket = f"{design}-{budget}"
                scores = {}
                for arm in ARMS:
                    state, proposal, trace = calibrate(hypotheses, observed, costs, values, budget, arm)
                    certified = next((h for h in hypotheses if h.deploy == proposal), None) if state == "certified" else None
                    false = certified is not None and certified.table != values
                    if design == "in_language" and false:
                        raise ValueError("A trusted finite schema class accepted the wrong translation")
                    spent = sum(fee for _, fee, _ in trace)
                    counts = totals[bucket][arm]
                    counts.update(cases=1, observed=len(trace), fee=spent, false_certified=false)
                    counts[state] += 1
                    scores[arm] = {"status": state, "query_log": trace, "wrong": false}
                rows[key][str(budget)] = scores
    return {"summary": totals, "layouts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = run()
    save_or_check(OUT, data, args.record)
    print(json.dumps(data["summary"]))
