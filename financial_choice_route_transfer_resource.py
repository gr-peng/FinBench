"""Measure isolated compilation work and the cost of omitting the retention check."""

import argparse
import json
from collections import Counter, defaultdict

from financial_choice_route_rank import weight_vector
from financial_choice_route_transfer import OUT as FRONTIER
from financial_choice_route_transfer import RULES, compile_snapshot, ranker, save_or_check
from financial_choice_route_transfer_panel import holdout
from sqlite_financial_contract_transfer import billing

OUT = FRONTIER.with_name(f"{FRONTIER.stem}_resource.json")


def route_support(planner, order, scopes):
    return planner.support(frozenset().union(*(scopes[p.name] for p in order)))


def work(snapshot, rule, expected):
    planner = compile_snapshot(snapshot)
    start = len(planner.diagram.nodes) - 2
    anchor, plans, scopes = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
    shortlist = 2 if rule is not None else None
    use_ranker = ranker(snapshot, rule) if rule is not None else None
    _, best, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates, shortlist=shortlist, rank=use_ranker)
    protected = route_support(planner, anchor, scopes)
    value = planner.route_value(best, scopes, protected)
    if tuple(expected) != value[:2]:
        raise ValueError("Computing the same policy in isolation changed its result")
    completed = len(planner.diagram.nodes) - 2
    calls = planner.support.cache_info().misses
    if rule is not None:
        ranked = sorted((p for p in plans if p and p != anchor), key=use_ranker)[:shortlist]
        plans = list(dict.fromkeys(((), anchor, *ranked)))
    unguarded = min(plans, key=lambda p: planner.route_value(p, scopes, 0))
    absent = planner.diagram.intersect(protected, planner.diagram.negate(route_support(planner, unguarded, scopes)))
    return dict(construction_nodes=start, proof_nodes=completed - start, total_nodes=completed, distinct_scopes=calls,
                unguarded_lost=planner.count(absent), worlds=planner.worlds)


def run():
    policies = billing.load(RULES)
    frozen = billing.load(FRONTIER)["layout_results"]
    arms = {"all": None, **{f"{label}/2": weight_vector(policies[label]) for label in (
        "tier_structure", "fit_from_traces", "flash_prior", "flash_from_traces",
    )}}
    results, totals = {}, defaultdict(Counter)
    for snapshot in holdout():
        artifact = frozen[snapshot.name]["values"]
        results[snapshot.name] = rows = {}
        for arm, rule in arms.items():
            metrics = work(snapshot, rule, artifact[arm])
            rows[arm] = metrics
            totals[arm].update(layouts=1, **metrics)
            totals[arm]["loss_layouts"] += metrics["unguarded_lost"] > 0
    return {"totals": totals, "layouts": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["totals"]))
