"""Check when a portable route certifies the full procurement objective."""

import argparse
import json
from collections import Counter
from statistics import median
from time import process_time_ns

from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_catalog_migration import certify_proposal, historical_support, migrate
from financial_choice_certificate_core_native import requests
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT

OUT = ROOT / "financial_choice_certificate_bound.json"


def price_bounds(planner, products, cap, plan, *, use_relaxation=True):
    """Allow an oracle to see the world before choosing an affordable second order."""
    diagram = planner.diagram
    affordable = sorted((p for p in products if p.fee <= cap), key=lambda p: p.fee)

    def support(orders):
        return planner.support(frozenset(role for order in orders for role in order.roles))

    upper = support(affordable)
    maximum = planner.count(upper)
    if plan.coverage != maximum:
        return maximum, None, None
    baseline = support(())
    if upper == baseline:
        return maximum, 0, 0

    undecided = planner.worlds - planner.count(baseline)
    cheapest = affordable[0].fee * undecided
    if plan.cost == cheapest:
        return maximum, cheapest, cheapest
    if not use_relaxation:
        return maximum, cheapest, None
    candidates = []
    for first in affordable:
        missing = diagram.intersect(upper, diagram.negate(support((first,))))
        cost = undecided * first.fee
        for second in affordable:
            if not missing or first.fee + second.fee > cap:
                break
            if second == first:
                continue
            resolved = support((first, second))
            cost += planner.count(diagram.intersect(missing, resolved)) * second.fee
            missing = diagram.intersect(missing, diagram.negate(resolved))
        if not missing:
            candidates.append(cost)
    if not candidates or min(candidates) > plan.cost:
        raise ValueError("An optimistic bound rejected a route that attains the visible ceiling")
    return maximum, cheapest, min(candidates)


def setup(episode):
    phase, history = episode.phases[0], episode.catalogue_history
    quote = episode.bundle.quote
    observed = tuple(bit if role in history["prefix"] else UNKNOWN
                     for role, bit in zip(quote.required, phase.after, strict=True))
    planner = SymbolicBundles(quote, episode.choices, observed, minimum=True)
    products = tuple(Product(*fields) for fields in phase.catalog)
    protected = historical_support(planner, tuple(Product(*p) for p in episode.initial_catalogue),
                                   history["policies"], history["cap"], history["prefix"])
    caps = (episode.premium,) * 3
    return planner, products, caps, phase.coverage, protected, history["proposal"]


def evaluate(episode):
    planner, products, caps, rates, protected, description = setup(episode)
    proposal = certify_proposal(planner, products, caps, protected, description)
    if proposal is None:
        raise ValueError("A signed diagnostic portable route lost its feasible proof")
    upper, cheapest, relaxed = price_bounds(planner, products, min(caps), proposal)
    _, exact, checked = migrate(planner, products, caps, rates, protected)
    if exact is None:
        raise ValueError("The exact solver missed a certified route")
    same = (proposal.coverage, proposal.cost) == (exact.coverage, exact.cost)
    proved = relaxed is not None and proposal.cost == relaxed
    if proved and not same:
        raise ValueError("A certified objective disagreed with unrestricted enumeration")
    return {"coverage_ceiling": upper, "cheap_bound": cheapest, "relaxed_bound": relaxed,
            "proposal": [proposal.coverage, proposal.cost], "exact": [exact.coverage, exact.cost],
            "same_objective": same, "cheap_proof": cheapest is not None and proposal.cost == cheapest,
            "relaxed_proof": proved, "exact_contingent_candidates": checked}


def run():
    totals, layouts = Counter(), {}
    for episode, arm, _ in requests():
        if arm != "portable" or episode.bundle.dialect != "invoice":
            continue
        row = evaluate(episode)
        layouts[episode.name] = row
        totals.update(cases=1, reaches_coverage_bound=row["proposal"][0] == row["coverage_ceiling"],
                      same_objective=row["same_objective"], cheap_proof=row["cheap_proof"],
                      relaxed_proof=row["relaxed_proof"],
                      skipped_contingent_candidates=row["exact_contingent_candidates"] if row["relaxed_proof"] else 0)
    return {"summary": totals, "layouts": layouts}


def timing(repeats):
    episodes = [case for case, arm, _ in requests() if arm == "portable" and case.bundle.dialect == "invoice"]
    arms = "exact", "cheap_then_exact", "relaxed_then_exact"
    observations = {arm: [] for arm in arms}
    for _ in range(repeats):
        totals = Counter()
        for episode in episodes:
            reference = None
            for arm in arms:
                planner, products, caps, rates, protected, description = setup(episode)
                start = process_time_ns()
                result = None
                if arm != "exact":
                    candidate = certify_proposal(planner, products, caps, protected, description)
                    if candidate is not None:
                        _, _, floor = price_bounds(planner, products, min(caps), candidate,
                                                   use_relaxation=arm == "relaxed_then_exact")
                        if floor == candidate.cost:
                            result = candidate
                if result is None:
                    _, result, _ = migrate(planner, products, caps, rates, protected)
                totals[arm] += process_time_ns() - start
                objective = result.coverage, result.cost
                if arm == "exact":
                    reference = objective
                elif objective != reference:
                    raise ValueError("The timing replay changed the selected objective value")
        for arm in arms:
            observations[arm].append(totals[arm] / 1_000_000)
    return {arm: round(median(samples), 2) for arm, samples in observations.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--timing", type=int, default=0, metavar="REPEATS")
    args = parser.parse_args()
    if args.timing > 0:
        print(json.dumps({"cpu_ms_median": timing(args.timing)}))
    else:
        report = run()
        save_or_check(OUT, report, args.record)
        print(json.dumps(report["summary"]))
