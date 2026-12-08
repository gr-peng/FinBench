"""Intervene on public supplier terms and measure historical settlement retention."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_migration import historical_support, least_extra_limit, migrate, policy_support
from financial_choice_proof import UNKNOWN
from financial_choice_route_rank import RouteFeatures
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_shocks.json"
SHOCKS = ("withdrawal", "surcharge", "scope_change")


def selected_offer(complete, catalogue):
    if "first" in complete:
        return complete["first"]
    if complete["fixed"]:
        return complete["fixed"][0]
    return catalogue[0].name


def change(snapshot, target, shape):
    original = next(p for p in snapshot.offers if p.name == target)
    if shape == "withdrawal":
        return tuple(p for p in snapshot.offers if p != original)
    if shape == "surcharge":
        return tuple(replace(p, fee=p.fee + 2) if p == original else p for p in snapshot.offers)
    if shape == "scope_change":
        features = RouteFeatures(snapshot.quote, snapshot.state, snapshot.rates, snapshot.caps)
        weight = features.weight
        removed = min(original.roles, key=lambda r: (-weight.get(r, 0), r))
        new = min(set(snapshot.quote.required) - set(original.roles), key=lambda r: (weight.get(r, 0), r))
        return tuple(replace(p, roles=tuple(new if r == removed else r for r in p.roles)) if p == original else p
                     for p in snapshot.offers)
    raise ValueError("Unknown supplier intervention")


def republish(original, changed):
    """The supplier explicitly offers old terms under fresh product identifiers."""
    new = {offer.name: offer for offer in changed}
    return (*changed, *(replace(p, name=f"renewed-{p.name}") for p in original if new.get(p.name) != p))


def minimum_top_up(planner, snapshot, offers, required):
    return least_extra_limit(planner, offers, snapshot.caps, snapshot.rates, required)


def describe(plan):
    return None if plan is None else {"coverage": plan.coverage, "fee": plan.cost, "policy": plan.description}


def examine(snapshot, versions):
    rows = {}
    prefix = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
    policies = [versions[arm]["plan"] for arm in ("fixed", *VERSIONS)]
    source = selected_offer(versions["complete"]["plan"], snapshot.offers)
    for shape in SHOCKS:
        planner = compile_snapshot(snapshot)
        cat = change(snapshot, source, shape)
        protected = historical_support(planner, snapshot.offers, policies, min(snapshot.caps), prefix)
        _, guarded, _ = migrate(planner, cat, snapshot.caps, snapshot.rates, protected)
        _, permissive, _ = migrate(planner, cat, snapshot.caps, snapshot.rates, 0)
        available = {p.name: p for p in cat}
        blind = policy_support(planner, permissive.description, available, min(snapshot.caps))
        loss = planner.count(planner.diagram.intersect(protected, planner.diagram.negate(blind)))
        # This is an information bound over the live aggregate catalogue, independent of fees and number of orders.
        max_support = planner.support(frozenset(r for p in cat for r in p.roles))
        absent = planner.count(planner.diagram.intersect(protected, planner.diagram.negate(max_support)))
        added_fee, top_up = (None, None) if (guarded is not None or absent) else minimum_top_up(planner, snapshot, cat, protected)
        repair_terms = republish(snapshot.offers, cat)
        _, repaired, _ = migrate(planner, repair_terms, snapshot.caps, snapshot.rates, protected)
        if repaired is None:
            raise ValueError("Republishing all historical scopes and fees failed to restore the known policy class")
        barrier = ("none" if guarded is not None else "evidence" if absent else
                   "budget" if added_fee is not None else "policy_class")
        rows[shape] = {"worlds": planner.worlds, "target": source, "protected": planner.count(protected),
                       "unguarded_lost": loss, "information_loss": absent, "barrier": barrier,
                       "guarded": describe(guarded), "unguarded": describe(permissive),
                       "additional_limit": added_fee, "top_up": describe(top_up), "republished": describe(repaired)}
    return rows


def run():
    prior = billing.load(PRIOR)["layout_results"]
    totals, rows = defaultdict(Counter), {}
    for snapshot in holdout():
        cases = examine(snapshot, prior[snapshot.name]["arms"])
        rows[snapshot.name] = cases
        for shape, case in cases.items():
            stats = totals[shape]
            stats[case["barrier"]] += 1
            stats.update(layouts=1, protected=case["protected"], lost=case["unguarded_lost"],
                         unguarded_regressions=bool(case["unguarded_lost"]), information_loss=case["information_loss"],
                         additional_limit=case["additional_limit"] or 0)
    return {"summary": totals, "layouts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["summary"]))
