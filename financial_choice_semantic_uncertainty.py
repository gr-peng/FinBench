"""Measure robust procurement over a declared finite set of old field meanings."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from random import Random

from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_market import Product
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_schema_migration_native import scenarios, snapshot, true_target
from financial_choice_wide_catalogue import exhaustive_worlds, unobserved

OUT = ROOT / "financial_choice_semantic_uncertainty.json"
TRIALS = 24
QUERY_PRICE = 1


def menus(case):
    rng = Random(f"uncertain-bridge-procurement-v1:{case.name}")
    fields = tuple(role for role in case.new.required if role != "anchor")
    scopes = tuple(group for size in range(1, len(fields) + 1) for group in combinations(fields, size))
    alternatives = tuple(tuple((role, True) for role in scope) for scope in scopes)
    alternatives += tuple(((role, False),) for role in fields)
    alternatives = tuple(rule for rule in alternatives if rule != case.translation["x"])
    for trial in range(TRIALS):
        active = rng.sample(scopes, rng.randrange(1, min(len(scopes), 5) + 1))
        offers = tuple(Product(f"offer-{i}", "aggregate", scope, rng.randrange(1, 4)) for i, scope in enumerate(active))
        alternative = replace(case, translation={**case.translation, "x": rng.choice(alternatives)})
        yield trial, offers, rng.randrange(2, 6), alternative


def evaluate(case, contexts, scenarios_after):
    table, paid_unknown, archived = contexts
    offers, total, other = scenarios_after
    first = true_target(case, table, archived)
    second = true_target(other, table, archived)
    union = first | second

    def exact(target, cap):
        return exhaustive_worlds(table, offers, cap, target, paid_unknown)

    universal = exact(table.all, total)
    safe_unresolved = exact(union, total)
    oracle = [exact(target, total) for target in (first, second)]
    after_query = [exact(target, total - QUERY_PRICE) for target in (first, second)]
    if (universal is not None and safe_unresolved is None
            or safe_unresolved is not None and any(plan is None for plan in oracle)):
        raise ValueError("A stricter protection predicate succeeded where a weaker one did not")
    counts = Counter(cases=1, meaning_changes_promise=first != second,
                     universal=universal is not None, robust=safe_unresolved is not None,
                     oracle_both=all(plan is not None for plan in oracle),
                     query_both=all(plan is not None for plan in after_query),
                     query_enables=first != second and safe_unresolved is None
                     and all(plan is not None for plan in after_query),
                     query_undoes=first != second and safe_unresolved is not None
                     and any(plan is None for plan in after_query))
    return dict(counts), {"funding": total, "protected_counts": [first.bit_count(), second.bit_count(), union.bit_count()],
                          "universal": universal, "robust": safe_unresolved,
                          "fully_known": oracle, "separated": after_query}


def run():
    report, groups = {}, defaultdict(Counter)
    for case in scenarios():
        if case.name == "stable":
            continue
        source = snapshot(case.old, case.source, case.old_history["cap"], {})
        archived = counterfactual_worlds(source, case.old_history)
        current = snapshot(case.new, (), case.cap, {})
        value = Worlds(current), unobserved(current), archived
        for label, offers, caps, second in menus(case):
            sums, details = evaluate(case, value, (offers, caps, second))
            groups[case.name].update(sums)
            report[f"{case.name}-{label}"] = details
    totals = sum((count for count in groups.values()), Counter())
    return {"summary": totals, "by_case": groups, "layouts": report, "mechanistic": witnesses()}


def witnesses():
    indexed = {case.name: case for case in scenarios()}
    unit = Product("b-and-c", "aggregate", ("b", "c"), 2)
    split = (Product("b", "aggregate", ("b",), 2), Product("c", "aggregate", ("c",), 2))
    configured = {"union_beats_universal": (indexed["split"], (unit,), 2, "b"),
                  "paying_for_semantics_unlocks_procurement": (indexed["alias"], split, 3, "c")}
    report = {}
    for label, (case, offers, budget, alternative) in configured.items():
        source = snapshot(case.old, case.source, case.old_history["cap"], {})
        archived = counterfactual_worlds(source, case.old_history)
        current = snapshot(case.new, (), case.cap, {})
        signed_choice = replace(case, translation={**case.translation, "x": ((alternative, True),)})
        pairs, outcomes = evaluate(case, (Worlds(current), unobserved(current), archived),
                                   (offers, budget, signed_choice))
        report[label] = {"counts": pairs, "outcomes": outcomes}
    direct = report["union_beats_universal"]["counts"]
    query = report["paying_for_semantics_unlocks_procurement"]["counts"]
    if not direct["robust"] or direct["universal"] or not query["query_enables"]:
        raise ValueError("A constructed semantic procurement witness failed its defining contrast")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
