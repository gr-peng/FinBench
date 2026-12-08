"""Measure the smallest budget that can preserve both deployed success sets."""

import argparse
import json
from collections import Counter, defaultdict

from financial_choice_exact_policy import ExactReads
from financial_choice_menu_early_model import tasks
from financial_choice_menu_exact_native import OUT as NATIVE
from financial_choice_menu_exact_native import TRACES
from financial_choice_retry import RETRY_MENU_EARLY, RETRY_MENU_EXACT, RETRY_MENU_TAIL
from sqlite_financial_contract_transfer import billing

OUT = NATIVE.with_name("financial_choice_menu_retention_frontier.json")


def run(*, with_optimal=False):
    by_template = defaultdict(Counter)
    for row in billing.load(TRACES):
        base, arm = row["episode"].split("--")
        _, template, index = base.split("-")
        flag = 1 << int(index)
        for stage, outcome in row["modes"].items():
            if outcome["correct"]:
                by_template[int(template)][f"{arm}/{stage}"] |= flag
    evidence, summary = {}, Counter()
    for i, (name, (quote, menu, before, budget)) in enumerate(tasks()):
        supports = by_template[i]
        reference = supports[f"current/{RETRY_MENU_TAIL}"]
        delayed = supports[f"live/{RETRY_MENU_TAIL}"]
        early = supports[f"live/{RETRY_MENU_EARLY}"]
        exact = supports[f"live/{RETRY_MENU_EXACT}"]
        if reference & ~(delayed & early & exact):
            raise ValueError("An upgraded policy lost an incumbent settlement")
        oracle = ExactReads(quote, quote.actions, menu.live, before, tuple(sorted(menu.live)))
        best = oracle.best(budget, required=reference)
        if best[0].bit_count() != exact.bit_count():
            raise ValueError("The live exact policy did not attain reference-retaining optimal coverage")
        preserve_early = oracle.best(budget, required=early)
        union = early | delayed
        minimal = next(limit for limit in range(budget, max(budget, sum(menu.live.values())) + 1)
                       if oracle.best(limit, required=union) is not None)
        summary.update(templates=1, compatible_worlds=len(oracle.worlds), early_lost_under_optimal=(early & ~exact).bit_count(),
                       delayed_lost_under_optimal=(delayed & ~exact).bit_count(),
                       optimum_preserving_early=preserve_early[0].bit_count(), ideal_best=best[0].bit_count(),
                       union_worlds=union.bit_count(), union_exceeds_cap=minimal > budget,
                       extra_to_preserve_union=minimal - budget)
        evidence[name] = {"cap": budget, "cap_for_union": minimal, "reference": reference.bit_count(),
                          "union": union.bit_count(), "live_optimal": exact.bit_count(),
                          "optimal_with_early": preserve_early[0].bit_count(),
                          "early_lost_under_optimal": (early & ~exact).bit_count()}
        if with_optimal:
            combined = union | exact
            combined_cap = next(limit for limit in range(budget, max(budget, sum(menu.live.values())) + 1)
                                if oracle.best(limit, required=combined) is not None)
            evidence[name].update(all_versions_union=combined.bit_count(), cap_for_all_versions=combined_cap)
            summary.update(all_versions_union=combined.bit_count(), all_versions_incompatible=combined_cap > budget,
                           add_for_all_versions=combined_cap - budget)
    return json.loads(json.dumps({"summary": dict(summary), "episodes": evidence}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--with-optimal", action="store_true")
    args = parser.parse_args()
    result = run(with_optimal=args.with_optimal)
    output = OUT.with_name("financial_choice_menu_multi_version_frontier.json") if args.with_optimal else OUT
    if args.record:
        billing.save(output, result)
    elif result != billing.load(output):
        raise ValueError("The frozen policy retention frontier changed")
    print(json.dumps(result["summary"]))
