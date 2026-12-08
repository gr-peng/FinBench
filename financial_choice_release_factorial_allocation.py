"""Audit evidence allocation against count-matched counterfactuals."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache

from financial_choice_release_factorial_bench import (
    LIMIT, TRANSFER, TRANSFER_CREDIT_PLANNING, TRANSFER_JOINT, hindsight, transfer_fixtures,
)
from financial_choice_release_frontier import encode
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT

REPORTS = {"transfer": TRANSFER, "credit": TRANSFER_CREDIT_PLANNING, "joint": TRANSFER_JOINT}
STRATUM = ("layout", "scope", "fee", "reuse", "entry_credit")


def matched_oracles(values, purchases):
    """Oracle payoffs for a fixed receipt-count composition."""
    counts = tuple(purchases.count(k) for k in range(LIMIT + 1))
    assigned = sum(table[k] for table, k in zip(values, purchases, strict=True))
    random_mean = sum((Fraction(n, len(values)) * sum(table[k] for table in values)
                       for k, n in enumerate(counts) if n), Fraction(0))

    @cache
    def upper(index, remaining):
        if index == len(values):
            return 0
        return max(values[index][k] + upper(index + 1, remaining[:k] + (n - 1,) + remaining[k + 1:])
                   for k, n in enumerate(remaining) if n)

    best = upper(0, counts)
    if not max(assigned, random_mean) <= best:
        raise ValueError("A receipt assignment exceeded the count-matched optimum")
    return assigned, random_mean, best


def assignment_distribution(values, purchases):
    """Count each distinguishable assignment of the same multiset once."""
    counts = tuple(purchases.count(k) for k in range(LIMIT + 1))

    @cache
    def recurse(index, remaining):
        if index == len(values):
            return Counter({0: 1})
        totals = Counter()
        for k, n in enumerate(remaining):
            if not n:
                continue
            unused = remaining[:k] + (n - 1,) + remaining[k + 1:]
            for score, ways in recurse(index + 1, unused).items():
                totals[values[index][k] + score] += ways
        return totals

    return recurse(0, counts)


def convolve(left, right):
    totals = Counter()
    for a, n in left.items():
        for b, m in right.items():
            totals[a + b] += n * m
    return totals


def audit(cases, source, *, randomization=False):
    groups = defaultdict(list)
    for row in source["rows"]:
        exact = hindsight(cases[row["layout"]], row, row["entry_credit"], ("shared",), frontier=True)
        values = exact["shared"]["net_by_purchases"]
        if values[0] != row["hindsight"]["no-audit"]["net"] or max(values.values()) != row["hindsight"]["shared"]["net"]:
            raise ValueError("The fixed-count frontier differs from the frozen hindsight bounds")
        # Feasible counts can vary under cash and coverage restrictions. Keep them identical under reallocation.
        key = tuple(row[k] for k in STRATUM) + (tuple(sorted(values)),)
        groups[key].append((row, values))
    totals, strata = defaultdict(Counter), []
    null = defaultdict(lambda: Counter({0: 1}))
    for key, group in sorted(groups.items()):
        rows, values = zip(*group, strict=True)
        independent = sum(max(table.values()) for table in values)
        results = {}
        for arm in rows[0]["summary"]:
            if arm == "no-audit" or arm.endswith("-passive"):
                continue
            purchases = tuple(row["summary"][arm]["audited"] for row in rows)
            realized = sum(row["summary"][arm]["net"] for row in rows)
            if any(row["summary"][arm]["net"] > table[k]
                   for row, table, k in zip(rows, values, purchases, strict=True)):
                raise ValueError("An online episode exceeded the oracle at its actual receipt count")
            assigned, random_mean, best = matched_oracles(values, purchases)
            results[arm] = {"scopes": len(rows), "paid": sum(purchases), "realized": realized,
                            "unconstrained": independent, "count_matched_optimum": best,
                            "assigned_oracle": assigned, "random_oracle": random_mean,
                            "allocation_lift": assigned - random_mean, "count_mix_regret": independent - best,
                            "assignment_regret": best - assigned, "within_scope_regret": assigned - realized}
            totals[arm].update(results[arm])
            if randomization:
                null[arm] = convolve(null[arm], assignment_distribution(values, purchases))
        strata.append(dict(zip((*STRATUM, "feasible_counts"), key, strict=True)) | {"arms": results})
    for arm, result in totals.items():
        terms = sum(result[key] for key in ("count_mix_regret", "assignment_regret", "within_scope_regret"))
        if terms != result["unconstrained"] - result["realized"]:
            raise ValueError("Receipt-allocation decomposition did not reconcile")
        if randomization:
            n = sum(null[arm].values())
            if Fraction(sum(score * count for score, count in null[arm].items()), n) != result["random_oracle"]:
                raise ValueError("The matched null differs from its algebraic mean")
            upper = sum(count for score, count in null[arm].items() if score >= result["assigned_oracle"])
            result["matched_null_upper_tail"] = [upper, n]
    # The calculation uses exact rational expectations; JSON reports round only at serialization.
    for group in [totals, *(row["arms"] for row in strata)]:
        for result in group.values():
            for key in ("random_oracle", "allocation_lift"):
                result[key] = round(float(result[key]), 9)
    return {"manifest": source["manifest"], "scopes": source["scopes"], "summary": totals, "strata": strata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=REPORTS, default="transfer")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--randomization-test", action="store_true")
    args = parser.parse_args()
    report = audit(transfer_fixtures(), billing.load(REPORTS[args.source]), randomization=args.randomization_test)
    suffix = "_allocation_tail.json" if args.randomization_test else "_allocation.json"
    output = REPORTS[args.source].with_name(REPORTS[args.source].stem + suffix)
    save_or_check(output, report, args.record)
    print(encode(report["summary"]))
