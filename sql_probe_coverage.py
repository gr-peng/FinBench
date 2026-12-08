"""Measure discovery cost for the native SQL failure under alternative replay access."""

import itertools
import json
import math

from scope_bench import OUT
from sql_experiment import cases, evaluate, without_direct_row


def observed_no_success(total, failures, draws):
    """Chance that uniformly sampling raw fixtures finds no relevant failure."""
    return math.comb(total - failures, draws) / math.comb(total, draws)


def run():
    chosen = json.loads((OUT / "sql_execution_checked_v2.json").read_text())["selected"]
    reference = chosen["evidence"]["sql"]
    dev = [c for c in cases() if c["split"] == "development"]
    failure_rows = [
        c for c in dev if not c["direct_at_cutoff"] and not evaluate(reference, c)["ok"]
    ]
    maskable = [
        c
        for c in dev
        if c["direct_at_cutoff"] and c["identity_agrees"] and evaluate(reference, c)["ok"]
    ]
    masked_failures = [c for c in maskable if not evaluate(reference, without_direct_row(c))["ok"]]
    counts = {
        "development": len(dev),
        "real_missing_path_errors": len(failure_rows),
        "valid_counterfactual_candidates": len(maskable),
        "masked_path_errors": len(masked_failures),
    }
    results = []
    for budget in (1, 2, 4, 8, 16):
        # A probe here counts an executed query. Existing reconciliations license the
        # direct-row ablation; no extra verification request is charged to either policy.
        results.append(
            {
                "query_budget": budget,
                "uniform_natural_failure_probability": 1
                - observed_no_success(len(dev), len(failure_rows), budget),
                "counterfactual_failure_probability": 1
                - observed_no_success(len(maskable), len(masked_failures), budget),
                "indexed_natural_failure_probability": 1.0 if failure_rows else 0.0,
            }
        )
    n = len(dev)
    exact_two = sum(
        not a["direct_at_cutoff"] or not b["direct_at_cutoff"]
        for a, b in itertools.combinations(dev, 2)
    ) / math.comb(n, 2)
    report = {
        "counts": counts,
        "curves": results,
        "uniform_two_draws_including_any_naturally_missing_row": exact_two,
        "indexed_natural_access_condition": "The target missing-row index is given. The tally excludes the cost of building the index.",
        "counterfactual_access_condition": "Source rows can be removed and previously validated identities provide a reference.",
    }
    (OUT / "sql_probe_coverage.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
