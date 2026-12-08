"""Measure how many filing replays distinguish concrete candidate edits."""

import json
import math
from collections import Counter, defaultdict

from native_route_bench import OUT as RESULTS

ANCHORS = RESULTS / "edgartools_regression.json"
COVERAGE = RESULTS / "edgartools_coverage.json"
OUT = RESULTS / "edgartools_probes.json"
ORIGINAL = "upstream_before"
INCIDENT = "0000320193-26-000020"
CANDIDATES = ("drop_upgrade", "deduplicated_only", "quarterly_only", "filtered_window")


def index(rows, key_of):
    results = defaultdict(dict)
    oracle = {}
    for row in rows:
        key = key_of(row)
        results[key][row["variant"]] = row["observed"]
        if key in oracle and oracle[key] != row["expected"]:
            raise ValueError("Conflicting reference amounts for " + key)
        oracle[key] = row["expected"]
    return results, oracle


def rank(outputs, programs, original):
    parts = Counter(outputs[variant] for variant in programs)
    count = len(programs)
    entropy = -sum((n / count) * math.log2(n / count) for n in parts.values())
    # Among equally informative replays, prefer checking a value for which
    # preserving the deployed behavior would exclude the most candidates.
    old_branch = parts[outputs[original]]
    preserved_reduction = count - old_branch if old_branch else 0
    return entropy, preserved_reduction


def evaluate(basis, oracle, menu, test_rows, *, incident, proposed, original):
    candidates = [
        variant for variant in proposed if basis[incident][variant] == oracle[incident]
    ]

    def survivors(key):
        return [variant for variant in candidates if basis[key][variant] == oracle[key]]

    selected = max(menu, key=lambda key: rank(basis[key], candidates, original))
    remaining = survivors(selected)
    unique = sum(len(survivors(key)) == 1 for key in menu)
    final = remaining[0] if len(remaining) == 1 else None
    heldout = [row for row in test_rows if row["variant"] == final]
    return {
        "candidates_after_incident": candidates,
        "queries": len(menu),
        "random_single_replay_unique": unique,
        "distinct_responses_on_selected_query": len(
            {basis[selected][v] for v in candidates}
        ),
        "selected_query": selected,
        "prediction_used_for_selection": basis[selected],
        "receipt": oracle[selected],
        "remaining": remaining,
        "heldout_total": len(heldout),
        "heldout_passed": sum(row["ok"] for row in heldout),
    }


def cash_flow(rows):
    basis, oracle = index(rows, lambda row: f"{row['ticker']} {row['end']}")
    incident = "SIF 2025-09-30"
    return evaluate(
        basis,
        oracle,
        ("T 2025-06-30", "GE 2023-12-31"),
        [row for row in rows if row["end"] == "2026-06-30"],
        incident=incident,
        proposed=("always_abstain", "same_fiscal_label", "zero_counts", "after"),
        original="before",
    )


def run():
    groups = json.loads(COVERAGE.read_text())
    anchors = [
        row
        for row in json.loads(ANCHORS.read_text())
        if row["source"] == "SEC Companyfacts"
    ]
    annual = "0001099219-26-000013"
    quarterly = "0001099219-26-000062"
    primary = [row for row in groups["primary"]["rows"] if row["accession"] != INCIDENT]
    heldout = groups["insurance_holdout"]["rows"] + [
        row for row in anchors if row["accession"] == quarterly
    ]
    results, oracle = index(primary + anchors, lambda row: row["accession"])
    same_scope = sorted({row["accession"] for row in primary})
    options = {"incident": INCIDENT, "proposed": CANDIDATES, "original": ORIGINAL}
    report = {
        "incident_accession": INCIDENT,
        "quarterly_menu": evaluate(results, oracle, same_scope, heldout, **options),
        "include_annual": evaluate(
            results, oracle, [*same_scope, annual], heldout, **options
        ),
    }
    cash_path = RESULTS / "edgartools_cashflow.json"
    if cash_path.exists():
        report["cash_flow"] = cash_flow(json.loads(cash_path.read_text()))
    OUT.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(
        {
            mode: (
                value["queries"],
                value["random_single_replay_unique"],
                len(value["remaining"]),
            )
            for mode, value in report.items()
            if mode != "incident_accession"
        }
    )
    return report


if __name__ == "__main__":
    run()
