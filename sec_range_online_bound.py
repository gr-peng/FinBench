"""Measure the value of seeing request scopes before committing proof reads."""

import json
from collections import Counter

import edgartools_release_panel as panel
import filing_basis_tape as basis
from native_route_bench import OUT as RESULTS
from scope_range_receipts import wire
from sec_range_evidence import authority, plan_sources, rounds

OUT = RESULTS / "sec_range_online_bound.json"
BUDGET = 2


def by_filing(sequence):
    periods = {}
    for scope, _, _ in sequence:
        periods.setdefault((scope.issuer, scope.accession), set()).add(scope.end)
    return periods


def payload(schedule):
    return sum(len(wire(packet)) for legs in schedule.values() for _, packet in legs)


def compare(pair):
    overlap = rounds(pair, "overlap")
    dispersed = rounds(pair, "multi_period")
    first_change = next(
        position
        for position, (initial, alternative) in enumerate(zip(overlap, dispersed))
        if initial != alternative
    )
    observed = by_filing(overlap[:first_change])
    later = by_filing(dispersed)
    if (
        len(observed) != BUDGET
        or set(observed) != set(later)
        or any(len(ends) < 2 for ends in later.values())
    ):
        return None

    # Both accessions have already received work when the first differing
    # request arrives. With two calls there can only be one call per accession.
    # One dated proof cannot cover the two distinct reporting dates that the
    # dispersed continuation requests, so both initial calls must be full.
    full = sum(len(wire(authority(*key).full())) for key in observed)
    dispersed_plan = plan_sources(dispersed, BUDGET, full_allowed=True)
    if payload(dispersed_plan) != full:
        raise RuntimeError("Multi-period continuation should require both snapshots")
    overlap_plan = plan_sources(overlap, BUDGET, full_allowed=True)
    scoped = payload(overlap_plan)
    return {
        "issuer": pair["issuer"],
        "common_prefix": first_change,
        "online_worst_case_bytes": full,
        "known_overlap_bytes": scoped,
        "overlap_avoidable_bytes": full - scoped,
        "overlap_queries": len(overlap),
        "dispersed_queries": len(dispersed),
    }


def run():
    panel.verify_inputs()
    pairs = json.loads(basis.OUT.read_text())["rows"]
    rows = [row for pair in pairs if (row := compare(pair)) is not None]
    metrics = Counter(
        pairs=len(pairs),
        eligible_pairs=len(rows),
        strict_overlap_savings=sum(row["overlap_avoidable_bytes"] > 0 for row in rows),
    )
    for key in ("online_worst_case_bytes", "known_overlap_bytes", "overlap_avoidable_bytes"):
        metrics[key] = sum(row[key] for row in rows)
    result = {"source_budget": BUDGET, "summary": dict(metrics), "episodes": rows}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(dict(metrics), flush=True)
    return result


if __name__ == "__main__":
    run()
