"""Measure field discovery and repair when replay receipts come from faulty sources."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product

import edgartools_cashflow as cash
from campus_api import Campus, FLASH
from edgartools_surface_refinement import (
    ARCHIVE as CLEAN_ARCHIVE,
    BASE,
    Receipt,
    certify,
    coordinate_probes,
    heldout_stress,
    load_views,
    natural_probes,
    query_model,
    scores,
)
from native_route_bench import OUT as RESULTS
from noisy_replay import DISTINCT, METHODS, acquire
from receipt_consensus import robust_extensions
from scope_experiment import FlashBank
from surface_refinement import conflicts, smallest_extensions

OUT = RESULTS / "edgartools_noisy_replay.json"
MODEL_OUT = RESULTS / "edgartools_noisy_repair.json"
BUDGET_OUT = RESULTS / "edgartools_noisy_budget.json"
PLACEMENT_OUT = RESULTS / "edgartools_fault_placement.json"
ARCHIVE = RESULTS / "edgartools_noisy_responses.jsonl"
ACTIONS = ("retain", "missing")
FAULTS = (
    ("clean", (), ()),
    ("flip_group0", (("source0", None),), ()),
    ("flip_group1", (("source1", None),), ()),
    ("flip_group2", (("source2", None),), ()),
    ("flip_anchor", (("source0", 0),), ()),
    ("flip_first_probe", (("source0", 1),), ()),
    ("flip_second_probe", (("source0", 2),), ()),
    ("outage", (), ("source0",)),
    ("two_group_agreement", (("source0", None), ("source1", None)), ()),
    ("two_split_faults", (("source0", 0), ("source1", 1)), ()),
)
MODEL_FAULTS = {
    "clean",
    "flip_group0",
    "flip_anchor",
    "flip_first_probe",
    "outage",
    "two_split_faults",
    "two_group_agreement",
}
MODEL_METHODS = ("single_report", "provenance", "provenance_sentinel")


@dataclass(frozen=True)
class Episode:
    views: tuple
    truth: tuple
    healthy: bool
    heldout: tuple
    stress: tuple

    @property
    def key(self):
        return self.views[0].key


def design():
    views = load_views()
    audited = tuple(certify(view) for view in views)
    for seed in audited:
        anchor = seed.view
        probes = coordinate_probes(anchor, natural_probes(anchor, views))
        if len(probes) != 2:
            continue
        truth = (seed, *map(certify, probes))
        healthy = all(item.action == "retain" for item in truth)
        if not healthy and tuple(item.action for item in truth) != (
            "missing",
            "retain",
            "retain",
        ):
            continue
        held = tuple(item for item in audited if item.view.ticker != anchor.ticker)
        stress_anchor = next(item.view for item in held if item.action == "missing")
        yield Episode(
            (anchor, *probes),
            truth,
            healthy,
            held,
            tuple(map(certify, heldout_stress(stress_anchor))),
        )


def authority(episode, faults, down):
    lookup = {item.view.key: (i, item.action) for i, item in enumerate(episode.truth)}

    def query(view, source):
        if source in down:
            return None
        i, action = lookup[view.key]
        if (source, None) in faults or (source, i) in faults:
            return ACTIONS[1 - ACTIONS.index(action)]
        return action

    return query


def receipt(view, action):
    return Receipt(view, None if action == "missing" else view.fact["numeric_value"])


def evaluate(episode, mode, method, budget=None, challenge_limit=1):
    name, faults, down = mode
    outcome = acquire(
        episode.views,
        authority(episode, faults, down),
        method,
        episode.views[0].fields,
        ACTIONS,
        replay_budget=budget,
        challenge_limit=challenge_limit,
    )
    certified = [
        receipt(view, outcome.labels[view.key])
        for view in episode.views
        if view.key in outcome.labels
    ]
    wrong = sum(
        outcome.labels.get(item.view.key, item.action) != item.action
        for item in episode.truth
    )
    missing = len(episode.views) - len(certified)
    actual = smallest_extensions(conflicts(episode.truth, BASE))
    inferred = smallest_extensions(conflicts(certified, BASE)) if not missing else None
    if inferred is not None and method in {"provenance", "provenance_sentinel"}:
        projected = robust_extensions(outcome.reports, BASE, episode.views[0].fields, 1)
        if inferred != projected:
            raise ValueError(
                "Certified labels and grouped consistency imply different edit surfaces"
            )
    return {
        "incident": episode.key,
        "healthy": episode.healthy,
        "mode": name,
        "method": method,
        "within_fault_budget": len({s for s, _ in faults} | set(down)) <= 1,
        "trace": outcome.trace,
        "verified": outcome.labels,
        "wrong_verified": wrong,
        "unresolved": missing,
        "inconsistent": outcome.inconsistent,
        "proved_faulty_sources": sorted(outcome.blamed_sources),
        "field_sets": inferred,
        "field_sets_correct": inferred == actual,
        "false_expansion": episode.healthy and inferred not in (None, (), ((),)),
        "certified_actions_correct": missing == 0 and wrong == 0,
    }


def model_eval(bank, episode, row):
    response = chosen = None
    scoped = row["field_sets"]
    if scoped and "missing" in row["verified"].values():
        fields = BASE | set(scoped[0])
        observed = [receipt(view, row["verified"][view.key]) for view in episode.views]
        candidates, response = query_model(bank, observed, fields)
        for candidate in candidates:
            try:
                if all(
                    item.view.execute(candidate["guard"]) == item.amount
                    for item in observed
                ):
                    chosen = candidate
                    break
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
    patch = chosen["guard"] if chosen else None
    holdout = scores(patch, episode.heldout)
    stress = scores(patch, episode.stress)
    return {
        "incident": episode.key,
        "mode": row["mode"],
        "method": row["method"],
        "healthy": episode.healthy,
        "response": response,
        "chosen": chosen,
        "wrong_verified": row["wrong_verified"],
        "within_fault_budget": row["within_fault_budget"],
        "false_deployment": episode.healthy and chosen is not None,
        "authentic_holdout": holdout,
        "controlled_holdout": stress,
        "exact": (
            chosen is None
            if episode.healthy
            else chosen is not None
            and holdout["correct"] == holdout["total"]
            and stress["correct"] == stress["total"]
        ),
    }


def summarize(records):
    groups = {}
    for method in sorted({row["method"] for row in records}):
        for eligible in (True, False):
            rows = [
                r
                for r in records
                if r["method"] == method and r["within_fault_budget"] == eligible
            ]
            groups[f"{method}/{'within_budget' if eligible else 'beyond_budget'}"] = {
                "episodes": len(rows),
                "complete_correct_labels": sum(
                    r["certified_actions_correct"] for r in rows
                ),
                "wrong_verified_episodes": sum(r["wrong_verified"] > 0 for r in rows),
                "correct_field_sets": sum(r["field_sets_correct"] for r in rows),
                "false_expansions": sum(r["false_expansion"] for r in rows),
                "withheld": sum(r["unresolved"] > 0 for r in rows),
                "inconsistency_reports": sum(r["inconsistent"] for r in rows),
                "replay_calls": sum(len(r["trace"]) for r in rows),
                "sentinel_replays": sum(
                    t["sentinel"] for r in rows for t in r["trace"]
                ),
            }
    return groups


def budget_curve(episodes):
    methods = ("independent_majority", "provenance", "provenance_sentinel")
    return {
        cap: summarize(
            [
                evaluate(episode, mode, method, budget=cap)
                for episode in episodes
                for mode in FAULTS
                for method in methods
            ]
        )
        for cap in range(3, 10)
    }


def stress_placement(episodes):
    sources = tuple(source for _, source in DISTINCT)
    strategies = (
        ("independent_majority", 1),
        ("provenance", 1),
        ("provenance_sentinel", 1),
        ("provenance_sentinel", None),
    )
    classifications = {"same_view": [], "different_views": []}
    for left, right in combinations(sources, 2):
        for left_view, right_view in product(range(3), repeat=2):
            category = "same_view" if left_view == right_view else "different_views"
            mode = (category, ((left, left_view), (right, right_view)), ())
            for episode in episodes:
                for method, challenge_limit in strategies:
                    row = evaluate(
                        episode, mode, method, challenge_limit=challenge_limit
                    )
                    if challenge_limit is None:
                        row["method"] = "provenance_challenge_all"
                    classifications[category].append(row)
    return {
        key: {
            method: data
            for method, data in summarize(rows).items()
            if method.endswith("/beyond_budget")
        }
        for key, rows in classifications.items()
    }


def run(live=False, model=True, workers=1):
    cash.verify_sources()
    episodes = {one.key: one for one in design()}
    records = [
        evaluate(episode, mode, method)
        for episode in episodes.values()
        for mode in FAULTS
        for method in METHODS
    ]
    summary = summarize(records)
    OUT.write_text(
        json.dumps({"summary": summary, "rows": records}, indent=2, sort_keys=True)
        + "\n"
    )
    BUDGET_OUT.write_text(
        json.dumps(budget_curve(episodes.values()), indent=2, sort_keys=True) + "\n"
    )
    PLACEMENT_OUT.write_text(
        json.dumps(stress_placement(episodes.values()), indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="edgartools_noisy_replay",
            ordinary_limit=512,
        )
        for line in CLEAN_ARCHIVE.read_text().splitlines():
            entry = json.loads(line)
            bank.entries.setdefault(entry["key"], entry)
        work = [
            row
            for row in records
            if row["mode"] in MODEL_FAULTS and row["method"] in MODEL_METHODS
        ]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            outputs = list(
                executor.map(
                    lambda row: model_eval(bank, episodes[row["incident"]], row), work
                )
            )
        results = {}
        for method in MODEL_METHODS:
            for eligible in (True, False):
                rows = [
                    row
                    for row in outputs
                    if row["method"] == method
                    and row["within_fault_budget"] == eligible
                ]
                needed = [row for row in rows if not row["healthy"]]
                results[
                    f"{method}/{'within_budget' if eligible else 'beyond_budget'}"
                ] = {
                    "repair_episodes": len(needed),
                    "exact_repairs": sum(row["exact"] for row in needed),
                    "native_exact_repairs": sum(
                        row["chosen"] is not None
                        and row["authentic_holdout"]["correct"]
                        == row["authentic_holdout"]["total"]
                        for row in needed
                    ),
                    "holdout_regressions": sum(
                        row["authentic_holdout"]["regressions"] for row in needed
                    ),
                    "healthy_controls": sum(row["healthy"] for row in rows),
                    "false_deployments": sum(row["false_deployment"] for row in rows),
                    "healthy_holdout_regressions": sum(
                        row["authentic_holdout"]["regressions"]
                        for row in rows
                        if row["healthy"]
                    ),
                    "unique_response_ids": len(
                        {
                            row["response"]["billing_id"]
                            for row in rows
                            if row["response"]
                        }
                    ),
                }
        MODEL_OUT.write_text(
            json.dumps({"summary": results, "rows": outputs}, indent=2, sort_keys=True)
            + "\n"
        )
        print(json.dumps(results, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--protocol-only", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, model=not args.protocol_only, workers=args.workers)
