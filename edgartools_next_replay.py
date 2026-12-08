"""Compare a patch-directed additional replay with fixed probes and extra generation."""

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import edgartools_cashflow as cash
from campus_api import Campus, FLASH
from edgartools_cashflow_render import compile_plan
from edgartools_surface_refinement import (
    ANSWER_BUDGET,
    BASE,
    OUT as FIRST_ROUND,
    benchmark,
    certify,
    choose_probes,
    query_model,
    scores,
)
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "edgartools_next_replay.json"
ARCHIVE = RESULTS / "edgartools_next_replay_responses.jsonl"
METHODS = ("original", "fixed_probe", "second_generation", "model_directed_probe")


def witnesses(view, plan):
    """Test component facts that the model included in its previous rule."""
    for index, row in enumerate(view.components):
        if any(row[key] != view.fact[key] for key in plan["match"]):
            continue
        if plan["exclude_dimensioned"] and row["is_dimensioned"]:
            continue
        if plan["value"] == "nonzero" and row["numeric_value"] in (None, 0):
            continue
        if plan["value"] == "known" and row["numeric_value"] is None:
            continue
        for key, value in (
            ("is_dimensioned", not row["is_dimensioned"]),
            ("period_start", row["period_start"] + dt.timedelta(days=1)),
            ("period_end", row["period_end"] + dt.timedelta(days=1)),
            ("unit", "EUR" if row["unit"] == "USD" else "USD"),
            ("numeric_value", 0),
            ("numeric_value", None),
        ):
            if value != row[key]:
                yield view.modify(
                    index, key, value, "candidate-directed controlled replay"
                )


def choose_probe(menu, current, method):
    if not menu or method not in {"fixed_probe", "model_directed_probe"}:
        return None
    if method == "fixed_probe":
        return menu[0]
    # Query the first isolated change that the deployed rule cannot distinguish
    # from the existing rejected receipt. Its authoritative answer stays hidden.
    return next(
        (view for view in menu if view.execute(current) != view.fact["numeric_value"]),
        None,
    )


def evaluate(bank, task, initial, method):
    incident, pool, heldout, stress = task
    fields = BASE | set(initial["added_fields"])
    current = initial["chosen"]["plan"]
    guard = compile_plan(
        current, matchable=fields - {"concept", "numeric_value", "is_dimensioned"}
    )
    prior = [
        incident,
        *[certify(view) for view in choose_probes(incident.view, pool, True)],
    ]
    assert len(prior) == ANSWER_BUDGET + 1
    offered = list(witnesses(incident.view, current))
    selected = choose_probe(offered, guard, method)
    added = certify(selected) if selected else None
    trace = [*prior, *([added] if added else [])]
    revision = response = None
    contradicted = added is not None and added.view.execute(guard) != added.amount
    if contradicted or method == "second_generation":
        proposals, response = query_model(bank, trace, fields, previous=current)
        revision = next(
            (
                item
                for item in proposals
                if all(r.view.execute(item["guard"]) == r.amount for r in trace)
            ),
            None,
        )
    if revision:
        after_patch = revision["guard"]
    elif contradicted:
        after_patch = None
    else:
        after_patch = guard
    empirical = scores(after_patch, heldout)
    controlled = scores(after_patch, stress)
    return {
        "incident": incident.view.key,
        "issuer": incident.view.ticker,
        "method": method,
        "extra_replay": (
            {
                "call": selected.key,
                "field": selected.changes[0][1],
                "action": added.action,
                "contradicted": contradicted,
            }
            if added
            else None
        ),
        "extra_generation": response,
        "revision": revision,
        "deployed": after_patch is not None,
        "authentic_holdout": empirical,
        "controlled_holdout": controlled,
        "exact": after_patch is not None
        and empirical["correct"] == empirical["total"]
        and controlled["correct"] == controlled["total"],
    }


def run(live=False, workers=1):
    cash.verify_sources()
    first = json.loads(FIRST_ROUND.read_text())["rows"]
    programs = {
        row["incident"]: row
        for row in first
        if row["condition"] == "independent_minimum"
    }
    jobs = [
        (task, programs[task[0].view.key], method)
        for task in benchmark()
        if programs[task[0].view.key]["chosen"] is not None
        for method in METHODS
    ]
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="edgartools_next_replay",
        ordinary_limit=512,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda args: evaluate(bank, *args), jobs))
    summary = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        summary[method] = {
            "episodes": len(group),
            "exact": sum(row["exact"] for row in group),
            "extra_replays": sum(bool(row["extra_replay"]) for row in group),
            "extra_generations": sum(bool(row["extra_generation"]) for row in group),
            "revisions": sum(bool(row["revision"]) for row in group),
            **{
                kind: {
                    field: sum(row[kind][field] for row in group)
                    for field in ("correct", "total", "regressions")
                }
                for kind in ("authentic_holdout", "controlled_holdout")
            },
        }
    OUT.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, workers=args.workers)
