"""Rebind a learned observation to a real older source lacking its function."""

import ast
import json
from collections import Counter
from functools import cache

import native_observer_synthesis as study
from native_route_bench import OUT as RESULTS
from source_observation import decide, field_name, linked_rows, passes, source_index

OUT = RESULTS / "native_observer_rebinding.json"
LEGACY = "issue_1138_before"
BUDGETS = (1, 3, 6, 12)


def scopes(node):
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            if value and all(isinstance(child, ast.stmt) for child in value):
                yield value
            for child in value:
                if isinstance(child, ast.AST) and not isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    yield from scopes(child)
        elif isinstance(value, ast.AST):
            yield from scopes(value)


def producer_sites(path):
    lines, definitions = source_index(path)
    result = {}
    for name, function in definitions.items():
        for block in scopes(function):
            for current, following in zip(block, block[1:]):
                if (
                    isinstance(current, ast.Assign)
                    and len(current.targets) == 1
                    and isinstance(current.targets[0], ast.Name)
                    and isinstance(current.value, (ast.Call, ast.Subscript))
                ):
                    local = current.targets[0].id
                    anchor = lines[following.lineno - 1].strip()
                    if field_name(local) and 3 <= len(anchor) <= 150:
                        result[following.lineno, name] = (local, anchor)
    return [(name, *result[line, name]) for line, name in sorted(result)]


@cache
def legacy_data():
    loaded, _ = study.book()
    data = []
    for row in loaded["filing"]["rows"]:
        if row["version"] != study.TRAIN_VERSION["filing"]:
            continue
        _, _, _, output = study.replay_filing(LEGACY, study.filing_key(row), "[]")
        data.append(
            {
                **row,
                "version": LEGACY,
                "response": [{"value": amount} for amount in output],
                "amount_origins": [],
            }
        )
    return data


def candidate(original, site):
    function, local, anchor = site
    decision = original["decision"]
    observer, alias = decision["rows"].split(".")
    return {
        "observers": [
            {
                "id": observer,
                "function": function,
                "event": "line",
                "anchor": anchor,
                "read": {alias: local},
            }
        ],
        "decision": decision,
    }


def diagnose(training, original, sites):
    results = []
    for i, site in enumerate(sites):
        proposed = candidate(original, site)
        feedback = study.calibration("filing", training, proposed)
        valid = sum(check.get("outcome") == "correct" for check in feedback)
        wrong = sum(check.get("outcome") == "wrong" for check in feedback)
        results.append(
            {
                "site": site,
                "index": i,
                "correct": valid,
                "wrong": wrong,
                "available": sum(bool(check.get("event_count")) for check in feedback),
                "plan": proposed,
            }
        )
    return results


def run():
    if not study.OUT.exists():
        raise FileNotFoundError(study.OUT)
    model = json.loads(study.OUT.read_text())
    compiled = json.loads(
        (study.OUT.parent / "native_observer_induction.json").read_text()
    )
    learned = {
        track["fold"]: track["plan"]
        for track in [*model, *compiled]
        if track["tool"] == "filing"
        and (track.get("condition") or track.get("model_track"))
        in ("schema_revised", "reasoned_revised", "observer_only")
        and not track["deployment"].get("error")
        and (
            bool(track.get("consistent_candidates"))
            or any(
                event.get("outcome") == "correct"
                for event in track.get("calibration", ())
            )
        )
        and track["plan"]
        and isinstance(track["plan"].get("decision"), dict)
        and track["plan"]["decision"].get("mode") == "unique"
        and isinstance(track["plan"]["decision"].get("rows"), str)
        and "." in track["plan"]["decision"]["rows"]
        and "_of_period_type" in {x["function"] for x in track["plan"]["observers"]}
    }
    records = legacy_data()
    firms = sorted({row["ticker"] for row in records})
    sites = producer_sites(study.source_paths("filing", LEGACY)[0])
    tracks = []
    for fold in range(3):
        original = learned.get(fold, study.MANUAL["filing"])
        source = "model_or_induced" if fold in learned else "manual"
        selected = {ticker for i, ticker in enumerate(firms) if i % 3 == fold}
        calibration = [row for row in records if row["ticker"] in selected]
        holdout = [row for row in records if row["ticker"] not in selected]
        training = [
            next(row for row in calibration if row["request"]["period"] == period)
            for period in ("annual", "quarterly")
        ]
        tried = diagnose(training, original, sites[: max(BUDGETS)])
        tracks.append(
            {
                "fold": fold,
                "origin": source,
                "uncorrected": study.evaluate("filing", holdout, original),
                "training": [study.filing_key(row) for row in training],
                "trials": tried,
                "budget": {
                    budget: deploy(training, holdout, tried[:budget])
                    for budget in BUDGETS
                },
            }
        )
    OUT.write_text(json.dumps(tracks, indent=2, sort_keys=True) + "\n")
    print(f"{len(tracks)} folds tested on the actual pre-window source", flush=True)
    return tracks


def complete_scope(row, observed, ctx, decision):
    # Compare the scoped identity of the observed candidates with the separately
    # available accession-scoped source, without using the answer key.
    low, high = ctx["window"]
    authoritative = {
        (r["period_end"], r["duration_days"], r["value"])
        for r in row["raw_facts"]
        if r["period_end"] == ctx["period_end"]
        and r["duration_days"] is not None
        and low <= r["duration_days"] <= high
    }
    measured = {
        (r.get("period_end"), r.get("duration_days"), r.get(decision.value))
        for r in observed
        if passes(r, decision.scope, ctx)
    }
    return bool(authoritative) and authoritative == measured


def checked_deployment(holdout, plan):
    scores = Counter(correct=0, wrong=0, withheld=0, source_checks=0)
    for row in holdout:
        decision, ctx, frames, _, exhausted = study.execution("filing", row, plan)
        value = decide(decision, frames, ctx, exhausted)
        if value is not None:
            scores["source_checks"] += 1
            if not complete_scope(
                row, linked_rows(decision, frames, ctx, exhausted), ctx, decision
            ):
                value = None
        scores[study.grade("filing", row, value, decision.mode)] += 1
    return dict(scores)


def deploy(training, holdout, trials):
    fits = [row for row in trials if row["correct"] and not row["wrong"]]
    if not fits:
        return {
            "probes": len(trials) * len(training),
            "selected": None,
            "withheld": len(holdout),
        }
    choice = max(fits, key=lambda stat: (stat["correct"], -stat["index"]))
    return {
        "probes": len(trials) * len(training),
        "selected": choice["site"],
        **study.evaluate("filing", holdout, choice["plan"])["overall"],
        "with_completeness_check": checked_deployment(holdout, choice["plan"]),
    }


if __name__ == "__main__":
    run()
