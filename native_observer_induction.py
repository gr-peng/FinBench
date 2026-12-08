"""Induce release conditions from model-discovered, executable observation sites."""

import json
from collections import Counter
from itertools import product

import native_observer_synthesis as study
from native_route_bench import OUT as RESULTS
from source_observation import InvalidPlan, Observer, decide, field_name, source_index

OUT = RESULTS / "native_observer_induction.json"


def sources(captures, observer):
    for alias in (None, *observer.fields):
        name = observer.key if alias is None else f"{observer.key}.{alias}"
        vals = []
        for _, _, frames, _, exhausted in captures:
            if observer.key in exhausted:
                vals.append([])
                continue
            entries = frames.get(observer.key, ())
            if alias:
                groups = [r.get(alias) for r in entries]
                entries = [
                    row
                    for group in groups
                    for row in (group if isinstance(group, list) else [group])
                ]
            vals.append([r for r in entries if isinstance(r, dict)])
        if any(vals):
            yield name, vals


def field_sets(entries):
    raw = [row for case in entries for row in case]
    keys = sorted({k for row in raw for k in row if field_name(k)})
    cols = {k: [row[k] for row in raw if row.get(k) is not None] for k in keys}
    return {k: v for k, v in cols.items() if v}


def predicates(tool, name, entries, contexts, answers):
    cols = field_sets(entries)
    if tool == "market":
        switches = [k for k, v in cols.items() if all(type(x) is bool for x in v)]
        symbols = [
            k
            for k, v in cols.items()
            if all(isinstance(x, str) for x in v)
            and any(ctx["ticker"] in v for ctx in contexts)
        ]
        for flag, ticker in product(switches, symbols or [None]):
            scope = [[flag, "eq", "requested_adjusted"]]
            if ticker:
                scope.append([ticker, "eq", "ticker"])
            yield {"rows": name, "mode": "bind", "link": [], "scope": scope}
        return

    ends = [
        k
        for k, v in cols.items()
        if all(isinstance(x, str) for x in v)
        and any(ctx["period_end"] in v for ctx in contexts)
    ]
    lengths = [
        k
        for k, v in cols.items()
        if all(type(x) is int and 0 <= x <= 4000 for x in v)
        and any(
            lo <= x <= hi for ctx in contexts for lo, hi in (ctx["window"],) for x in v
        )
    ]
    amounts = [
        k
        for k, v in cols.items()
        if all(type(x) in (int, float) for x in v)
        and any(answer in v for answer in answers)
    ]
    for end, duration, amount in product(ends, lengths, amounts):
        if duration == amount:
            continue
        yield {
            "rows": name,
            "mode": "unique",
            "value": amount,
            "link": [],
            "scope": [[end, "eq", "period_end"], [duration, "between", "window"]],
        }


def infer(tool, training, proposal, *, limit=3):
    options = []
    untyped = proposal.get("observers")
    if not isinstance(untyped, list):
        return None, []
    answers = [study.expected(tool, r) for r in training]
    for item in untyped[:limit]:
        try:
            observer = Observer.parse(item)
        except InvalidPlan:
            continue
        draft = {
            "observers": [item],
            "decision": {
                "rows": observer.key,
                "mode": "bind",
                "link": [],
                "scope": [],
            },
        }
        records = [study.execution(tool, r, draft) for r in training]
        contexts = [r[1] for r in records]
        for name, entries in sources(records, observer):
            for predicate in predicates(tool, name, entries, contexts, answers):
                plan = {**draft, "decision": predicate}
                _, decision = study.parse_plan(plan)
                verdicts = [
                    study.grade(
                        tool,
                        row,
                        decide(decision, frames, ctx, exhausted),
                        decision.mode,
                    )
                    for row, (_, ctx, frames, _, exhausted) in zip(
                        training, records, strict=True
                    )
                ]
                counts = Counter(verdicts)
                if counts["wrong"] or not counts["correct"]:
                    continue
                width = sum(
                    len(json.dumps(row, sort_keys=True))
                    for group in entries
                    for row in group
                )
                rank = (-counts["correct"], width, json.dumps(plan, sort_keys=True))
                options.append((rank, plan, verdicts))
    options.sort(key=lambda x: x[0])
    return (
        options[0][1] if options else None,
        [{"plan": p, "observed_outcomes": v} for _, p, v in options],
    )


def completed_observers(tool, suggested=None):
    paths = study.source_paths(tool, study.TRAIN_VERSION[tool])
    available = {}
    for path in paths:
        for qualified, node in source_index(path)[1].items():
            root = qualified.split(".")[0]
            if tool == "market" and root not in {
                "download",
                "_download_one",
                "auto_adjust",
            }:
                continue
            if tool == "filing" and root not in study.edgar.NAMES:
                continue
            available[qualified] = node
    if suggested is None:
        names = list(available)
    else:
        seen = suggested.get("observers")
        seen = seen if isinstance(seen, list) else []
        names = list(
            dict.fromkeys(
                item["function"]
                for item in seen
                if isinstance(item, dict)
                and isinstance(item.get("function"), str)
                and item["function"] in available
            )
        )
    result = []
    for name in names:
        function = available[name]
        arguments = [
            item.arg
            for item in (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
            if field_name(item.arg)
        ][:7]
        capture = {arg: arg for arg in arguments}
        alias = "returned" if "returned" not in capture else "output"
        capture[alias] = "$return"
        result.append(
            {
                "id": f"obs{len(result)}",
                "function": name,
                "event": "return",
                "read": capture,
            }
        )
    return {"observers": result}


def results_for(tool, fold, origin, proposal, training, heldout, *, limit=3):
    plan, fit = infer(tool, training, proposal, limit=limit)
    return {
        "tool": tool,
        "fold": fold,
        "model_track": origin,
        "generated_observers": proposal.get("observers"),
        "calibration_probe_limit": limit * len(training),
        "plan": plan,
        "consistent_candidates": fit,
        "deployment": study.evaluate(tool, heldout, plan or {}),
    }


def run():
    archive = json.loads(study.OUT.read_text())
    loaded, _ = study.book()
    rows = {
        "market": [
            {**r, "target": basis}
            for r, basis in product(loaded["market"]["rows"], ("quote", "adjusted"))
        ],
        "filing": loaded["filing"]["rows"],
    }
    tracks = []
    for track in archive:
        if track["condition"] not in {
            "initial",
            "schema_initial",
            "schema_revised",
            "reasoned_initial",
            "reasoned_revised",
            "observer_only",
        }:
            continue
        tool, fold = track["tool"], track["fold"]
        training, heldout = study.samples(tool, rows[tool], fold)
        result = results_for(
            tool, fold, track["condition"], track["plan"], training, heldout
        )
        result["source_billing_id"] = track["billing_id"]
        tracks.append(result)
        if track["condition"] in {"initial", "observer_only"}:
            completed = completed_observers(tool, track["plan"])
            result = results_for(
                tool,
                fold,
                track["condition"] + "_capture_completion",
                completed,
                training,
                heldout,
            )
            result["source_billing_id"] = track["billing_id"]
            tracks.append(result)
    for tool, fold in product(rows, range(3)):
        training, heldout = study.samples(tool, rows[tool], fold)
        static = completed_observers(tool)
        for label, limit in (
            ("static_equal_budget", 3),
            ("static_all", len(static["observers"])),
        ):
            tracks.append(
                results_for(
                    tool,
                    fold,
                    label,
                    static,
                    training,
                    heldout,
                    limit=limit,
                )
            )
    OUT.write_text(json.dumps(tracks, indent=2, sort_keys=True) + "\n")
    print(f"{len(tracks)} observer tracks used for release-rule induction", flush=True)
    return tracks


if __name__ == "__main__":
    run()
