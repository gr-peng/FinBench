"""Keep a verified work scope across a stream with interleaved cache keys."""

import json
from collections import Counter

import quantstats_replay as native
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "quantstats_session_replay.json"
SCHEDULES = {
    "table_first": (
        ("table", 1),
        ("vector", 2),
        ("vector", 1),
        ("table", 2),
        ("table", 1),
        ("vector", 1),
    ),
    "vector_first": (
        ("vector", 1),
        ("table", 2),
        ("table", 1),
        ("vector", 2),
        ("vector", 3),
        ("table", 1),
    ),
    "reset": (
        ("table", 1),
        ("vector", 2),
        None,
        ("vector", 1),
        ("table", 2),
        ("table", 1),
    ),
    "adjacent": (
        ("table", 1),
        ("vector", 1),
        ("vector", 2),
        ("table", 1),
        ("vector", 1),
    ),
}
METHODS = (
    "shared",
    "previous_request",
    "retry_on_type",
    "tracked_scope",
    "fresh_worker",
)
SCHEMA_SCHEDULE = (
    ("table", 1, "first"),
    ("table", 2, "second"),
    ("table", 1, "requested"),
    ("table", 2, "second"),
    None,
    ("table", 1, "requested"),
)
SCHEMA_METHODS = (
    "shared",
    "tracked_scope",
    "retry_on_type",
    "retry_on_schema",
    "tracked_schema",
)


def isolated(package, rows, target):
    """Execute with an empty library cache while preserving the resident session."""
    resident = package.utils._PREPARE_RETURNS_CACHE
    package.utils._PREPARE_RETURNS_CACHE = {}
    try:
        return native.native_call(package, "volatility", rows, target)
    finally:
        package.utils._PREPARE_RETURNS_CACHE = resident


def schema_matches(value, expected):
    return value["kind"] == expected["kind"] and (
        value["kind"] == "number" or value["value"].keys() == expected["value"].keys()
    )


def stream(package, rows, schedule, method, collision_confirmed):
    resident = package.utils._PREPARE_RETURNS_CACHE
    resident.clear()
    retained_schemas = {}
    previous = None
    totals = Counter(cases=0, correct=0, wrong=0, native_calls=0, isolated=0, retries=0)
    trace = []
    for entry in schedule:
        if entry is None:
            resident.clear()
            retained_schemas.clear()
            previous = None
            trace.append({"reset": True})
            continue
        shape, scale, *label = entry
        column = label[0] if label else "quote"
        target = native.DEFAULT | {"shape": shape, "scale": scale, "column": column}
        expected = native.reference(
            "volatility", rows, {"target": target, "before": []}
        )
        key = tuple((date, value * scale) for date, value in rows)
        schema = shape, column if shape == "table" else None
        snapshot = retained_schemas.get(key)
        previous_conflict = (
            previous is not None and previous[0] == key and previous[1] != shape
        )
        scoped_conflict = snapshot is not None and snapshot[0] != shape
        schema_conflict = snapshot not in (None, schema)
        isolate = (
            method == "fresh_worker"
            or collision_confirmed
            and (
                (method == "previous_request" and previous_conflict)
                or (method == "tracked_scope" and scoped_conflict)
                or (method == "tracked_schema" and schema_conflict)
            )
        )
        counts = Counter(cases=1, native_calls=1)
        if isolate:
            value = isolated(package, rows, target)
            counts["isolated"] += 1
        else:
            value = native.native_call(package, "volatility", rows, target)
            retained_schemas.setdefault(key, schema)
            wrong_type = method == "retry_on_type" and value["kind"] != expected["kind"]
            wrong_schema = method == "retry_on_schema" and not schema_matches(
                value, expected
            )
            if wrong_type or wrong_schema:
                value = isolated(package, rows, target)
                counts.update(isolated=1, retries=1, native_calls=1)
        correct = native.equal(value, expected)
        counts.update(correct=correct, wrong=not correct)
        totals.update(counts)
        trace.append(
            {
                "target_shape": shape,
                "scale": scale,
                "resident_first_shape": snapshot[0] if snapshot else None,
                **(
                    {"target_column": column, "result_columns": sorted(value["value"])}
                    if label and value["kind"] == "columns"
                    else {}
                ),
                "result_kind": value["kind"],
                "correct": correct,
                "isolated": bool(counts["isolated"]),
                "retried": bool(counts["retries"]),
            }
        )
        previous = key, shape
    return dict(totals), trace


def audit_column_identity(package, samples, calibration):
    trial, example = stream(package, calibration, SCHEMA_SCHEDULE[:3], "shared", False)
    confirmed = not example[-1]["correct"] and example[-1]["result_kind"] == "columns"
    counts = {method: Counter() for method in SCHEMA_METHODS}
    traces = {}
    for case, (_, levels) in enumerate(samples):
        rows = native.returns(levels)
        for method in SCHEMA_METHODS:
            totals, trace = stream(package, rows, SCHEMA_SCHEDULE, method, confirmed)
            counts[method].update(totals)
            if case == 0:
                traces[method] = trace
    return {
        "calibration": trial,
        "positive_calibration": confirmed,
        "metrics": {method: dict(totals) for method, totals in counts.items()},
        "sample_traces": traces,
    }


def run():
    samples = list(native.deployment_windows())
    calibration = native.returns(next(iter(native.calibrations()))[1])
    request = native.accept({"before": [{"shape": "table"}]}, len(calibration))
    result = {}
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            confirmed = bool(
                native.classify(package, "volatility", calibration, request)
            )
            stats = {method: Counter() for method in METHODS}
            examples = {}
            for case, (_series, levels) in enumerate(samples):
                rows = native.returns(levels)
                for name, events in SCHEDULES.items():
                    for method in METHODS:
                        totals, trace = stream(package, rows, events, method, confirmed)
                        stats[method].update(totals)
                        if case == 0:
                            examples.setdefault(name, {})[method] = trace
            result[version] = {
                "positive_calibration": confirmed,
                "metrics": {method: dict(stats[method]) for method in METHODS},
                "sample_traces": examples,
                "column_identity": audit_column_identity(package, samples, calibration),
            }
    summary = {"windows": len(samples), "versions": result}
    OUT.write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{len(samples) * len(SCHEDULES) * len(result)} versioned streaming scenarios",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
