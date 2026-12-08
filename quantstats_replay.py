"""Replay published financial metrics with independently typed inputs and session state."""

import csv
import importlib
import io
import json
import math
import sys
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from statistics import stdev

import pandas as pd

import tradingagents_replay as market
from benchmark import ROOT
from native_route_bench import OUT as RESULTS

SOURCE = ROOT / "data" / "quantstats"
OUT = RESULTS / "quantstats_replay.json"
VERSIONS = ("0.0.81", "0.0.82", "0.0.84")
DEFAULT = {"shape": "vector", "scale": 1, "omit": []}
REPAIRS = frozenset({"drop_missing", "normalize_level", "isolate_history"})
METRICS = ("drawdown", "volatility")


def verified(record):
    path = SOURCE / record["file"]
    body = path.read_bytes()
    if sha256(body).hexdigest() != record["sha256"]:
        raise ValueError(f"QuantStats replay source changed: {path.name}")
    return body


@contextmanager
def upstream(version):
    manifest = json.loads((SOURCE / "sources.json").read_text())
    record = next(item for item in manifest if item["version"] == version)
    verified(record)
    wheel = str(SOURCE / record["file"])
    if "quantstats" in sys.modules:
        raise RuntimeError("Open native replays one release at a time")
    sys.path.insert(0, wheel)
    try:
        package = importlib.import_module("quantstats")
        if package.__version__ != version or not package.__file__.startswith(wheel):
            raise RuntimeError("Replay imported a different QuantStats release")
        yield package
    finally:
        sys.path.remove(wheel)
        for name in tuple(sys.modules):
            if name == "quantstats" or name.startswith("quantstats."):
                del sys.modules[name]


def lawful(change, size):
    if not isinstance(change, dict) or change.keys() - DEFAULT.keys():
        return False
    factor = change.get("scale", 1)
    omitted = change.get("omit", [])
    return (
        change.get("shape", "vector") in ("vector", "table")
        and type(factor) in (float, int)
        and 1e-7 <= factor <= 1e6
        and isinstance(omitted, list)
        and len(omitted) <= min(2, size - 2)
        and all(type(index) is int and 0 <= index < size for index in omitted)
        and len(set(omitted)) == len(omitted)
    )


def accept(request, size):
    if not isinstance(request, dict) or request.keys() - {"target", "before"}:
        return None
    target = request.get("target", {})
    before = request.get("before", [])
    if (
        not lawful(target, size)
        or not isinstance(before, list)
        or len(before) > 1
        or any(not lawful(call, size) for call in before)
    ):
        return None
    return {"target": DEFAULT | target, "before": [DEFAULT | call for call in before]}


def observations(rows, factor=1, omitted=()):
    return [
        None if i in omitted else value * factor for i, (_, value) in enumerate(rows)
    ]


def reference(metric, rows, request):
    change = request["target"]
    values = [
        v for v in observations(rows, change["scale"], change["omit"]) if v is not None
    ]
    if metric == "drawdown":
        highest = values[0]
        drawdown = 0
        for value in values:
            highest = max(highest, value)
            drawdown = min(drawdown, value / highest - 1)
        return {"kind": "number", "value": drawdown}
    value = stdev(values)
    if change["shape"] == "table":
        return {"kind": "columns", "value": {change.get("column", "quote"): value}}
    return {"kind": "number", "value": value}


def format_output(value):
    if isinstance(value, pd.Series):
        return {
            "kind": "columns",
            "value": {str(k): float(v) for k, v in value.items()},
        }
    return {"kind": "number", "value": float(value)}


def equal(a, b):
    if a["kind"] != b["kind"]:
        return False
    if a["kind"] == "number":
        return math.isclose(a["value"], b["value"], abs_tol=1e-12, rel_tol=1e-10)
    return a["value"].keys() == b["value"].keys() and all(
        math.isclose(value, b["value"][k], abs_tol=1e-12, rel_tol=1e-10)
        for k, value in a["value"].items()
    )


def native_call(package, metric, rows, change, repairs=frozenset()):
    values = observations(rows, change["scale"], change["omit"])
    dates = pd.to_datetime([date for date, _ in rows])
    vector = pd.Series(
        values, index=dates, name=change.get("column", "quote"), dtype=float
    )
    if metric == "drawdown":
        if "drop_missing" in repairs:
            vector = vector.dropna()
        if "normalize_level" in repairs:
            vector = vector * (100 / vector.dropna().iloc[0])
        return format_output(package.stats.max_drawdown(vector))
    # Absence is part of the price-series task. Volatility compares complete
    # typed daily returns to isolate effects of the calling history.
    frame = vector.to_frame() if change["shape"] == "table" else vector
    return format_output(package.stats.volatility(frame, annualize=False))


def replay(package, metric, rows, request, repairs=frozenset()):
    cache = package.utils._PREPARE_RETURNS_CACHE
    cache.clear()
    for prior in request["before"]:
        native_call(package, metric, rows, prior)
    if "isolate_history" in repairs:
        cache.clear()
    return native_call(package, metric, rows, request["target"], repairs)


def calibrations():
    market.verify_sources()
    for ticker in ("AAPL", "MSFT", "SPY"):
        frame = market.chart(ticker)["Close"]
        rows = [
            (stamp.date().isoformat(), float(value)) for stamp, value in frame.items()
        ]
        yield ticker, rows


def returns(rows):
    return [
        (after[0], after[1] / before[1] - 1) for before, after in zip(rows, rows[1:])
    ]


def deployment_windows():
    contract = json.loads((SOURCE / "prices.json").read_text())
    raw = list(csv.DictReader(io.StringIO(verified(contract).decode("utf-8-sig"))))
    for name in contract["series"]:
        typed = [
            (r[contract["date"]], float(r[name]))
            for r in raw
            if r[name] not in ("", ".") and r[contract["date"]].startswith("2024-")
        ]
        for start in range(0, len(typed) - 14, 15):
            yield name, typed[start : start + 15]


def deployment_cases(metric, rows):
    if metric == "volatility":
        for target, prior in (
            ("vector", None),
            ("vector", "table"),
            ("table", "vector"),
        ):
            before = [{"shape": prior}] if prior else []
            yield accept({"target": {"shape": target}, "before": before}, len(rows))
    else:
        original = max(value for _, value in rows)
        for maximum in (None, 0.55, 10, 250):
            scale = 1 if maximum is None else maximum / original
            for omitted in ([], [len(rows) // 2]):
                yield accept({"target": {"scale": scale, "omit": omitted}}, len(rows))


def classify(package, metric, rows, request):
    """Find which replay changes alone account for the verified discrepancy."""
    baseline = reference(metric, rows, request)
    observed = replay(package, metric, rows, request)
    if equal(baseline, observed):
        return []
    cleanups = {}
    if metric == "volatility" and request["before"]:
        cleanups["isolate_history"] = request | {"before": []}
    if metric == "drawdown":
        cleanups["normalize_level"] = request | {
            "target": request["target"] | {"scale": 100 / rows[0][1]}
        }
        if request["target"]["omit"]:
            excluded = set(request["target"]["omit"])
            present = [row for i, row in enumerate(rows) if i not in excluded]
            contiguous = request | {"target": request["target"] | {"omit": []}}
            if equal(reference(metric, present, contiguous), baseline) and equal(
                replay(package, metric, present, contiguous), baseline
            ):
                cleanups["drop_missing"] = None
    discoveries = []
    for repair, contrast in cleanups.items():
        if contrast is None or (
            equal(reference(metric, rows, contrast), baseline)
            and equal(replay(package, metric, rows, contrast), baseline)
        ):
            discoveries.append(repair)
    return discoveries


def score(package, metric, samples, repairs):
    totals = Counter(
        cases=0, native_correct=0, candidate_correct=0, recovered=0, regressions=0
    )
    for _, rows in samples:
        typed = returns(rows) if metric == "volatility" else rows
        for request in deployment_cases(metric, typed):
            expected = reference(metric, typed, request)
            native = equal(expected, replay(package, metric, typed, request))
            candidate = equal(
                expected, replay(package, metric, typed, request, repairs)
            )
            totals.update(
                cases=1,
                native_correct=native,
                candidate_correct=candidate,
                recovered=candidate and not native,
                regressions=native and not candidate,
            )
    return dict(totals)


def history_scope(package, samples, calibration):
    """Compare resolving every request in isolation to isolating only proven interactions."""
    test = native_history_cases()
    rows = returns(calibration)
    active = bool(classify(package, "volatility", rows, accept(test[2], len(rows))))
    methods = ("persistent", "isolate_all", "shape_only", "scoped", "revalidated_scope")
    scores = {key: Counter(cases=0, correct=0, extra_isolations=0) for key in methods}
    cold_digest = sha256()
    persistent_digest = sha256()
    same_values = 0
    cold_counts = Counter(correct=0, different=0)
    for _, levels in samples:
        rows = returns(levels)
        for action in test:
            request = accept(action, len(rows))
            expected = reference("volatility", rows, request)
            target = request["target"]
            cold = replay(package, "volatility", rows, request | {"before": []})
            persistent = replay(package, "volatility", rows, request)
            cold_digest.update(json.dumps(cold, sort_keys=True).encode())
            persistent_digest.update(json.dumps(persistent, sort_keys=True).encode())
            cold_counts.update(
                correct=equal(expected, cold), different=not equal(persistent, cold)
            )
            prefix = request["before"]
            shape_changes = bool(prefix) and prefix[0]["shape"] != target["shape"]
            collision = shape_changes and observations(
                rows, prefix[0]["scale"], prefix[0]["omit"]
            ) == observations(rows, target["scale"], target["omit"])
            same_values += collision
            isolation = {
                "persistent": False,
                "isolate_all": True,
                "shape_only": shape_changes,
                "scoped": collision,
                "revalidated_scope": active and collision,
            }
            for method, use_fresh in isolation.items():
                result = cold if use_fresh else persistent
                scores[method].update(
                    cases=1, correct=equal(expected, result), extra_isolations=use_fresh
                )
    return {
        "positive_calibration": active,
        "different_prior_shape_with_same_values": same_values,
        "cold_target": dict(cold_counts),
        "cold_output_sha256": cold_digest.hexdigest(),
        "persistent_output_sha256": persistent_digest.hexdigest(),
        "scores": {key: dict(total) for key, total in scores.items()},
    }


def native_history_cases():
    return (
        {},
        {"before": [{"shape": "vector"}]},
        {"before": [{"shape": "table"}]},
        {"before": [{"shape": "table", "scale": 2}]},
        {"target": {"shape": "table"}, "before": [{"shape": "vector"}]},
        {"target": {"shape": "table"}, "before": [{"shape": "table"}]},
        {"target": {"shape": "table"}},
    )


def run():
    samples = list(deployment_windows())
    check = list(calibrations())
    result = {}
    for version in VERSIONS:
        with upstream(version) as q:
            witness = {}
            for name, rows in check:
                relatives = {
                    "scale_below_one": ("drawdown", rows, {"target": {"scale": 0.001}}),
                    "drop_observation": ("drawdown", rows, {"target": {"omit": [2]}}),
                    "change_preceding_shape": (
                        "volatility",
                        returns(rows),
                        {"before": [{"shape": "table"}]},
                    ),
                }
                witness[name] = {}
                for label, (metric, values, change) in relatives.items():
                    request = accept(change, len(values))
                    witness[name][label] = {
                        "actual": replay(q, metric, values, request),
                        "expected": reference(metric, values, request),
                        "confirmed_dependencies": classify(q, metric, values, request),
                    }
            scores = {
                metric: {
                    "native": score(q, metric, samples, frozenset()),
                    "compiled": score(q, metric, samples, REPAIRS),
                }
                for metric in METRICS
            }
            result[version] = {
                "witness": witness,
                "scores": scores,
                "history_scope": history_scope(q, samples, check[0][1]),
            }
    summary = {"price_windows": len(samples), "releases": result}
    OUT.write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{len(samples)} independently sourced FX windows across {len(result)} QuantStats releases",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
