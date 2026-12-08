"""Transfer the same authorization planner to native QuantStats cache histories."""

import json
from collections import Counter

import probe_decision as planner
import quantstats_replay as native
from native_route_bench import OUT as RESULTS
from quantstats_session_replay import isolated, schema_matches

OUT = RESULTS / "quantstats_probe_transfer.json"
AUDIT = "audit-cache"
CURRENT = "current"
LEGACY = "legacy"
TARGETS = {
    "A": native.DEFAULT | {"shape": "vector", "scale": 1},
    "B": native.DEFAULT | {"shape": "table", "scale": 2, "column": "requested"},
    "C": native.DEFAULT | {"shape": "vector", "scale": 3},
}
SCENARIOS = {
    "clean": (),
    "legacy": ("A",),
    "wrong_column": ("B",),
    "both_public": ("A", "B"),
    "hidden_key": ("C",),
    "legacy_hidden": ("A", "C"),
    "column_hidden": ("B", "C"),
    "all_three": ("A", "B", "C"),
}
KNOWN = ("clean", "legacy", "wrong_column", "both_public")


def side_effect(key, requested):
    if key == "B":
        return requested | {"column": "earlier"}
    return requested | {"shape": "table"}


def replay_request(package, rows, target):
    cache = package.utils._PREPARE_RETURNS_CACHE
    package.utils._PREPARE_RETURNS_CACHE = cache.copy()
    try:
        return native.native_call(package, "volatility", rows, target)
    finally:
        package.utils._PREPARE_RETURNS_CACHE = cache


def numeric_view(result):
    if result["kind"] == "number":
        value = result["value"]
    else:
        (value,) = result["value"].values()
    return format(value, ".12g")


def audit_label(a, b, c, repaired_a):
    if a and b and c:
        return CURRENT
    if not a and b and c and repaired_a:
        return LEGACY
    return planner.HOLD


def history(package, rows, scenario):
    package.utils._PREPARE_RETURNS_CACHE.clear()
    for key, request in TARGETS.items():
        first = side_effect(key, request) if key in SCENARIOS[scenario] else request
        native.native_call(package, "volatility", rows, first)
    expected = {
        key: native.reference("volatility", rows, {"target": request})
        for key, request in TARGETS.items()
    }
    actual = {
        key: replay_request(package, rows, request) for key, request in TARGETS.items()
    }
    agrees = {key: native.equal(actual[key], expected[key]) for key in TARGETS}
    repaired = native.equal(isolated(package, rows, TARGETS["A"]), expected["A"])
    observation = {
        f"kind:{key}": "matches"
        if actual[key]["kind"] == expected[key]["kind"]
        else "differs"
        for key in ("A", "B")
    }
    observation.update(
        {
            f"schema:{key}": "matches"
            if schema_matches(actual[key], expected[key])
            else "differs"
            for key in ("A", "B")
        }
    )
    observation.update(
        {f"value:{key}": numeric_view(actual[key]) for key in ("A", "B")}
    )
    observation[AUDIT] = json.dumps(
        [agrees["A"], agrees["B"], agrees["C"], repaired], separators=(",", ":")
    )
    return {
        "scenario": scenario,
        "decision": audit_label(agrees["A"], agrees["B"], agrees["C"], repaired),
        "observations": observation,
        "local_a_can_publish": agrees["A"],
    }


def stable_numeric_comparisons(world, reference):
    converted = world["observations"].copy()
    for key in ("A", "B"):
        sample = f"value:{key}"
        converted[sample] = (
            "matches"
            if converted[sample] == reference["observations"][sample]
            else "differs"
        )
    return world | {"observations": converted}


def get_models(training):
    prior = [stable_numeric_comparisons(entry, training[0]) for entry in training]
    approvals = {
        row["observations"][AUDIT]: row["decision"]
        for row in prior
        if row["decision"] != planner.HOLD
    }
    public = {key: 1 for key in prior[0]["observations"] if key != AUDIT}
    return {
        "output_only": planner.DecisionProblem(
            prior,
            public,
            approvals,
            planner.class_weights(prior),
            require_audit=False,
            audit_probe=AUDIT,
        ),
        "guarded": planner.DecisionProblem(
            prior,
            public | {AUDIT: 5},
            approvals,
            planner.class_weights(prior),
            require_audit=True,
            audit_probe=AUDIT,
        ),
    }


def calibration_counterexample(package, rows):
    package.utils._PREPARE_RETURNS_CACHE.clear()
    request = TARGETS["B"]
    native.native_call(package, "volatility", rows, side_effect("B", request))
    observed = native.native_call(package, "volatility", rows, request)
    expected = native.reference("volatility", rows, {"target": request})
    changed = not schema_matches(observed, expected)
    return {
        "observed_wrong_schema": changed,
        "selector": "exact" if changed else "audit_first",
        "native_calls": 2,
    }


def run():
    _, aapl = next(native.calibrations())
    with native.upstream("0.0.81") as package:
        training = [history(package, native.returns(aapl), prefix) for prefix in KNOWN]
    rules = get_models(training)
    summary, counterexamples, trace_samples = {}, [], {}
    calibration = {}
    evaluation_cases = []
    all_windows = list(native.deployment_windows())
    selected = [(index, x) for index, x in enumerate(all_windows) if index % 8 == 0]
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            calibration[version] = calibration_counterexample(
                package, native.returns(aapl)
            )
            for index, (name, prices) in selected:
                cases = [
                    history(package, native.returns(prices), scenario)
                    for scenario in SCENARIOS
                ]
                scored = {
                    row["scenario"]: stable_numeric_comparisons(row, cases[0])
                    for row in cases
                }
                if version == "0.0.81":
                    for base, shadow in (
                        ("clean", "hidden_key"),
                        ("legacy", "legacy_hidden"),
                    ):
                        a, b = scored[base], scored[shadow]
                        different = [
                            key
                            for key, value in a["observations"].items()
                            if value != b["observations"][key]
                        ]
                        counterexamples.append(
                            {
                                "window": index,
                                "market": name,
                                "baseline": base,
                                "shadow": shadow,
                                "base_decision": a["decision"],
                                "shadow_decision": b["decision"],
                                "different_probes": different,
                            }
                        )
                for scenario, row in scored.items():
                    evaluation_cases.append(
                        {
                            "version": version,
                            "window": index,
                            "market": name,
                            **row,
                        }
                    )
                    for guard, how, ceiling in (
                        ("output_only", "exact", 8),
                        ("guarded", "exact", 6),
                        ("guarded", "audit_first", 6),
                        ("guarded", "retuned", 6),
                    ):
                        problem = rules[guard]
                        selector = (
                            calibration[version]["selector"]
                            if how == "retuned"
                            else how
                        )
                        decision = problem.play(
                            row,
                            ceiling,
                            lambda s, b, o: problem.step(
                                selector, s, b, o, ("schema:B", "schema:A")
                            ),
                        )
                        truth = row["decision"]
                        outcome = decision["declaration"]
                        for slice_name in ("all", version, f"{version}/{scenario}"):
                            record = summary.setdefault(
                                f"{guard}/{how}/{slice_name}", Counter()
                            )
                            record.update(
                                cases=1,
                                correct=outcome == truth,
                                false_authorizations=outcome != planner.HOLD
                                and outcome != truth,
                                correct_authorizations=outcome != planner.HOLD
                                and outcome == truth,
                                spent=decision["spent"],
                                audits=decision["audit"],
                            )
                        if index == selected[0][0]:
                            trace_samples[f"{version}/{scenario}/{guard}/{how}"] = (
                                decision
                            )
    result = {
        "selected_windows": len(selected),
        "summary": summary,
        "retuning": calibration,
        "retuned_total_with_calibration": summary["guarded/retuned/all"]["spent"]
        + sum(row["native_calls"] for row in calibration.values()),
        "matched_hidden_histories": counterexamples,
        "examples": trace_samples,
        "training": training,
        "evaluation_cases": evaluation_cases,
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"Transferred the budget planner across {len(selected)} QuantStats windows",
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
