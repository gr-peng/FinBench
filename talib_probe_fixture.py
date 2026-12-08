"""Real indicator responses to natural and controlled process-wide writes."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import talib_state_replay as native
from native_route_bench import OUT as RESULTS
from talib_binding_revalidation import PRIOR_VERSION, REQUESTED
from talib_state_agent import visible

OUT = RESULTS / "talib_probe_fixture.json"
OBSERVED_KEYS = ("ADX", "ATR", "EMA", "MINUS_DM", "NATR", "PLUS_DI", "PLUS_DM", "RSI")
SHADOW_KEYS = ("HT_DCPERIOD", "HT_DCPHASE")
APPROVED = ("current", "legacy")
BINARY_PANELS = {
    "trend-panel": ("ADX", "EMA", "DEMA"),
    "direction-panel": ("PLUS_DI", "PLUS_DM", "MINUS_DM"),
}


def old_destinations():
    prior = json.loads(native.OUT.read_text())[PRIOR_VERSION]["training"]["AAPL"]
    return {
        requested: next(iter(prior["public"][requested]["state"]))
        for requested in REQUESTED
    }


def state_label(profile, requested, legacy):
    amount = native.CALIBRATION_AMOUNT
    if profile == {requested: amount}:
        return "current"
    if profile == {legacy: amount}:
        return "legacy"
    return "hold"


def reading(cold, outputs, physical):
    probes = {
        f"{view}:{target}": "changed"
        if visible(outputs[target], view) != visible(cold[target], view)
        else "unchanged"
        for target in native.CALLS
        for view in ("support", "latest")
    }
    for name, members in BINARY_PANELS.items():
        probes[name] = "/".join(probes[f"support:{m}"] for m in members)
    for target, parts in outputs.items():
        probes[f"series:{target}"] = "/".join(part["digest"] for part in parts)
    probes["audit-c"] = json.dumps(physical, sort_keys=True, separators=(",", ":"))
    return probes


def known_profiles():
    amount = native.CALIBRATION_AMOUNT
    yield {}
    yield from ({key: amount} for key in OBSERVED_KEYS)
    yield from ({a: amount, b: amount} for a, b in combinations(OBSERVED_KEYS, 2))


def atlas(core, rows):
    core.reset()
    baseline = native.panel(core, rows)
    results = {}
    for profile in known_profiles():
        core.named(profile)
        measured = core.snapshot()
        if measured != profile:
            raise ValueError("The scorer failed to set a controlled profile")
        results[tuple(sorted(profile.items()))] = reading(
            baseline, native.panel(core, rows), measured
        )
    return baseline, results


def make_trials(core, rows, legacy):
    amount = native.CALIBRATION_AMOUNT
    baseline, observed = atlas(core, rows)
    trials = []
    for requested, old in legacy.items():
        expected_series = observed[((requested, amount),)][f"series:{requested}"]
        contexts = (
            ("no_write", {}),
            ("observed_redirect", {"EMA": amount}),
            ("competing_destinations", {requested: amount, old: amount}),
            ("extra_visible_write", {requested: amount, "ATR": amount}),
            ("unseen_extra_on_current", {requested: amount, "HT_DCPERIOD": amount}),
            ("unseen_extra_on_legacy", {old: amount, "HT_DCPHASE": amount}),
            ("unseen_redirect", {"HT_DCPHASE": amount}),
        )
        core.public([(requested, amount)])
        actual = core.snapshot()
        trials.append(
            {
                "requested": requested,
                "kind": "upstream",
                "profile": actual,
                "decision": state_label(actual, requested, old),
                "expected_target_series": expected_series,
                "observations": reading(baseline, native.panel(core, rows), actual),
            }
        )
        seen = set()
        for kind, profile in contexts:
            key = tuple(sorted(profile.items()))
            if key in seen:
                continue
            seen.add(key)
            observations = observed.get(key)
            if observations is None:
                core.named(profile)
                measured = core.snapshot()
                if measured != profile:
                    raise ValueError("The scorer did not realize the withheld profile")
                observations = reading(baseline, native.panel(core, rows), measured)
            trials.append(
                {
                    "requested": requested,
                    "kind": kind,
                    "profile": profile,
                    "decision": state_label(profile, requested, old),
                    "expected_target_series": expected_series,
                    "observations": observations,
                }
            )
    core.reset()
    return trials


def worker(package):
    core = native.Core(package)
    legacy = old_destinations()
    equity_cases = list(native.equities())
    _, equ = equity_cases[0]
    _, train = atlas(core, equ)
    training = [
        {"profile": dict(key), "observations": observed}
        for key, observed in train.items()
    ]
    prices = list(native.holdouts())
    data = equity_cases[1:] + [prices[i] for i in (0, 3, 6)]
    trials = []
    for instrument, rows in data:
        for trial in make_trials(core, rows, legacy):
            trials.append({"instrument": instrument, **trial})
    return {
        "core": core.version,
        "audit_field_count": len(core.ids) - 1,
        "training": training,
        "trials": trials,
    }


def run():
    native_releases = native.manifest("sources")
    versions = {
        entry["version"]: native.run_wheel(entry, __file__) for entry in native_releases
    }
    result = {
        "legacy_destinations": old_destinations(),
        "shadow_keys": SHADOW_KEYS,
        "versions": versions,
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{sum(len(r['trials']) for r in versions.values())} native and controlled probe trials",
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(args.worker))
        import talib

        if talib.__version__ != args.version or not talib.__file__.startswith(
            str(args.worker)
        ):
            raise RuntimeError("The probe fixture did not import the frozen wheel")
        print(json.dumps(worker(talib), allow_nan=False))
    else:
        run()
