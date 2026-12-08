"""Audit process-wide TA-Lib settings through paired public indicator calls."""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import re
import subprocess
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from zipfile import ZipFile

import numpy as np

import tradingagents_replay as market
from benchmark import ROOT
from native_route_bench import OUT as RESULTS

SOURCE = ROOT / "data" / "talib"
OUT = RESULTS / "talib_state_replay.json"
SETTERS = (
    "ADX",
    "ATR",
    "EMA",
    "IMI",
    "KAMA",
    "MFI",
    "MINUS_DI",
    "MINUS_DM",
    "NATR",
    "PLUS_DI",
    "PLUS_DM",
    "RSI",
    "STOCHRSI",
    "T3",
)
TASK_SETTINGS = ("ADX", "ATR", "EMA", "MINUS_DM", "NATR", "PLUS_DM", "RSI")
DIAGNOSIS_SETTINGS = ("RSI", "PLUS_DM", "NATR", "EMA")
PRICE = ("Close",)
MOVEMENT = ("High", "Low")
BARS = ("High", "Low", "Close")
CALLS = {
    "SMA": ("SMA", PRICE, {"timeperiod": 5}),
    "EMA": ("EMA", PRICE, {"timeperiod": 5}),
    "DEMA": ("DEMA", PRICE, {"timeperiod": 4}),
    "MA/sma": ("MA", PRICE, {"timeperiod": 5, "matype": 0}),
    "MA/ema": ("MA", PRICE, {"timeperiod": 5, "matype": 1}),
    "BBANDS/sma": ("BBANDS", PRICE, {"timeperiod": 5, "matype": 0}),
    "BBANDS/ema": ("BBANDS", PRICE, {"timeperiod": 5, "matype": 1}),
    "MACD": ("MACD", PRICE, {"fastperiod": 3, "slowperiod": 6, "signalperiod": 2}),
    "RSI": ("RSI", PRICE, {"timeperiod": 5}),
    "STOCHRSI": (
        "STOCHRSI",
        PRICE,
        {"timeperiod": 5, "fastk_period": 3, "fastd_period": 2},
    ),
    "PLUS_DM": ("PLUS_DM", MOVEMENT, {"timeperiod": 5}),
    "MINUS_DM": ("MINUS_DM", MOVEMENT, {"timeperiod": 5}),
    "PLUS_DI": ("PLUS_DI", BARS, {"timeperiod": 5}),
    "MINUS_DI": ("MINUS_DI", BARS, {"timeperiod": 5}),
    "ADX": ("ADX", BARS, {"timeperiod": 5}),
    "ATR": ("ATR", BARS, {"timeperiod": 5}),
    "NATR": ("NATR", BARS, {"timeperiod": 5}),
    "KAMA": ("KAMA", PRICE, {"timeperiod": 5}),
    "CMO": ("CMO", PRICE, {"timeperiod": 5}),
}
CALIBRATION_AMOUNT = 3


def manifest(name):
    return json.loads((SOURCE / f"{name}.json").read_text())


def verified(item):
    original = SOURCE / item["file"]
    data = original.read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"TA-Lib replay source changed: {original.name}")
    return data


def enum_ids(header):
    numbered = re.findall(r"TA_FUNC_UNST_(\w+)\s*=\s*(\d+)", header)
    if numbered:
        ids = {name: int(value) for name, value in numbered}
    else:
        names = re.findall(r"ENUM_DEFINE\(\s*TA_FUNC_UNST_(\w+)\s*,", header)
        ids = {name: i for i, name in enumerate(names) if name != "NONE"}
    if any(id_name not in ids for id_name in (*TASK_SETTINGS, "ALL")):
        raise ValueError("Could not read the versioned TA_FuncUnstId definition")
    return ids


class Core:
    """A scorer-side reader and writer against the C library embedded in the wheel."""

    def __init__(self, package):
        self.package = package
        self.lock = RLock()
        self.version = package.__ta_version__.decode().split()[0]
        item = next(
            entry for entry in manifest("headers") if entry["version"] == self.version
        )
        self.ids = enum_ids(verified(item).decode())
        library = ctypes.CDLL(package._ta_lib.__file__)
        self.set = library.TA_SetUnstablePeriod
        self.set.argtypes = (ctypes.c_int, ctypes.c_uint)
        self.set.restype = ctypes.c_int
        self.get = library.TA_GetUnstablePeriod
        self.get.argtypes = (ctypes.c_int,)
        self.get.restype = ctypes.c_uint
        self.reset()

    def write(self, name, amount):
        if self.set(self.ids[name], amount) != 0:
            raise ValueError(f"The native core refused {name}={amount}")

    def reset(self):
        self.write("ALL", 0)

    def snapshot(self):
        return {
            name: value
            for name, index in self.ids.items()
            if name != "ALL" and (value := self.get(index))
        }

    def named(self, profile):
        self.reset()
        for key, amount in sorted(profile.items()):
            self.write(key, amount)

    def public(self, actions):
        self.reset()
        for key, amount in actions:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                self.package.set_unstable_period(key, amount)

    def read_public(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return self.package.get_unstable_period(name)

    @contextmanager
    def restore_after(self, keys, profile):
        """Scope one managed call to named C settings and restore its resident state."""
        with self.lock:
            changed = []
            try:
                for name in keys:
                    previous = self.get(self.ids[name])
                    requested = profile.get(name, 0)
                    if previous != requested:
                        changed.append((name, previous))
                        self.write(name, requested)
                yield len(changed)
            finally:
                for name, previous in reversed(changed):
                    self.write(name, previous)


def calculate(core, target, rows):
    name, fields, args = CALLS[target]
    output = getattr(core.package, name)(*(rows[key] for key in fields), **args)
    return output if isinstance(output, tuple) else (output,)


def signature(series):
    result = []
    for output in series:
        finite = np.flatnonzero(np.isfinite(output))
        result.append(
            {
                "first": int(finite[0]) if len(finite) else None,
                "count": len(finite),
                "latest": float(output[finite[-1]]) if len(finite) else None,
                "digest": hashlib.sha256(output.astype("<f8").tobytes()).hexdigest(),
            }
        )
    return result


def panel(core, rows):
    return {key: signature(calculate(core, key, rows)) for key in CALLS}


def equities():
    market.verify_sources()
    for symbol in ("AAPL", "MSFT", "SPY"):
        prices = market.chart(symbol).dropna(subset=BARS)
        yield (
            symbol,
            {column: prices[column].to_numpy(dtype=np.float64) for column in BARS},
        )


def holdouts():
    groups = {}
    for entry in manifest("prices"):
        with ZipFile(io.BytesIO(verified(entry))) as archive:
            inner = Path(entry["file"]).with_suffix(".csv").name
            data = list(csv.reader(io.StringIO(archive.read(inner).decode())))
        groups.setdefault(entry["symbol"], []).extend(data)
    for symbol, raw in groups.items():
        times = [int(row[0]) for row in raw]
        if any(right - left != 86_400_000 for left, right in zip(times, times[1:])):
            raise ValueError(f"The archived daily bars are not contiguous for {symbol}")
        for offset in (0, 36, 72):
            chunk = raw[offset : offset + 48]
            if len(chunk) != 48:
                raise ValueError(f"Missing held-out bars for {symbol}")
            series = {
                field: np.array([float(row[i]) for row in chunk])
                for field, i in (("High", 2), ("Low", 3), ("Close", 4))
            }
            if not (
                np.all(np.isfinite(series["Close"]))
                and np.all(series["Low"] <= series["Close"])
                and np.all(series["Close"] <= series["High"])
            ):
                raise ValueError(f"Invalid price path for {symbol}")
            yield f"{symbol}:{chunk[0][0]}", series


def calibrate(core, rows):
    core.reset()
    cold = panel(core, rows)
    canonical = {}
    public = {}
    for name in SETTERS:
        if name in core.ids:
            core.named({name: CALIBRATION_AMOUNT})
            canonical[name] = panel(core, rows)
        try:
            core.public([(name, CALIBRATION_AMOUNT)])
        except KeyError:
            continue
        public[name] = {
            "getter": core.read_public(name),
            "state": core.snapshot(),
            "results": panel(core, rows),
        }
    for name in ("EMA", "RSI", "PLUS_DM", "NATR", "MINUS_DM"):
        expected = cold[name][0]["first"] + CALIBRATION_AMOUNT
        if canonical[name][name][0]["first"] != expected:
            raise ValueError(
                f"The C configuration did not delay its named indicator: {name}"
            )
    action_for = {}
    for name, expected in canonical.items():
        if expected == cold:
            continue
        candidates = [
            s
            for s, info in public.items()
            if info["results"] == expected
            and info["state"] == {name: CALIBRATION_AMOUNT}
        ]
        if len(candidates) == 1:
            action_for[name] = candidates[0]
    scope = {
        target: sorted(
            name for name in TASK_SETTINGS if canonical[name][target] != cold[target]
        )
        for target in CALLS
    }
    latest_scope = {
        target: [
            name
            for name in TASK_SETTINGS
            if [component["latest"] for component in canonical[name][target]]
            != [component["latest"] for component in cold[target]]
        ]
        for target in CALLS
    }
    return {
        "cold": cold,
        "canonical": canonical,
        "public": public,
        "action_for": action_for,
        "scope": scope,
        "latest_scope": latest_scope,
    }


def profiles():
    yield {}
    for index, name in enumerate(TASK_SETTINGS):
        yield {name: 5 + index % 3}
    for index, (a, b) in enumerate(combinations(TASK_SETTINGS, 2)):
        yield {a: 4 + index % 3, b: 7 + index % 2}


def apply_public(core, profile, binding):
    core.public([(binding.get(name, name), profile[name]) for name in sorted(profile)])


def check_paths(core, data, binding, scope):
    totals = Counter(
        cases=0,
        raw_correct=0,
        bound_correct=0,
        scoped_correct=0,
        raw_state_correct=0,
        bound_state_correct=0,
        getter_accepted=0,
        getter_accepted_wrong_state=0,
        profiles=0,
        full_reuses=0,
        scoped_reuses=0,
        false_scoped_reuses=0,
    )
    for _, rows in data:
        full_cache = {}
        scoped_cache = {}
        sequence = tuple(profiles())
        for profile in (*sequence, *reversed(sequence)):
            core.named(profile)
            expected = panel(core, rows)
            apply_public(core, profile, {})
            raw_state = core.snapshot()
            getter_ok = all(
                core.read_public(name) == amount for name, amount in profile.items()
            )
            raw = panel(core, rows)
            apply_public(core, profile, binding)
            actual_state = core.snapshot()
            repaired = panel(core, rows)
            totals.update(
                profiles=1,
                getter_accepted=getter_ok,
                getter_accepted_wrong_state=getter_ok and raw_state != profile,
                raw_state_correct=raw_state == profile,
                bound_state_correct=actual_state == profile,
            )
            for target in CALLS:
                key = target, tuple(sorted(profile.items()))
                full_reuse = key in full_cache
                full_cache.setdefault(key, repaired[target])
                projection = {
                    name: profile[name] for name in scope[target] if name in profile
                }
                scoped_key = target, tuple(projection.items())
                reuse = scoped_key in scoped_cache
                if not reuse:
                    apply_public(core, projection, binding)
                    scoped_cache[scoped_key] = signature(calculate(core, target, rows))
                delivered = scoped_cache[scoped_key]
                correct = delivered == expected[target]
                totals.update(
                    cases=1,
                    raw_correct=raw[target] == expected[target],
                    bound_correct=repaired[target] == expected[target],
                    scoped_correct=correct,
                    full_reuses=full_reuse,
                    scoped_reuses=reuse,
                    false_scoped_reuses=reuse and not correct,
                )
    return dict(totals)


def audit_single_replacements(core, data, all_setters):
    """Run candidate setter replacements on unseen bars and two unseen amounts."""
    table = {
        requested: {
            setter: Counter(cases=0, correct=0, states=0, state_correct=0)
            for setter in all_setters
        }
        for requested in DIAGNOSIS_SETTINGS
    }
    for _, rows in data:
        for amount in (5, 9):
            candidates = {}
            for setter in all_setters:
                core.public([(setter, amount)])
                candidates[setter] = core.snapshot(), panel(core, rows)
            for requested in DIAGNOSIS_SETTINGS:
                desired = {requested: amount}
                core.named(desired)
                expected = panel(core, rows)
                for setter, (state, delivered) in candidates.items():
                    table[requested][setter].update(
                        cases=len(CALLS),
                        correct=sum(
                            delivered[target] == expected[target] for target in CALLS
                        ),
                        states=1,
                        state_correct=state == desired,
                    )
    return table


def state_transactions(core, data, scope):
    scenarios = (
        ({"EMA": 2, "RSI": 7}, {"PLUS_DM": 4}),
        ({"EMA": 8, "NATR": 6}, {"EMA": 3}),
        ({"ADX": 5, "PLUS_DM": 2}, {"RSI": 9, "EMA": 4}),
        ({"NATR": 9}, {"ATR": 6, "PLUS_DM": 5}),
    )
    methods = {
        "whole_profile": {target: TASK_SETTINGS for target in CALLS},
        "learned": scope,
        "name_only": {
            target: (target,) if target in TASK_SETTINGS else () for target in CALLS
        },
    }
    scores = {
        name: Counter(calls=0, correct=0, restored=0, reads=0, writes=0)
        for name in methods
    }
    for _, rows in data:
        for ambient, desired in scenarios:
            core.named(desired)
            expected = panel(core, rows)
            for mode, policy in methods.items():
                core.named(ambient)
                for target, keys in policy.items():
                    with core.restore_after(keys, desired) as changed:
                        result = signature(calculate(core, target, rows))
                    scores[mode].update(
                        calls=1,
                        correct=result == expected[target],
                        restored=core.snapshot() == ambient,
                        reads=len(keys),
                        writes=2 * changed,
                    )
    ambient, desired = scenarios[0]
    core.named(ambient)
    try:
        with core.restore_after(scope["EMA"], desired):
            raise ArithmeticError("Injected failure while reading an indicator")
    except ArithmeticError:
        fault_restored = core.snapshot() == ambient
    return {"policies": scores, "failure_restored": fault_restored}


def native_worker(package, prior):
    core = Core(package)
    training = {name: calibrate(core, rows) for name, rows in equities()}
    hidden = list(holdouts())
    policies = {}
    for name, session in training.items():
        bound, scope = session["action_for"], session["scope"]
        inherited = prior.get(name, bound)
        scopes = {
            "full_output": scope,
            "latest_only": session["latest_scope"],
            "name_only": {
                target: [target] if target in TASK_SETTINGS else [] for target in CALLS
            },
            "function_family": {
                target: sorted(
                    {
                        setting
                        for sibling in CALLS
                        if sibling.split("/")[0] == target.split("/")[0]
                        for setting in scope[sibling]
                    }
                )
                for target in CALLS
            },
        }
        policies[name] = {
            method: check_paths(core, hidden, bound, projection)
            for method, projection in scopes.items()
        }
        policies[name]["inherited_binding"] = check_paths(
            core, hidden, inherited, scope
        )
    core.reset()
    return {
        "core": core.version,
        "training": training,
        "holdout_windows": [name for name, _ in hidden],
        "deployment": policies,
        "candidate_replacements": audit_single_replacements(
            core, hidden, sorted(next(iter(training.values()))["public"])
        ),
        "state_transactions": state_transactions(
            core, hidden, next(iter(training.values()))["scope"]
        ),
    }


def run_wheel(item, script, options=()):
    wheel = verified(item)
    with TemporaryDirectory(prefix=f"talib-{item['version']}-") as extract:
        with ZipFile(io.BytesIO(wheel)) as archive:
            archive.extractall(extract)
        result = subprocess.run(
            [
                sys.executable,
                str(Path(script).resolve()),
                "--worker",
                extract,
                "--version",
                item["version"],
                *options,
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
    return json.loads(result.stdout)


def run():
    output = {}
    prior = {}
    for item in manifest("sources"):
        output[item["version"]] = run_wheel(
            item, __file__, ("--prior", json.dumps(prior, sort_keys=True))
        )
        prior = {
            symbol: record["action_for"]
            for symbol, record in output[item["version"]]["training"].items()
        }
    OUT.write_text(json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"Replayed TA-Lib versions: {', '.join(output)}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--prior", default="{}")
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(args.worker))
        import talib

        if talib.__version__ != args.version or not talib.__file__.startswith(
            str(args.worker)
        ):
            raise RuntimeError("The worker did not import the frozen wheel")
        print(json.dumps(native_worker(talib, json.loads(args.prior)), allow_nan=False))
    else:
        run()
