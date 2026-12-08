"""Execute scoped capability receipts against pinned QuantStats releases."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import cycle
import json
from math import isfinite
from statistics import median
from time import perf_counter_ns

import quantstats_replay as native
from finch_drift_renewal import r
from finch_financial_loss_experiment import save, load


REPORT = native.RESULTS / "quantstats_native_decision_receipts.json"
TRACES = native.RESULTS / "quantstats_native_decision_receipt_traces.json"
TIMING = native.RESULTS / "quantstats_native_decision_receipt_timing.json"
DEV_VERSION = native.VERSIONS[0]
FAMILIES = ("levels", "missing", "vol_cold", "vol_shape", "vol_column", "subunit")
MODES = ("raw", "raw_projected", "verdict", "witness")
KEY = b"quantstats-native-decision-receipt-local-fixture"
BUNDLES = (
    ("levels", "missing", "vol_cold", "vol_shape"),
    ("levels", "vol_shape", "vol_column", "subunit"),
    ("levels", "missing", "vol_column"),
    ("vol_cold", "levels"),
    ("vol_cold", "subunit", "missing", "vol_column"),
)
SCHEDULES = {
    "upgrade": ((0, native.VERSIONS[0]), (1, native.VERSIONS[1]), (2, native.VERSIONS[2])),
    "rollback": ((0, native.VERSIONS[2]), (1, native.VERSIONS[0]), (2, native.VERSIONS[2])),
    "stable_legacy": tuple(enumerate((native.VERSIONS[0],) * 3)),
    "stable_current": tuple(enumerate((native.VERSIONS[2],) * 3)),
}


@dataclass(frozen=True)
class Check:
    metric: str
    rows: tuple
    request: dict

    @property
    def effort(self):
        return 1 + len(self.request["before"])


def checks(levels):
    levels = tuple(levels)
    returns = tuple(native.returns(levels))

    def item(metric, rows, target=None, before=()):
        return Check(metric, rows, dict(target=native.DEFAULT | (target or {}),
                                        before=[native.DEFAULT | change for change in before]))

    return {
        "levels": item("drawdown", levels),
        "missing": item("drawdown", levels, {"omit": [len(levels) // 2]}),
        "vol_cold": item("volatility", returns),
        "vol_shape": item("volatility", returns, before=({"shape": "table"},)),
        "vol_column": item("volatility", returns, {"shape": "table", "column": "requested"},
                           ({"shape": "table", "column": "previous"},)),
        "subunit": item("drawdown", levels, {"scale": .55 / max(value for _, value in levels)}),
    }


def evaluate(package, check):
    reference = native.reference(check.metric, check.rows, check.request)
    value = native.replay(package, check.metric, check.rows, check.request)
    return native.equal(reference, value), value


def test_value(check, outcome):
    return dict(ok=outcome[0], value=outcome[1], native_calls=check.effort)


def issued(namespace, view, source, required, order, mode, read):
    """Compute and sign one evidence product against public invoice requirements."""
    if (len(required) != len(set(required)) or not required or set(order) != set(required)
            or len(order) != len(required) or mode not in MODES or type(view) is not int or view < 0):
        raise ValueError("The query must order each required check exactly once")
    answers, first_failure, calls = {}, None, 0
    for name in order:
        row = read(name)
        calls += row["native_calls"]
        answers[name] = row
        if not row["ok"] and first_failure is None:
            first_failure = name
            if mode in ("verdict", "witness"):
                break
    verdict = first_failure is None
    if mode == "raw":
        payload = {name: {"ok": value["ok"], "value": value["value"]} for name, value in answers.items()}
    elif mode == "witness":
        payload = {"accepted": verdict, "first_failure": first_failure}
    else:
        payload = verdict
    body = ("quantstats-decision-receipt/v1", namespace, view, source, required, order, mode, payload)
    return (body, r.sign(KEY, body)), calls


def consumed(ticket, namespace, view, source, required, order, mode):
    try:
        body, tag = ticket
        kind, scope, position, commitment, checks, schedule, shape, result = body
        receipt = (kind, scope, position, commitment, tuple(checks), tuple(schedule), shape, result), tag
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid decision receipt envelope") from error
    payload, = r.verify(KEY, receipt, "quantstats-decision-receipt/v1", namespace, view, source,
                        required, order, mode)
    if mode == "raw":
        if set(payload) != set(required) or any(type(row["ok"]) is not bool for row in payload.values()):
            raise ValueError("The receipt must report each required check")
        evidence = tuple((name, payload[name]["ok"]) for name in order)
        return all(good for _, good in evidence), evidence
    if mode == "witness":
        verdict, failure = payload["accepted"], payload["first_failure"]
        if type(verdict) is not bool or (failure is not None if verdict else failure not in order):
            raise ValueError("A rejection must identify its first failing check")
        through = len(order) if verdict else order.index(failure) + 1
        return verdict, tuple((name, name != failure) for name in order[:through])
    if mode in ("verdict", "raw_projected") and type(payload) is bool:
        evidence = tuple((name, payload) for name in order) if payload or len(order) == 1 else ()
        return payload, evidence
    raise ValueError("Invalid decision receipt")


def scoped_object(label, levels):
    return r.commitment((label, levels))


def finite(value):
    return isinstance(value, dict) and (isfinite(value["value"]) if value["kind"] == "number"
                                        else all(isfinite(x) for x in value["value"].values()))


def datasets():
    dev = [(f"equity/{key}", tuple(rows)) for key, rows in native.calibrations()]
    grouped = defaultdict(list)
    for key, rows in native.deployment_windows():
        grouped[key].append((f"fx/{key}/{rows[0][0]}", tuple(rows)))
    return dev, dict(grouped)


def captured(tasks):
    atlas = {}
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            versioned = {}
            for label, levels in tasks:
                versioned[label] = {name: test_value(check, evaluate(package, check))
                                    for name, check in checks(levels).items()}
                if any(not finite(result["value"]) for result in versioned[label].values()):
                    raise ValueError("Nonfinite financial metrics need an explicit typed contract")
            atlas[version] = versioned
    return atlas


class Ranking:
    """A controller can learn only from the evidence actually released to it."""

    def __init__(self, prior, effort, strategy):
        self.effort, self.strategy = effort, strategy
        self.prior = {name: tuple(results) for name, results in prior.items()}
        self.recent = {name: deque(values, maxlen=8) for name, values in prior.items()}

    def order(self, required, index):
        if self.strategy == "fixed":
            return required
        memory = self.prior if self.strategy == "history" else self.recent
        ranking = sorted(required, key=lambda n: -(len(memory[n]) + 1 - sum(memory[n])) /
                         ((len(memory[n]) + 2) * self.effort[n]))
        if self.strategy == "explore" and index % 7 == 0:
            probe = required[(index // 7) % len(required)]
            ranking.remove(probe)
            ranking.insert(0, probe)
        return tuple(ranking)

    def update(self, evidence):
        if self.strategy not in ("fixed", "history"):
            for name, value in evidence:
                self.recent[name].append(value)


def study(atlas, dev, groups):
    prereq = {name: [atlas[DEV_VERSION][case][name]["ok"] for case, _ in dev] for name in FAMILIES}
    effort = {name: checks(dev[0][1])[name].effort for name in FAMILIES}
    methods = {
        "raw": ("fixed", "raw"),
        "raw_projected": ("fixed", "raw_projected"),
        "verdict_fixed": ("fixed", "verdict"),
        "verdict_adapt": ("decay", "verdict"),
        "witness_history": ("history", "witness"),
        "witness_adapt": ("decay", "witness"),
        "witness_explore": ("explore", "witness"),
        "oracle": ("fixed", "witness"),
    }
    full, traces, by_phase = {}, {}, {}
    scopes = {label: scoped_object(label, levels) for cases in groups.values() for label, levels in cases}
    for schedule, phases in SCHEDULES.items():
        totals = {label: Counter() for label in methods}
        by_phase[schedule] = {str(phase): {label: Counter() for label in methods} for phase, _ in phases}
        for name, cases in groups.items():
            learners = {label: Ranking(prereq, effort, mode[0]) for label, mode in methods.items()}
            for index, (case, _) in enumerate(cases):
                phase = min(2, 3 * index // len(cases))
                version = phases[phase][1]
                required = BUNDLES[index % len(BUNDLES)]
                truth = atlas[version][case]
                expected = all(truth[f]["ok"] for f in required)
                namespace = schedule + "/" + name
                for label, (_, mode) in methods.items():
                    learner = learners[label]
                    if label == "oracle":
                        order = tuple(sorted(required, key=lambda f: (truth[f]["ok"], effort[f])))
                    else:
                        order = learner.order(required, index)
                    receipt, cost = issued(namespace, index, scopes[case], required, order, mode, truth.__getitem__)
                    verdict, evidence = consumed(receipt, namespace, index, scopes[case], required, order, mode)
                    if expected != verdict or any(truth[f]["ok"] != status for f, status in evidence):
                        raise ValueError("Short circuit changed the executable eligibility semantics")
                    learner.update(evidence)
                    counters = dict(cases=1, accepted=verdict, rejected=not verdict, native_calls=cost,
                                    exposed_checks=len(evidence), bytes=len(r.encoding(receipt)))
                    totals[label].update(counters)
                    by_phase[schedule][str(phase)][label].update(counters)
                    if index < 4 and name == next(iter(groups)):
                        traces[f"{schedule}/{index}/{label}"] = dict(order=order, receipt=receipt,
                                                                     native_calls=cost, disclosed=evidence)
        full[schedule] = totals
    fact_counts = {version: {family: Counter("pass" if row[family]["ok"] else "fail"
                                             for row in results.values())
                             for family in FAMILIES} for version, results in atlas.items()}
    return dict(calibration=prereq, historical_release=DEV_VERSION, cohort={k: len(v) for k, v in groups.items()},
                schedules=SCHEDULES, methods=methods, native_observed=fact_counts, totals=full, by_phase=by_phase,
                atlas_sha256=r.commitment(atlas)), traces


def timed(atlas, groups, rounds):
    names = ("raw", "raw_projected", "verdict", "witness")
    metrics = {mode: [] for mode in names}
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            case_rows = [pair for items in groups.values() for pair in items[:4]]
            orders = cycle(BUNDLES)
            for index, ((case, levels), required) in enumerate(zip(case_rows * rounds, orders)):
                trained = {name: atlas[version][case][name] for name in required}
                functions = checks(levels)
                scope = scoped_object(case, levels)
                truth = all(trained[name]["ok"] for name in required)

                def reader(name):
                    check = functions[name]
                    return test_value(check, evaluate(package, check))

                for shift in range(len(names)):
                    mode = names[(index + shift) % len(names)]
                    t0 = perf_counter_ns()
                    receipt, calls = issued("timing", index, scope, required, required, mode, reader)
                    raw = r.encoding(receipt)
                    verdict, _ = consumed(json.loads(raw), "timing", index, scope, required, required, mode)
                    ns = perf_counter_ns() - t0
                    if verdict != truth:
                        raise ValueError("A live measurement disagrees with the native atlas")
                    metrics[mode].append(dict(case=case, version=version, position=shift, elapsed_ns=ns,
                                              bytes=len(raw), calls=calls, agreed=verdict))
    summary = {name: dict(observations=len(rows), median_ms=median(row["elapsed_ns"] for row in rows) / 1e6,
                          total_calls=sum(row["calls"] for row in rows), median_bytes=median(row["bytes"] for row in rows))
               for name, rows in metrics.items()}
    return dict(summary=summary, measurements=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--record", action="store_true")
    action.add_argument("--timing", nargs="?", const=3, type=int)
    action.add_argument("--record-timing", nargs="?", const=2, type=int)
    args = parser.parse_args()
    rounds = args.timing if args.record_timing is None else args.record_timing
    dev, groups = datasets()
    if rounds is not None and rounds < 1:
        parser.error("Provide a positive number of timing rounds")
    atlas = captured(dev + [pair for group in groups.values() for pair in group])
    if rounds is not None:
        result = timed(atlas, groups, rounds)
        if args.record_timing is not None:
            save(TIMING, result)
        print(json.dumps(result["summary"]))
    else:
        result, traces = json.loads(r.encoding(study(atlas, dev, groups)))
        if args.record:
            save(REPORT, result)
            save(TRACES, traces)
        elif result != load(REPORT) or traces != load(TRACES):
            raise ValueError("The native QuantStats receipt study changed")
        for case, values in result["totals"].items():
            print(case, {mode: (row["native_calls"], row["bytes"]) for mode, row in values.items()})


if __name__ == "__main__":
    main()
