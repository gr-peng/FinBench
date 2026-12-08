"""Cross-tool replication of scoped receipts across a transient native state change."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
from threading import Event, Thread

import native_dependency_contracts as study
import talib_state_replay as native


OUT = study.receipts.REPORT.with_name("native_talib_concurrent_receipts.json")
TABLE = ("SMA", "EMA", "MACD", "RSI", "ATR", "NATR", "STOCHRSI")
TIMEOUT = 10


class Clock:
    def __init__(self, core):
        self.core = core
        self.position = 0
        self.by_register = dict.fromkeys(native.TASK_SETTINGS, 0)

    def write(self, register, amount, *, visible=True):
        with self.core.lock:
            self.core.write(register, amount)
            if visible:
                self.position += 1
                self.by_register[register] += 1

    def receipt(self, scope, when, dependencies):
        with self.core.lock:
            body = (
                "talib-check-interval/v1", scope, when, self.core.snapshot(), self.position,
                tuple((k, self.by_register[k]) for k in dependencies),
            )
            return body, study.receipts.r.sign(study.receipts.KEY, body)


def deliver(core, rows, indicator, scope, selected, dependencies, scenario):
    core.reset()
    expected = native.signature(native.calculate(core, indicator, rows))
    if selected is None:
        raise ValueError("An interleaving needs a declared native register")
    clock = Clock(core)
    present = Event()
    restore = Event()
    failures = []
    omit_write_receipts = scenario == "declared_gap"

    def change():
        try:
            clock.write(selected, native.CALIBRATION_AMOUNT, visible=not omit_write_receipts)
            present.set()
            if not restore.wait(TIMEOUT):
                raise RuntimeError("The native read did not finish during its scheduled interval")
            clock.write(selected, 0, visible=not omit_write_receipts)
        except BaseException as error:
            failures.append(error)
            present.set()

    left = clock.receipt(scope, "before", dependencies)
    worker = Thread(target=change, name="talib-register-writer", daemon=True)
    worker.start()
    try:
        if not present.wait(TIMEOUT) or failures:
            raise RuntimeError("The native register update did not finish") from (failures[0] if failures else None)
        with core.lock:
            result = native.signature(native.calculate(core, indicator, rows))
    finally:
        restore.set()
        worker.join(TIMEOUT)
    if worker.is_alive() or failures:
        raise RuntimeError("The native register restoration did not finish") from (failures[0] if failures else None)
    right = clock.receipt(scope, "after", dependencies)
    before, g0, p0 = study.receipts.r.verify(study.receipts.KEY, left, "talib-check-interval/v1", scope, "before")
    after, g1, p1 = study.receipts.r.verify(study.receipts.KEY, right, "talib-check-interval/v1", scope, "after")

    role = study.receipts.r.commitment((selected, scenario))
    body = "talib-mutation-coverage/v1", scope, role, not omit_write_receipts
    proof = body, study.receipts.r.sign(study.receipts.KEY, body)
    complete, = study.receipts.r.verify(study.receipts.KEY, proof, *body[:-1])
    okay = {"endpoints": before == after, "global_revision": g0 == g1, "dependency_revision": p0 == p1,
            "declared_gap_global": complete and g0 == g1, "declared_gap_guard": complete and p0 == p1}
    outcomes = {}
    for method, accepted in okay.items():
        if accepted:
            out = result
        else:
            with core.restore_after(dependencies, before):
                out = native.signature(native.calculate(core, indicator, rows))
        outcomes[method] = dict(retries=int(not accepted), wrong=int(out != expected),
                                unnecessary_retries=int(not accepted and result == expected))
    return outcomes, dict(ordered_writer=(selected, scenario), native_checks_unchanged=result == expected, before=left, after=right,
                          coverage=proof)


def worker(package):
    core = native.Core(package)
    calibration, *equities = list(native.equities())
    historical = native.calibrate(core, calibration[1])["scope"]
    sources = (*equities, *native.holdouts())
    totals, cases, examples = {}, {}, {}
    for (key, rows), indicator in product(sources, TABLE):
        deps = tuple(historical[indicator])
        unrelated = next(k for k in native.TASK_SETTINGS if k not in deps)
        interventions = {"unrelated": unrelated}
        if deps:
            interventions.update(relevant=deps[0], declared_gap=deps[0])
        for scenario, selected in interventions.items():
            scope = study.receipts.r.commitment((package.__version__, key, indicator, scenario))
            outcomes, example = deliver(core, rows, indicator, scope, selected, deps, scenario)
            for mode, metrics in outcomes.items():
                totals.setdefault(mode, Counter()).update(attempts=1, **metrics)
                cases.setdefault(f"{scenario}/{mode}", Counter()).update(attempts=1, **metrics)
            if not example["native_checks_unchanged"] and scenario not in examples:
                examples[scenario] = dict(source=key, indicator=indicator, dependencies=deps, **example)
    if totals["declared_gap_guard"]["wrong"] or totals["declared_gap_global"]["wrong"]:
        raise AssertionError("The registered dependency guard failed on the new workload")
    return dict(totals=totals, cases=cases, first_aliases=examples, public_dependencies={name: historical[name] for name in TABLE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    if args.worker is not None:
        sys.path.insert(0, str(args.worker))
        import talib

        if talib.__version__ != args.version or not talib.__file__.startswith(str(args.worker)):
            raise ValueError("The process did not import the recorded wheel")
        print(json.dumps(worker(talib)))
        return
    outputs = {record["version"]: native.run_wheel(record, __file__) for record in native.manifest("sources")}
    result = study.canonical(outputs)
    if args.record:
        study.receipts.save(OUT, result)
    elif result != study.receipts.load(OUT):
        raise ValueError("The scoped native interval results changed")
    for version, stats in result.items():
        print(version, json.dumps(stats["totals"]))


if __name__ == "__main__":
    main()
