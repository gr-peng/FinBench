"""Replay a fresh model-policy counterexample while keeping its scope and prices fixed."""

import argparse
import json

import native_cache_model as model


RESULT = model.OUTPUT.with_name("native_cache_model_transfer.json")
SCENARIOS = ("early_vector_steady", "early_vector_then_evict")


def evaluate():
    native = model.decision.native
    study = model.decision.STUDY
    names = {name: levels for name, levels in study.corpus().items()
             if name not in (*study.DEV, "equity/SPY")}
    tests = []
    for version in native.NATIVE.VERSIONS:
        with native.NATIVE.upstream(version) as package:
            for source, prices in names.items():
                rows = tuple(native.NATIVE.returns(prices))
                targets = native.target_keys(package, rows)
                for scenario in SCENARIOS:
                    scope = model.decision.WIRE.commitment(("model-transfer", source, version, scenario))
                    trace = native.run_case(package, rows, targets, scope, scenario)
                    tests.append(dict(scope=scope, source=source, version=version, **trace))
    programs = {channel: study.receipts.load(path) for channel, path in model.RAW.items()}
    report = model.evaluate(programs, tests)
    examples = {}
    for channel, fitted in report.items():
        for row in tests:
            all_facts = model.visible(row["scope"], row)
            seen = {f: all_facts[f] for f in model.FIELDS[channel]}
            chosen = model.execute(fitted["program"], seen)
            expected = model.coherent(row)
            if chosen not in ("audit", expected):
                examples[channel] = dict(source=row["source"], version=row["version"], scenario=row["scenario"],
                                         visible=seen, model=chosen, ground_truth=expected,
                                         earlier_table=row["earlier_table"], current_table=row["final_table"])
                break
    return study.canonical(dict(tasks=len(tests), report=report, first_counterexamples=examples,
                                trial_commitment=model.decision.WIRE.commitment(tests),
                                split="Post-fit native stress, excluded from both prompts."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    io = model.decision.STUDY.receipts
    if args.record:
        io.save(RESULT, result)
    elif result != io.load(RESULT):
        raise ValueError("The native counterexample did not reproduce")
    print(json.dumps(result))
