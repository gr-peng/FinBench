"""Find and repair a check signature that forgets a live cache write."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import native_dependency_contracts as study


NATIVE = study.NATIVE
OUTPUT = study.receipts.REPORT.with_name("native_dependency_history.json")
STAGES = ("vector", "table")
HISTORIES = {
    "control_other_values": ("vector_other_values", "table_other_values"),
    "buried_table": ("table_same", "vector_other_values"),
    "buried_vector": ("vector_same", "table_other_values"),
    "buried_label": ("table_other_column", "vector_other_values"),
    "old_label_first": ("table_other_column", "table_same"),
    "request_label_first": ("table_same", "table_other_column"),
    "older_vector_noise": ("vector_other_values", "table_same"),
    "three_calls": ("table_other_column", "table_other_values", "vector_same"),
}


def project(version, history, observer):
    if observer == "latest":
        entry = history[-1]
    elif observer == "first_matching":
        entry = next((one for one in history if not one.endswith("other_values")), "cold")
    else:
        raise ValueError("Unknown cache observer")
    return study.Setting(version, False, False, entry)


def check(stage, version, levels, history):
    anchor = study.Setting(version, False, False, "cold").check(stage, levels)
    before = [study.Setting(version, False, False, kind).check(stage, levels).request["before"][0] for kind in history]
    return replace(anchor, request=anchor.request | {"before": before})


def base_ledger(facts):
    panel = study.run(study.Method("deep-history-base", "witness", 64), facts, ())
    ledger = study.Ledger()
    for row in study.training(facts, "witness"):
        for stage, value in row["observed"].items():
            ledger.observe(stage, study.BY_KEY[row["setting"]], value)
    for row in panel["query_traces"]:
        ledger.observe(row["stage"], study.BY_KEY[row["setting"]], row["observed"])
    return ledger, panel


def evaluate():
    sources = study.corpus()
    facts = study.capture(sources)
    ledger, panel = base_ledger(facts)
    candidates = ["latest", "first_matching"]
    development_trace, held = [], []
    for version in NATIVE.VERSIONS:
        with NATIVE.upstream(version) as native:
            for scenario, names in HISTORIES.items():
                for stage in STAGES:
                    predictor = {observer: project(version, names, observer) for observer in candidates}
                    if len(candidates) > 1 and version != NATIVE.VERSIONS[-1]:
                        possible = {observer: ledger.predict(stage, view) for observer, view in predictor.items()}
                        if len({v for v in possible.values() if v is not None}) > 1:
                            probe = check(stage, version, sources[study.DEV[1]], names)
                            verified, output = study.receipts.evaluate(native, probe)
                            ticket, calls = study.receipts.issued(
                                "dependency-history-validation", len(development_trace),
                                study.receipts.r.commitment((study.DEV[1], scenario, version)), (stage,), (stage,), "witness",
                                lambda _: study.receipts.test_value(probe, (verified, output)))
                            observed, _ = study.receipts.consumed(ticket, "dependency-history-validation",
                                                                  len(development_trace),
                                                                  study.receipts.r.commitment((study.DEV[1], scenario, version)),
                                                                  (stage,), (stage,), "witness")
                            candidates = [observer for observer in candidates if possible[observer] in (None, observed)]
                            development_trace.append(dict(release=version, scenario=scenario, stage=stage,
                                                          proposal_predictions=possible, verdict=observed,
                                                          cost=calls, remaining=candidates, receipt=ticket))
                    for source, levels in sources.items():
                        if source in study.DEV:
                            continue
                        probe = check(stage, version, levels, names)
                        matches, output = study.receipts.evaluate(native, probe)
                        held.append(dict(source=source, version=version, scenario=scenario, calls=probe.effort,
                                         stage=stage, result=matches, shape=output["kind"]))
    scored = {name: Counter() for name in ("always_read", "latest", "first_matching", "deployed_after_probe")}
    for sample in held:
        sequence = HISTORIES[sample["scenario"]]
        for method in scored:
            observer = candidates[0] if method == "deployed_after_probe" and len(candidates) == 1 else method
            if observer in ("always_read", "deployed_after_probe"):
                predicted = None
            else:
                predicted = ledger.predict(sample["stage"], project(sample["version"], sequence, observer))
            observed = sample["result"]
            selected = observed if predicted is None else predicted
            scored[method].update(tasks=1, verified_checks=int(predicted is None),
                                  calls=sample["calls"] if predicted is None else 0,
                                  wrong_assures=int(selected and not observed), wrong_denials=int(observed and not selected))
    controls = Counter()
    alias = {}
    for a, b in combinations_with_same_projection(held):
        controls.update(aliased_pairs=1, alias_conflicts=int(a["result"] != b["result"]))
        if a["result"] != b["result"] and a["stage"] not in alias:
            alias[a["stage"]] = [a, b]
    return study.canonical(dict(calibration_calls=panel["probe_calls"], calibration_remaining=panel["candidate_counts"],
                                scope_probe_calls=sum(row["cost"] for row in development_trace),
                                scope_probes=development_trace, eligible_observers=candidates, held=held,
                                totals=scored, alias_counts=controls, alias_first_examples=alias))


def combinations_with_same_projection(rows):
    groups = {}
    for row in rows:
        key = row["source"], row["version"], row["stage"], project(row["version"], HISTORIES[row["scenario"]], "latest").key
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        for i, first in enumerate(group):
            for second in group[i+1:]:
                yield first, second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = evaluate()
    if args.record:
        study.receipts.save(OUTPUT, report)
    elif report != study.receipts.load(OUTPUT):
        raise ValueError("Deep native-history replay differs from the archived result")
    print(json.dumps({k: report[k] for k in ("calibration_calls", "calibration_remaining", "scope_probe_calls",
                                            "eligible_observers", "totals", "alias_counts")}))


if __name__ == "__main__":
    main()
