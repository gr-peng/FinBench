"""Decompose detection latency and actually paid authentication after a silent change."""

import argparse
from collections import Counter

import vintage_queue_drift_probe_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def diagnose():
    manifest = study.files.load(study.SEAL)
    for relative, sha in manifest.items():
        if study.files.sha((study.ROOT / relative).read_bytes()) != sha:
            raise ValueError(f"Silent drift evidence changed: {relative}")
    traces = study.files.load(study.TRACE)
    conditions, details = {}, {}
    for name, methods in traces.items():
        condition = name.split("/")[2]
        board = conditions.setdefault(condition, {})
        details[name] = {}
        for method, episodes in methods.items():
            segment = [row for row in episodes if condition == "stable" or row["shifted"]]
            stats = Counter()
            first = None
            for i, row in enumerate(segment, 1):
                audit = row["audit"]
                if audit and audit["alarm"] and first is None:
                    first = i
                recorded = [step for step in row["steps"] if step["kind"] == "verify"]
                facts = {check["context"] for check in recorded}
                stats.update(rows=1, paid=row["paid"], net=row["net"], gross=row["gross"],
                             errors=row["wrong_signature"], wrong=row["wrong_decision"],
                             unsupported=row["unsupported_approval"], audit_calls=bool(audit),
                             verified=len(recorded), unique_verified_contexts=len(facts),
                             verification_spend=sum(step["charge"] for step in recorded),
                             bad_before_alarm=row["wrong_signature"] if first is None else 0,
                             accepted=int(row["accept"]))
            stats["detected_panel"] = int(first is not None)
            board.setdefault(method, Counter()).update(stats)
            details[name][method] = dict(stats=dict(stats), first_alarm=first)
    return dict(conditions={k: {m: dict(v) for m, v in methods.items()} for k, methods in conditions.items()},
                panels=details, source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = diagnose()
    if args.record:
        study.record(OUT, report)
    elif report != study.files.load(OUT):
        raise ValueError("Drift detection comparison did not reproduce")
    fields = ("rows", "net", "paid", "errors", "wrong", "audit_calls", "verified", "detected_panel")
    for mode, methods in report["conditions"].items():
        print(mode, fields)
        for key, row in methods.items():
            print(key, tuple(row.get(k, 0) for k in fields))
