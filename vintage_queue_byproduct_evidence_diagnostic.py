"""Attribute observed changes to actual attachment claims and altered execution."""

import argparse
from collections import Counter
import json

import vintage_queue_byproduct_evidence_experiment as study

REPORT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")
WEAVE = ("exported", "internal", "delayed", "pay_all", "pay_if_useful", "pay_high", "promote")


def task_path(episode):
    return [(step["kind"], step["arm"], step["job"], step["policy"])
            for step in episode["steps"] if step["kind"] in ("full", "deduced", "reconstructed")]


def measure():
    if study.hashes() != study.files.load(study.SEAL):
        raise ValueError("Byproduct experiment differs from registered artifacts")
    parent = study.files.load(study.parent.TRACE)
    counts = {}
    traces = study.files.load(study.TRACE)
    for panel, rows in traces.items():
        condition = panel.split("/")[2]
        stat = counts.setdefault(condition, {})
        baseline = rows["none"]
        frozen = parent[panel]["parity"]
        for here, expected in zip(baseline, frozen, strict=True):
            for field in ("day", "case", "steps", "net", "gross", "paid", "accepted"):
                if here[field] != expected[field]:
                    raise ValueError(f"Unmodified policy diverged at {panel}/{here['case']}/{field}")
        for policy in WEAVE:
            point = stat.setdefault(policy, Counter())
            for old, new, internal in zip(baseline, rows[policy], rows["internal"], strict=True):
                if (old["day"], old["case"]) != (new["day"], new["case"]):
                    raise ValueError("Shadow evaluations are misaligned")
                delta = new["net"] - old["net"]
                path = task_path(new)
                point.update(rows=1, change_path=path != task_path(old), net_gain=delta,
                             less_paid=old["paid"] - new["paid"], gross_gain=new["gross"] - old["gross"],
                             wins=delta > 0, losses=delta < 0,
                             claimed_when_output_unchanged=bool(new["claim"] and path == task_path(old)),
                             changed_from_internal=path != task_path(internal),
                             gross_from_internal=new["gross"] - internal["gross"])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        study.record(REPORT, result)
    elif result != study.files.load(REPORT):
        raise ValueError("Byproduct attribution differs from recorded analysis")
    print(json.dumps(result, indent=2))
