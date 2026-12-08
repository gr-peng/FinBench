"""Separate the value of prior binding from the observed cost of route proofs."""

import argparse
from collections import Counter
import json

import vintage_queue_route_evidence_experiment as study

REPORT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")
PAIRS = (("early", "late_free"), ("manifest", "independent"), ("always_tag", "independent"),
         ("priced", "independent"))


def compare(traces):
    totals = {}
    for panel, policies in traces.items():
        condition = panel.split("/")[2]
        metrics = totals.setdefault(condition, {})
        for a, b in PAIRS:
            point = metrics.setdefault(f"{a}/{b}", Counter())
            for left, right in zip(policies[a], policies[b], strict=True):
                if (left["day"], left["case"]) != (right["day"], right["case"]):
                    raise ValueError("Matched route episodes differ")
                delta = left["net"] - right["net"]
                point.update(rows=1, delta=delta, bought=left["route"] + left["manifest"],
                             wins=delta > 0, ties=delta == 0, losses=delta < 0,
                             positive_delta=max(delta, 0), negative_delta=min(delta, 0),
                             paid_delta=left["paid"] - right["paid"], gross_delta=left["gross"] - right["gross"])
    return {condition: {pair: dict(value) for pair, value in rows.items()} for condition, rows in totals.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if study.hashes() != study.files.load(study.SEAL):
        raise ValueError("The route experiments differ from their registered artifacts")
    report = compare(study.files.load(study.TRACE))
    if args.record:
        study.record(REPORT, report)
    elif report != study.files.load(REPORT):
        raise ValueError("Route experiment comparison did not reproduce")
    print(json.dumps(report, indent=2))
