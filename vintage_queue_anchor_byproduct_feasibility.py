"""Measure which paid checks could reuse a receipt exported by earlier full execution."""

import argparse
from collections import Counter
import json

import vintage_queue_anchor_evidence_diagnostic as evidence

study = evidence.study
REPORT = study.SUMMARY.with_name("vintage_queue_anchor_byproduct_feasibility.json")


def paths():
    registered = study.files.load(study.SEAL)
    for path in (study.PROTOCOL, study.TRACE):
        relative = str(path.relative_to(study.ROOT))
        if study.files.sha(path.read_bytes()) != registered[relative]:
            raise ValueError("Recorded byproduct replay input changed")


def compare(row, contexts, fee):
    available = set()
    stats = Counter(rows=1)
    for step in row["steps"]:
        job = step.get("job")
        if step["kind"] == "full":
            offered = {(job, field) for field, tool, val in step["export"] if tool == "quote" and val in (1, 2)}
            stats.update(exported=len(offered - available))
            available.update(offered)
        if step["kind"] in ("verify", "parity"):
            field = step["field"]
            if (job, field) in available:
                stats.update(same_site=1, spend_reduced=step["charge"])
            elif step["kind"] == "verify" and any(
                    contexts[j][i] == contexts[job][field] for j, i in available):
                stats.update(related=1, spend_reduced=max(0., step["charge"] - fee))
    stats["batches_affected"] = int(stats["spend_reduced"] > 0.)
    return stats


def measure():
    paths()
    cfg = study.files.load(study.PROTOCOL)
    sites = dict(evidence.placements(cfg))
    results = {}
    for key, methods in study.files.load(study.TRACE).items():
        panel, layout, condition, _ = key.split("/")
        board = results.setdefault(condition, Counter())
        for episode in methods["parity"]:
            _, contexts = sites[(panel, layout, episode["day"], episode["case"], condition)]
            board.update(compare(episode, contexts, cfg["relation_ticks"] / cfg["clock"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    score = measure()
    if args.record:
        study.record(REPORT, score)
    elif score != study.files.load(REPORT):
        raise ValueError("Byproduct feasibility calculation did not reproduce")
    print(json.dumps(score, indent=2))
