"""Compare one retrospective measurement in matched codec deployment worlds."""

import json
from collections import Counter
from itertools import product

from native_route_bench import OUT as RESULTS
from sec_range_codec import (
    DEFAULT,
    PROFILES,
    calibration,
    examples,
    fit,
    fold_examples,
    score,
)

OUT = RESULTS / "sec_range_codec_probe.json"
METHODS = ("no_probe", "repeat_full", "first_scope", "max_hashes", "eight_paired")


def update(dev, source, target, method):
    current = fit(calibration(dev, source, True), DEFAULT)
    if method == "no_probe":
        return current, None, 0
    if method == "eight_paired":
        result = fit(calibration(dev, target, True), current)
        if not any(row.shape["scoped"]["hashes"] for row in dev):
            return result, None, len(dev) * 2
        witness = any(
            row.actual[source]["scoped"] != row.actual[target]["scoped"] for row in dev
        )
        decision = "changed" if witness else "unchanged"
        return result, decision, len(dev) * 2
    if method == "repeat_full":
        probe, layout = dev[0], "full"
    else:
        layout = "scoped"
        probe = (
            max(dev, key=lambda row: row.shape[layout]["hashes"])
            if method == "max_hashes"
            else dev[0]
        )
    count = probe.shape[layout]["hashes"]
    if not count:
        return current, None, 1
    change = probe.actual[target][layout] - probe.actual[source][layout]
    if change:
        current = {
            **current,
            "hash_bytes": current["hash_bytes"] + round(change / count),
        }
    return current, "changed" if change else "unchanged", 1


def ambiguity_bound(rows):
    strict = 0
    opposite_penalty = 0
    for row in rows:
        json_delta, packed_delta = (
            row.actual[p]["full"] - row.actual[p]["scoped"] for p in PROFILES
        )
        if json_delta * packed_delta < 0:
            strict += 1
            opposite_penalty += min(abs(json_delta), abs(packed_delta))
    return {
        "strictly_opposite_requests": strict,
        "minimum_regret_bytes_across_both_indistinguishable_worlds": opposite_penalty,
        "minimum_expected_regret_bytes_under_equal_prior": opposite_penalty / 2,
    }


def run():
    rows = examples()
    tracks = []
    summary = {
        mode: {method: Counter() for method in METHODS}
        for mode in ("changed", "unchanged")
    }
    for fold, source, target in product(range(3), PROFILES, PROFILES):
        _, dev, test = fold_examples(rows, fold)
        truth = "unchanged" if source == target else "changed"
        for method in METHODS:
            rule, decision, reads = update(dev, source, target, method)
            metrics = {
                **score(test, source, target, rule),
                "deployments": 1,
                "correct_diagnoses": int(decision == truth),
                "inconclusive_diagnoses": int(decision is None),
                "wrong_diagnoses": int(decision not in (None, truth)),
                "calibration_reads": reads,
            }
            summary[truth][method].update(metrics)
            tracks.append(
                {
                    "fold": fold,
                    "source_profile": source,
                    "target_profile": target,
                    "method": method,
                    "decision": decision,
                    "rule": rule,
                    "metrics": metrics,
                }
            )
    result = {"summary": summary, "tracks": tracks, "ambiguity": ambiguity_bound(rows)}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} matched-deployment comparisons", flush=True)
    return result


if __name__ == "__main__":
    run()
