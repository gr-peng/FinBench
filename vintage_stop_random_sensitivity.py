"""Repeat the matched-budget random-label control across 32 prespecified seeds."""

import argparse
from collections import Counter
from random import Random
from statistics import median

import vintage_probe_writer as writers
import vintage_stop_experiment as experiment
import vintage_stop_induction as induction

OUT = writers.OUT / "vintage_stop_random_sensitivity.json"
SEEDS = tuple(range(20261210, 20261242))
GAPS = (5, 6, 7, 8)


def run():
    payload = writers.files.load(experiment.OUT)
    # Same number of true revealed state labels as targeted repair, per caller.
    budget = {k: sum("reveal" in s for s in v) for k, v in payload["repair_trace"].items()}
    base = {alert: induction.rows((1, 2), alert) for alert in (False, True)}
    pool = {alert: induction.rows((3, 4), alert) for alert in (False, True)}
    results = {}
    for seed in SEEDS:
        rules = {}
        for alert in (False, True):
            sample = Random(seed * 2 + alert).sample(pool[alert], budget[str(int(alert))])
            rules[alert], _ = induction.fit(base[alert] + sample, alert)
        results[str(seed)] = induction.held_state_metrics(rules, GAPS)
    metrics = ["overclaim", "wrong_on_determined", "missed_stop"]
    summary = {}
    for key in metrics:
        values = [r[key] for r in results.values()]
        summary[key] = dict(min=min(values), median=median(values), max=max(values),
                            zero_replicates=Counter(values)[0])
    summary["all_exact"] = sum(not any(r[k] for k in metrics) for r in results.values())
    writers.files.save(OUT, dict(seeds=SEEDS, matched_labels=budget,
                                evaluation="55,404 exhaustive held-out partial states at lengths 5 through 8",
                                design="Posthoc sensitivity of the original one-seed label budget control",
                                summary=summary, results=results))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(run())
