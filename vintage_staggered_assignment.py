"""Enumerate equally sized first-wave experiments to isolate the cost of choosing a stratum."""

import argparse
from collections import Counter
from fractions import Fraction
from math import comb

import vintage_intervention_experiment as interventions
import vintage_staggered_diagnostics as diagnostics
import vintage_staggered_experiment as study

files = study.files
OUT = study.cohort.writers.OUT / "vintage_staggered_assignment.json"
SEAL = study.cohort.writers.OUT / "vintage_staggered_assignment_sha256.json"


def totals_by_count(values, n):
    results = [Counter({0: 1}), *(Counter() for _ in range(n))]
    for i, amount in enumerate(values, 1):
        for count in range(min(i, n), 0, -1):
            for old, frequency in results[count - 1].items():
                results[count][old + amount] += frequency
    if sum(results[n].values()) != comb(len(values), n):
        raise ValueError("Randomization did not enumerate each feasible treatment set")
    return results[n]


def combined(distributions):
    payment = Counter({0: 1})
    for distribution in distributions:
        joined = Counter()
        for a, n in payment.items():
            for b, m in distribution.items():
                joined[a + b] += n * m
        payment = joined
    return payment


def summarize(hist, observed):
    count = sum(hist.values())
    return {"allocations": count,
            "average_excess": str(Fraction(sum(x * n for x, n in hist.items()), count)),
            "probability_less_expensive_than_quote": str(Fraction(sum(n for x, n in hist.items() if x < observed), count)),
            "probability_more_expensive_than_quote": str(Fraction(sum(n for x, n in hist.items() if x > observed), count))}


def evaluate():
    spec = files.load(study.PROTOCOL)
    data = study.archives(spec)
    traced = files.load(study.OUT)["traces"]
    parameters = spec["conditions"]
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]
    output = {}
    for market in parameters["markets"]:
        paths = dict(study.clients(data, spec["arrival"], market))
        for regime in parameters["regimes"]:
            key = f"{market}/{regime}"
            all_waves = diagnostics.differences(paths, spec["arrival"]["dispatch_age"], parent, regime)
            first = all_waves[min(all_waves)]
            acted = traced[f"{key}/quote"]["batches"][0]
            chosen = set(acted["canaries"])
            if acted["certified"] or set(acted["deployed"]) != chosen:
                raise ValueError("First-wave allocation must start without a verified prior")
            roster = {k: full for batch in first.values() for k, _, full in batch}
            count = len(chosen)
            observed = sum(roster[k] for k in chosen)
            reference = traced[f"{key}/incumbent"]["billing"]
            actual = traced[f"{key}/quote"]["billing"]
            paid = sum(actual[k] - reference[k] for k in acted["eligible"])
            if observed != paid:
                raise ValueError("Enumeration did not reproduce the actual first-wave incremental bill")
            quotas = {group: len({k for k, _, _ in batch} & chosen) for group, batch in first.items()}
            identical = totals_by_count(list(roster.values()), count)
            within_group = combined(totals_by_count([r[2] for r in batch], quotas[group])
                                    for group, batch in first.items())
            output[key] = {"clients": len(roster), "trial_quota": count, "actual_quote_excess": observed,
                           "scope_quotas": quotas, "uniform_same_quota": summarize(identical, observed),
                           "uniform_within_quote_scopes": summarize(within_group, observed)}
    return {"method": "Posthoc finite-population exact randomization. First-wave cost only includes the full six-release invoices of those same clients. All policies start without evidence of future cohorts. The two outage conditions affect only later arrivals.",
            "comparison": output}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    report = evaluate()
    interventions.scope.recorded(OUT, report)
    root = study.cohort.writers.ROOT
    names = [OUT, study.SEAL, diagnostics.SEAL, root / "vintage_staggered_assignment.py"]
    recorded = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in names}
    if args.record:
        interventions.scope.recorded(SEAL, recorded)
    elif files.load(SEAL) != recorded:
        raise ValueError("The exact randomization result differs from its record")
    print(f"Verified exact first-wave allocation distributions in {len(report['comparison'])} conditions", flush=True)
