"""Use a model-relative value ceiling to stop archival purchases."""

import argparse
import json
from math import floor

import numpy as np

import vintage_queue_decision_revalidation_experiment as experiment

bench = experiment.bench
REPORT = bench.SUMMARY.with_name("vintage_queue_decision_revalidation_stop.json")


def value_ceiling(regret_per_offer, horizon, price):
    """Expected value of perfect model information, bounded by current minimax regret."""
    if horizon < 0 or price <= 0 or regret_per_offer < 0:
        raise ValueError("Need a nonnegative workload and regret and a positive read price")
    ceiling = regret_per_offer * horizon
    return dict(ceiling=ceiling, stop=ceiling <= price,
                shortest_eligible_horizon=floor(price / regret_per_offer) + 1 if regret_per_offer else None)


def choose_read(fit, risk, horizon, price, gradient_width):
    decision = value_ceiling(float(risk[fit.endpoints]), horizon, price)
    if decision["stop"] or not fit.remaining:
        return None, decision
    key = min(fit.remaining, key=lambda x: (float(np.max(risk[fit.branches(x)])), -gradient_width[x], x))
    return key, decision


def measure():
    if experiment.hashes() != bench.files.load(experiment.SEAL):
        raise ValueError("The registered decision revalidation inputs changed")
    protocol = bench.files.load(experiment.PROTOCOL)
    result = {}
    for mode, row in bench.files.load(experiment.REPORT)["report"].items():
        if not row["results"]:
            continue
        current = row["results"]["no_read/0"]
        horizon = row["development"]
        proof = value_ceiling(current["reference_regret"], horizon, protocol["read_ticks"])
        if not proof["stop"]:
            raise ValueError("This registered workload requires evaluating archive reads")
        result[mode] = dict(proof, reference_horizon=horizon, reads=0,
                            heldout=current["by_source"]["total"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        bench.record(REPORT, result)
    elif result != bench.files.load(REPORT):
        raise ValueError("The cost of the registered gate changed")
    print(json.dumps(result, indent=2))
