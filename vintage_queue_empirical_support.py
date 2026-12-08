"""Known-payoff support check for the same empirical receipt estimator."""

import argparse
from collections import Counter
from random import Random

import vintage_queue_empirical_receipt as learn
import vintage_queue_empirical_receipt_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_empirical_receipt_support.json")
VALUES = {"none": 0.0, "side": -0.79, "direct": 1.1525}
OFFERS = {
    "side": learn.Offer(None, (), 1, -0.9, 0.2),
    "direct": learn.Offer((0, 0), (), 1, -0.7, 0.3675),
}
SIZES = (24, 120, 600)
REPETITIONS = 128


def generate(seed, n):
    rng = Random(seed)
    weights = learn.propensities(OFFERS, "none", 0.4)
    cumulative = 0
    rows = []
    for _ in range(n):
        p = rng.random()
        effect = 7 if p < 0.4 else -7 if p < 0.65 else 0
        direct = 0.8 if effect > 0 else 0.05 if effect < 0 else 0.1
        arm = learn.assign(weights, rng.random())
        flip = rng.random() < (0.2 if arm == "side" else direct) if arm != "none" else False
        actual = (effect if flip else 0) - int(arm != "none")
        band = int(flip)
        rows.append(learn.Observation("fifo", OFFERS, weights, arm, (actual - band, actual + band)))
        cumulative += actual
    return rows, cumulative


def run(cfg):
    output = {}
    for size in SIZES:
        policy = {key: Counter() for key in ("ipw", "augmented", "lower")}
        samples = Counter()
        for seed in range(REPETITIONS):
            rows, dollars = generate(cfg["seed"] + seed, size)
            samples["net"] += dollars
            samples["paid"] += sum(r.purchased != "none" for r in rows)
            for key, scores in policy.items():
                arm, _, _ = learn.choose(OFFERS, "fifo", rows, key, cfg["min_selected"])
                scores[arm] += 1
        output[str(size)] = dict(
            policies={k: dict(choices=dict(v), expected_net_per_future_batch=sum(VALUES[a] * n for a, n in v.items()) / REPETITIONS)
                      for k, v in policy.items()},
            mean_logged_receipts=samples["paid"] / REPETITIONS,
            mean_logging_net_payoff=samples["net"] / REPETITIONS,
        )
    return dict(repetitions=REPETITIONS, known_values=VALUES, sample_sizes=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    flags = parser.parse_args()
    result = run(study.files.load(study.PROTOCOL))
    if flags.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The known-payoff support diagnostic does not reproduce")
    print(f"Verified {REPETITIONS * len(SIZES)} simulated calibration histories with known payoff")
