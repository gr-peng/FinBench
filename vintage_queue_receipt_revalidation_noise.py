"""Measure false withdrawals when a useful receipt occasionally supports the wrong action."""

import argparse
from collections import Counter
from random import Random

import vintage_queue_receipt_revalidation_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_receipt_revalidation_noise.json")
REPETITIONS = 24
NOISE = (0.0, 0.1, 0.2)


class NoisyStream(study.KnownStream):
    def __init__(self, seed, scenario, size, noise):
        super().__init__(seed, scenario, size)
        rng = Random(seed + 28747)
        self.disturbed = tuple(rng.random() < noise for _ in self.gaps)
        self.gaps = [-g if disturbed else g for g, disturbed in zip(self.gaps, self.disturbed, strict=True)]

    def run(self, i, mode):
        result = super().run(i, mode)
        if not self.disturbed[i] and mode == "fifo":
            result["tasks"][0]["result"]["history"] = []
        return result


def experiment(cfg):
    size = cfg["simulated_batches"]
    gconf = study.prior.prior.configs()[3]
    rules = {k: (study.controls()[k], cfg) for k in ("no_read", "fixed", "short", "long", "frequency", "witness")}
    rules["witness_four"] = study.Policy("witness"), cfg | {"confirmations": 4}
    output = {}
    for noise in NOISE:
        for regime in ("stable", "conditional"):
            table = {k: Counter() for k in rules}
            for rep in range(REPETITIONS):
                receiver = NoisyStream(171374 + rep, regime, size, noise)
                for name, (policy, config) in rules.items():
                    tuning = config | {"seed": config["seed"] + rep}
                    rows = study.prequential(receiver, tuning, gconf, policy, range(size))
                    table[name].update(study.totals(rows))
                    table[name]["paused_rounds"] += sum(row["paused"] for row in rows)
                    if regime == "stable":
                        table[name]["incorrect_installation_rounds"] += sum(row["direction"] < 0 for row in rows)
            output[f"{regime}/{noise}"] = table
    return dict(repetitions=REPETITIONS, horizon=size, panels=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = experiment(study.files.load(study.PROTOCOL))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Noisy receipt revalidation did not reproduce")
    print(f"Verified {len(result['panels']) * REPETITIONS} noisy revalidation streams")
