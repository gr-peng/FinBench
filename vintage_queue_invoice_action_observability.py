"""Identify when choosing the ordinary action could reveal a more useful bill."""

import argparse
from collections import Counter
import json

import numpy as np

import vintage_queue_active_invoice_experiment as study

REPORT = study.bench.SUMMARY.with_name("vintage_queue_invoice_action_observability.json")


def mask(rows, invoice, side, width):
    low = (invoice[side] // width) * width
    evidence = [None, None]
    evidence[side] = (low, low + width - 1)
    return study.method.compatible(rows, evidence)


def measure():
    source = study.bench.files.load(study.prior.PATHS)
    cfg = study.bench.files.load(study.PROTOCOL)
    groups = {}
    for width in (1, 4, 8):
        for row in source:
            if row["contract"] != "train":
                continue
            cells = np.asarray(row["cells"])
            benefits = cells[:, 8] - cells[:, 9]
            low = benefits[mask(cells, row["invoice"], 0, width)]
            high = benefits[mask(cells, row["invoice"], 1, width)]
            for fee in cfg["decision_fees"]:
                if len(set(benefits > fee)) == 1:
                    continue
                total = groups.setdefault(str(width), Counter())
                after_skip = len(set(low > fee)) == 1
                after_buy = len(set(high > fee)) == 1
                actual_gain = (row["invoice"][0] - row["invoice"][1]) - fee
                total.update(uncertain=1, either=after_skip or after_buy, both=after_skip and after_buy,
                             only_skip=after_skip and not after_buy, only_claim=after_buy and not after_skip,
                             neither=not after_skip and not after_buy,
                             cheaper_informative=(after_skip and not after_buy and actual_gain <= 0.)
                             or (after_buy and not after_skip and actual_gain >= 0.))
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = measure()
    if args.record:
        study.bench.record(REPORT, report)
    elif report != study.bench.files.load(REPORT):
        raise ValueError("Ordinary action observability did not reproduce")
    print(json.dumps(report, indent=2))
