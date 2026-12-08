"""Select a supported purchase threshold with the probe ranking held fixed."""

import argparse
from collections import Counter

from financial_choice_release_factorial_bench import PRICES, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_receipt_residual import DATA, TRAIN_CONDITIONS
from financial_choice_release_factorial_receipt_residual_policy import OFFLINE, evaluate_online, offline, play_options

FITS = OFFLINE.with_name(f"{OFFLINE.stem}_threshold_fits.json")
REPLAY = OFFLINE.with_name(f"{OFFLINE.stem}_threshold.json")
REPORT = OFFLINE.with_name(f"{OFFLINE.stem}_threshold_evaluation.json")
MODES = ("threshold", "stable-threshold")
ARMS = tuple(f"{source}/{kind}" for source in TRAIN_CONDITIONS for kind in MODES)
GRID = (-1, -0.5, -0.25, 0, 0.25, 0.5, 1)


def thresholds(groups, test_fee):
    opportunities = [(group, step) for group in groups for step in group["steps"] if step["choices"]]
    support = {"rounds": sorted({step["round"] for _, step in opportunities}),
               "leads": sorted({next(iter(step["choices"].values()))["features"]["rounds_to_notice"]
                                for _, step in opportunities})}
    baseline = {group["worlds"][0]: sum(play_options(group, None, None)["values"]) for group in groups}
    gains = {}
    for margin in GRID:
        by_layout = Counter()
        for group in groups:
            trial = {**support, "thresholds": {"threshold": margin * group["fee"]}}
            value = play_options(group, trial, "threshold")
            by_layout[group["layout"]] += sum(value["values"]) - baseline[group["worlds"][0]]
        gains[margin] = dict(by_layout)

    def order(margin):
        return sum(gains[margin].values()), -abs(margin), margin

    maximum = max(GRID, key=order)
    stable = max((margin for margin in GRID if min(gains[margin].values()) >= 0), key=order)
    return {**support, "thresholds": {"threshold": maximum * test_fee, "stable-threshold": stable * test_fee},
            "multipliers": {"threshold": maximum, "stable-threshold": stable},
            "layout_gains": {str(margin): values for margin, values in gains.items()},
            "groups": sorted({group["worlds"][0] for group, _ in opportunities})}


def fit_folds(data):
    folds = {}
    for held in sorted({group["domain"] for group in data["rows"]}):
        for fee in PRICES:
            for condition in TRAIN_CONDITIONS:
                groups = [group for group in data["rows"] if group["condition"] == condition and group["fee"] != fee
                          and group["domain"] != held]
                if not groups:
                    raise ValueError("Every held-out deployment needs threshold training cohorts")
                folds[f"{condition}/{held}/fee-{fee}"] = thresholds(groups, fee)
    return {"source": commitment(data), "folds": folds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--offline", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    data = billing.load(DATA)
    if args.fit:
        result = fit_folds(data)
        save_or_check(FITS, result, args.record)
        print(encode({fold: row["multipliers"] for fold, row in result["folds"].items()}))
    elif args.offline:
        result = offline(data, billing.load(FITS), ARMS)
        save_or_check(REPLAY, result, args.record)
        print(encode({key: row for key, row in result["summary"].items() if key.count("/") <= 2}))
    else:
        result = evaluate_online(data, billing.load(FITS), args.workers, ARMS)
        save_or_check(REPORT, result, args.record)
        print(encode({key: row for key, row in result["summary"].items() if key.count("/") <= 2}))
