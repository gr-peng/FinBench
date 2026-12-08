"""Evaluate policy dispatch against an unknown shift in the notice arrival rate."""

import argparse
from fractions import Fraction
from itertools import combinations

from financial_choice_release_factorial_bench import TRANSFER_SEEDS, billing, encode, save_or_check
from financial_choice_release_factorial_uncertain_arrival import CLOSE, FIRST, LATE, MIX, OUT, PROMPT, STALE

SHIFT = OUT.with_name(f"{OUT.stem}_shift.json")
POINT = (PROMPT, LATE, STALE)
ARMS = (*POINT, MIX)


def gaps(report):
    """Per-date regret against the causal planner configured for that date."""
    totals = report["summary"]
    on_time, late = ({arm: totals[f"arrival-{step}/all/{arm}"]["net"] for arm in ARMS}
                     for step in (FIRST, CLOSE))
    return {arm: (on_time[PROMPT] - on_time[arm], late[LATE] - late[arm]) for arm in ARMS}


def expected(regrets, weights):
    return tuple(sum(weight * regrets[arm][index] for arm, weight in weights.items())
                 for index in range(2))


def minimax(regrets, arms, *, mixtures=True):
    """Endpoints maximize regret over delivery rates. Find the lowest maximum on the convex hull."""
    candidates = [{arm: Fraction(1)} for arm in arms]
    if mixtures:
        slopes = {arm: regrets[arm][0] - regrets[arm][1] for arm in arms}
        for a, b in combinations(arms, 2):
            if slopes[a] * slopes[b] < 0:
                weight = Fraction(slopes[b], slopes[b] - slopes[a])
                candidates.append({a: weight, b: 1 - weight})

    def order(weights):
        by_date = expected(regrets, weights)
        return max(by_date), sum(by_date), len(weights)

    return min(candidates, key=order)


def compare(train, test):
    if train["seed"] == test["seed"] or any(train[key] != test[key] for key in ("matrix", "prior", "tasks")):
        raise ValueError("Policy dispatch requires matched panels from different seeds")
    training, held = gaps(train), gaps(test)
    selectors = {
        "single-policy": minimax(training, ARMS, mixtures=False),
        "point-policy-mixture": minimax(training, POINT),
        "arrival-model-mixture": minimax(training, ARMS),
        "arrival-model-only": {MIX: Fraction(1)},
    }
    results = {}
    for selector, weights in selectors.items():
        early, late = expected(held, weights)
        results[selector] = {"weights": {arm: str(weight) for arm, weight in weights.items()},
                             "train_worst": str(max(expected(training, weights))),
                             "test_worst": str(max(early, late)), "on_time": str(early), "at_close": str(late),
                             "test_balanced": str((early + late) / 2)}
    return {"matrix": train["matrix"], "train_seed": train["seed"], "test_seed": test["seed"],
            "episodes_per_date": test["tasks"], "test_pure_policy_regrets": held, "dispatch": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    test = OUT.with_name(f"{OUT.stem}_seed_{TRANSFER_SEEDS[1]}.json")
    result = compare(billing.load(OUT), billing.load(test))
    save_or_check(SHIFT, result, args.record)
    print(encode(result))
