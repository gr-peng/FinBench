"""Replay illustrative multidate procurement differences through both signed dialects."""

import argparse

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, TRANSFER_RULES, TRANSFER_TASKS, billing, commitment, encode, make_manifest, save_or_check,
)
from financial_choice_release_factorial_future_booking_transfer import SEED, held_layouts
from financial_choice_release_factorial_multidate import (
    EAGER, MASS, PROFILES, REPORT, THRESHOLD_FITS, TRUTH, evaluate_task, load_cohort, study_cases,
)
from financial_choice_release_factorial_selective_arrival import compact
from financial_choice_release_factorial_selective_arrival_native import replay_plans

SIGNED = REPORT.with_name(f"{REPORT.stem}_native.json")


def public_tasks():
    transfer = billing.load(TRANSFER_TASKS)
    _, held = make_manifest(held_layouts(), seeds=(SEED,), rule_ids=TRANSFER_RULES, series="release-future-booking-holdout-v1")
    return {12: transfer, SEED: held}


def select(report, comparison, *, intermediate=False):
    for row in report["rows"]:
        for name, by_date in row["profiles"].items():
            dates = tuple(date for date, _ in PROFILES[name])
            for date in dates[1:-1] if intermediate else dates[-1:]:
                scores = by_date[str(date)]
                if scores[TRUTH] != scores[comparison]:
                    yield (abs(scores[TRUTH]["net"] - scores[comparison]["net"]), row["id"], name, date, scores)


def replay(report):
    cases, tasks = study_cases(), load_cohort()
    if report["matrix"] != commitment(tasks):
        raise ValueError("Signed witnesses require the same frozen multidate tasks")
    cards, fitted = billing.load(BALANCED_OUT)["cards"], billing.load(THRESHOLD_FITS)
    plans = {seed: [] for seed in (12, SEED)}
    for other, middle in ((EAGER, False), (MASS, True)):
        witness = max(select(report, other, intermediate=middle), key=lambda r: r[:4], default=None)
        if witness is None:
            continue
        _, uid, name, at, scores = witness
        task = tasks[uid]
        case, prior = cases[task["layout"]], PROFILES[name]
        actual = evaluate_task(case, task, cards, {}, prior, at, fitted)
        verified = compact(actual)
        for arm in (TRUTH, other):
            if verified[arm] != scores[arm]:
                raise ValueError("A signed witness failed to reproduce its frozen policy trace")
            probes = {step: history for step, history, _ in actual["receipts"][arm]}
            plan = [(decision[0], probes.get(step, -1)) for step, decision in enumerate(actual["decisions"][arm])]
            plans[task["seed"]].append((uid, case, task, arm, prior, plan, {**verified[arm], "notice_at": at}))
    public = public_tasks()
    rows = [row for seed, selected in plans.items() if selected for row in replay_plans(selected, public[seed])]
    if not rows:
        raise ValueError("The panel does not contain a policy divergence to replay")
    return {"panel": commitment(report), "witnesses": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = replay(billing.load(REPORT))
    save_or_check(SIGNED, result, args.record)
    print(encode(result))
