"""Calibrate structured receipt margins on matched execution branches."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_bridge import KEYS, PublicEconomics
from financial_choice_release_factorial_future_booking import MATCHED, REPORT as FUTURE_REPORT, models
from financial_choice_release_factorial_future_booking_transfer import PARTS as QUOTE_PARTS
from financial_choice_release_factorial_future_booking_transfer import held_layouts
from financial_choice_release_factorial_notice import simulate
from financial_choice_release_factorial_notice_oracle import GROUP
from financial_choice_release_factorial_pending_rollouts import LABELS, MATCH_LABELS, TRAIN, EVAL, collect_group
from financial_choice_release_factorial_selective_arrival import MATRIX

DATA = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_options.json")
PARTS = DATA.with_suffix("")
FITS = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_fits.json")
REPORT = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_evaluation.json")
DEV, MATCHED_DEV, HELD, NEW_QUOTES, NEW_DEADLINE = "train-2", "train-3", "held-3", "new-quotes-3", "new-quotes-4"
TRAIN_CONDITIONS = (DEV, MATCHED_DEV)
KINDS = ("residual", "time-supported", "state-supported")
FEATURES = (*KEYS, "structured_margin")
SUPPORT = ("cash_after_settlement_fee", "credit", "branch_balance", "still_certifiable", "spot_value", "structured_margin")


def load_tasks():
    matrix = billing.load(MATRIX)
    quote_tasks = [task for path in sorted(QUOTE_PARTS.glob("*.json")) for task in billing.load(path)["tasks"]]
    if {row["layout"] for row in quote_tasks} != set(held_layouts()):
        raise ValueError("The calibration audit needs the complete independent layout cohort")
    tasks = {row["id"]: row for row in (*matrix["rows"], *quote_tasks)}
    if len(tasks) != len(matrix["rows"]) + len(quote_tasks):
        raise ValueError("Training and independent quote worlds have overlapping task identities")
    return tasks, matrix, quote_tasks


def study_cases():
    return transfer_fixtures() | held_layouts()


def run(case, task, cards, bank, date, selectors, *, additional=(), wire=None):
    policies = models(0, date)
    arms = (*selectors, *additional)
    return simulate(case, task, task, cards, bank, wire=wire, paired=False,
                    interventions=tuple((arm, date, "arrival") for arm in arms),
                    arrival_models={arm: policies.get(arm, policies[MATCHED]) for arm in arms},
                    scored_receipt_selectors=selectors)


def features_at(market, task, date, state, legal, scores):
    measured = market.candidates(state, legal, task, notice_at=date)
    return {history: {**features, "structured_margin": scores[history]} for history, features in measured.items()}


def compile_group(case, market, worlds, cards, bank, condition, group):
    date = group["notice"]
    compiled = None
    for world, expected in zip(worlds, group["wait"], strict=True):
        captured = {}

        def wait(state, legal, scores):
            captured[state.round] = {str(probe): row for probe, row in features_at(market, world, date, state, legal, scores).items()}
            return None

        seen = run(case, world, cards, bank, date, {"capture-structured-prices": wait})
        arm = "capture-structured-prices"
        if seen["summary"][arm]["net"] != expected or any(t < date for t, *_ in seen["receipts"][arm]):
            raise ValueError("Scoring the options changed the waiting outcome")
        if compiled is None:
            compiled = captured
        elif compiled != captured:
            raise ValueError("The structured receipt prices depend on unobserved evidence before purchase")
    steps = []
    for step in group["steps"]:
        predicted = compiled.get(step["round"], {})
        if step["choices"].keys() != predicted.keys():
            raise ValueError("The paired execution labels and the structured model expose different paid options")
        options = {}
        for probe, observed in step["choices"].items():
            features = predicted[probe]
            if {key: features[key] for key in observed["features"]} != observed["features"]:
                raise ValueError("The execution label describes a different public state from the prediction")
            options[probe] = {**observed, "features": features}
        steps.append({**step, "choices": options})
    return {**group, "condition": condition, "steps": steps}


def build_cell(job):
    name, selections, source, record = job
    path = PARTS / f"{name}.json"
    ids = [[condition, [task["id"] for task in worlds]] for condition, worlds, _, _ in selections]
    if record and path.is_file():
        frozen = billing.load(path)
        if frozen["source"] != source or frozen["selection"] != commitment(ids):
            raise ValueError("A cached calibration layout belongs to a different sampling frame")
        return frozen["groups"]
    case = study_cases()[name]
    market, cards, bank = PublicEconomics(case), billing.load(BALANCED_OUT)["cards"], {}
    rows = []
    for condition, worlds, date, group in selections:
        original = group if group is not None else collect_group(case, market, worlds, cards, bank, date)
        rows.append(compile_group(case, market, worlds, cards, bank, condition, original))
    save_or_check(path, {"source": source, "selection": commitment(ids), "groups": rows}, record)
    return rows


def build(workers, record):
    tasks, matrix, quote_tasks = load_tasks()
    original, matched = billing.load(LABELS), billing.load(MATCH_LABELS)
    if original["matrix"] != commitment(matrix) or matched["matrix"] != commitment(matrix):
        raise ValueError("The execution labels belong to a different contract matrix")
    plans = defaultdict(list)
    for condition, source_rows, seed in ((DEV, original["rows"], TRAIN), (MATCHED_DEV, matched["rows"], TRAIN),
                                          (HELD, original["rows"], EVAL)):
        for group in source_rows:
            if group["seed"] == seed:
                plans[group["layout"]].append((condition, [tasks[uid] for uid in group["worlds"]], group["notice"], group))
    cohorts = defaultdict(list)
    for task in quote_tasks:
        cohorts[tuple(task[key] for key in GROUP)].append(task)
    for group in cohorts.values():
        for condition, date in ((NEW_QUOTES, 3), (NEW_DEADLINE, 4)):
            plans[group[0]["layout"]].append((condition, group, date, None))
    inputs = {"labels": commitment(original), "matched": commitment(matched), "quotes": commitment(quote_tasks),
              "notes": commitment(billing.load(BALANCED_OUT)["cards"])}
    source = commitment(inputs)
    if record:
        PARTS.mkdir(exist_ok=True)
    jobs = [(name, groups, source, record) for name, groups in sorted(plans.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = [row for group in pool.map(build_cell, jobs) for row in group]
    summary = defaultdict(Counter)
    for group in rows:
        summary[group["condition"]].update(groups=1, tasks=len(group["worlds"]),
                                           options=sum(len(step["choices"]) for step in group["steps"]))
    return {"inputs": inputs, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    data = build(args.workers, args.record)
    save_or_check(DATA, data, args.record)
    print(encode(data["summary"]))
