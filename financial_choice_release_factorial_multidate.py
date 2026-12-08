"""Receipt timing under several possible publication rounds and repeated omissions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from random import Random

from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import BALANCED_OUT, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_future_booking import REPORT as BOOKING_REPORT
from financial_choice_release_factorial_notice import ArrivalPolicy, pending_weights, simulate
from financial_choice_release_factorial_notice_oracle import GROUP
from financial_choice_release_factorial_notice_transfer import domain
from financial_choice_release_factorial_receipt_residual import load_tasks, study_cases
from financial_choice_release_factorial_receipt_threshold import FITS as THRESHOLD_FITS
from financial_choice_release_factorial_selective_arrival import compact, same_trace
from financial_choice_release_value import preferred_lookup

REPORT = BOOKING_REPORT.with_name(f"{BOOKING_REPORT.stem}_multiple_dates.json")
BOUNDS = REPORT.with_name(f"{REPORT.stem}_bounds.json")
AUDIT = REPORT.with_name(f"{REPORT.stem}_audit.json")
DIAGNOSTICS = REPORT.with_name(f"{REPORT.stem}_diagnostics.json")
PARTS = REPORT.with_suffix("")
PROFILES = {"opening-and-close": ((0, 2), (2, 1), (4, 1)), "four-open-rounds": ((0, 1), (1, 1), (2, 2), (3, 1))}
TRUTH = "conditional-hazard"
REFRESH = "refresh-posterior"
POINT = "posterior-mode"
LATEST = "predict-last-round"
MASS = "unconditional-mass-as-hazard"
EAGER = "omit-later-early-purchase"
WAIT = "wait-for-notice"
BOOKED = "booked-action-score"
THRESHOLD = "frozen-purchase-threshold"
ARMS = (TRUTH, REFRESH, POINT, LATEST, MASS, EAGER, WAIT, BOOKED, THRESHOLD)


def models(prior):
    first, last = prior[0][0], prior[-1][0]
    coherent = ArrivalPolicy(prior, first, last, replan_on_miss=False, announced_weights=prior)
    refreshed = replace(coherent, replan_on_miss=True)
    booked = replace(refreshed, weights=((first, 1),), update_procurement_only=True, score_booked_action=True)
    return {
        TRUTH: coherent,
        REFRESH: refreshed,
        POINT: replace(refreshed, weights=pending_weights(prior, -1, point=True), point_on_miss=True),
        LATEST: replace(coherent, weights=((last, 1),)),
        MASS: replace(coherent, condition_on_survival=False),
        EAGER: replace(coherent, ignore_later_early_purchase=True),
        WAIT: replace(coherent, allow_early=False),
        BOOKED: booked,
        THRESHOLD: booked,
    }


def threshold_selector(task, prior, fitted):
    fold = fitted["folds"][f"train-3/{domain(task)}/fee-{task['fee']}"]

    def select(state, legal, scores):
        remaining = pending_weights(prior, state.round)
        offset = 0
        if len(remaining) == 1 and state.round in fold["rounds"] and remaining[0][0] - state.round in fold["leads"]:
            offset = fold["thresholds"]["threshold"]
        return preferred_lookup(scores.items(), offset)

    return select


def evaluate_task(case, task, cards, bank, prior, real_date, fitted, *, wire=None):
    return simulate(case, task, task, cards, bank, paired=False, wire=wire, arrival_models=models(prior),
                    interventions=tuple((arm, real_date, "arrival") for arm in ARMS),
                    scored_receipt_selectors={THRESHOLD: threshold_selector(task, prior, fitted)})


def verify_prefixes(by_date):
    for first, last in combinations(sorted(by_date), 2):
        early, late = by_date[first], by_date[last]
        for arm in ARMS:
            if (early["decisions"][arm][:first] != late["decisions"][arm][:first]
                    or [r for r in early["receipts"][arm] if r[0] < first] != [r for r in late["receipts"][arm] if r[0] < first]):
                raise ValueError("A purchase or trade changed before the delivery worlds became distinguishable")
    for date, result in by_date.items():
        if not same_trace(result, TRUTH, REFRESH):
            raise ValueError("Hazard forecasting differs from explicit conditioning on the same surviving dates")
        for arm in ARMS:
            early_paid = sum(t < date for t, *_ in result["receipts"][arm])
            if early_paid > int(arm != WAIT):
                raise ValueError("A policy spent more evidence than its pre-notice allowance")


def measure(case, task, cards, bank, fitted):
    results = {}
    for name, prior in PROFILES.items():
        by_date = {at: evaluate_task(case, task, cards, bank, prior, at, fitted) for at, _ in prior}
        verify_prefixes(by_date)
        results[name] = {str(at): compact(result) for at, result in by_date.items()}
    return {"id": task["id"], "profiles": results}


def load_cohort():
    tasks, _, _ = load_tasks()
    return {uid: row for uid, row in tasks.items() if row["seed"] in (12, 13)}


def group_cases(tasks):
    groups = defaultdict(list)
    for task in tasks:
        groups[tuple(task[field] for field in GROUP)].append(task)
    return list(groups.values())


def header(tasks, fitted):
    return {"matrix": commitment(tasks), "profiles": {name: [list(row) for row in prior] for name, prior in PROFILES.items()},
            "threshold_fits": commitment(fitted), "policies": list(ARMS)}


def study_cell(job):
    layout, fee, selected, source, fitted, record = job
    path = PARTS / f"{layout}-fee-{fee}.json"
    meta = {"source": source, "selection": commitment([row["id"] for row in selected])}
    if record and path.is_file():
        saved = billing.load(path)
        if any(saved.get(key) != value for key, value in meta.items()):
            raise ValueError("The multiple-date checkpoint belongs to another study")
        return saved["rows"]
    case, cards, bank = study_cases()[layout], billing.load(BALANCED_OUT)["cards"], {}
    rows = [measure(case, task, cards, bank, fitted) for task in selected]
    save_or_check(path, {**meta, "rows": rows}, record)
    return rows


def study(tasks, fitted, workers, record):
    meta = header(tasks, fitted)
    cells = defaultdict(list)
    for task in tasks.values():
        cells[(task["layout"], task["fee"])].append(task)
    if record:
        PARTS.mkdir(exist_ok=True)
    jobs = [(layout, fee, selected, commitment(meta), fitted, record) for (layout, fee), selected in sorted(cells.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = [row for cell in pool.map(study_cell, jobs) for row in cell]
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        for name, prior in PROFILES.items():
            for date, weight in prior:
                outcomes = row["profiles"][name][str(date)]
                for arm, result in outcomes.items():
                    for bucket in ("all", f"seed-{task['seed']}", f"fee-{task['fee']}", f"arrival-{date}"):
                        totals[f"{name}/{bucket}/{arm}"].update(
                            worlds=weight, net=weight * result["net"], gain=weight * (result["net"] - outcomes[WAIT]["net"]),
                            fees=weight * result["fees"], early=weight * sum(t < date for t, *_ in result["receipts"]),
                            harmed=weight * int(result["net"] < outcomes[TRUTH]["net"]),
                        )
    return {**meta, "episodes": len(rows) * sum(len(prior) for prior in PROFILES.values()), "summary": totals, "rows": rows}


def solve_cell(job):
    layout, groups = job
    case = study_cases()[layout]
    return [{"profile": name, "worlds": [row["id"] for row in worlds], **solve_arrivals(case, worlds, 1, prior, fixed_timing=True)}
            for worlds in groups for name, prior in PROFILES.items()]


def exact(tasks, fitted, workers):
    layouts = defaultdict(list)
    for worlds in group_cases(tasks.values()):
        layouts[worlds[0]["layout"]].append(worlds)
    with ProcessPoolExecutor(max_workers=min(workers, len(layouts))) as pool:
        rows = [row for data in pool.map(solve_cell, sorted(layouts.items())) for row in data]
    totals = defaultdict(Counter)
    for row in rows:
        best_fixed = max(row["fixed_timing"].values())
        info, schedule = row["known_delivery"] - row["adapt"], row["adapt"] - best_fixed
        for key in (row["profile"], f"{row['profile']}/seed-{tasks[row['worlds'][0]]['seed']}"):
            totals[key].update(groups=1, purchase=row["adapt"] - row["wait"], info=info,
                               timing_flexibility=schedule, info_groups=int(info > 0), timing_groups=int(schedule > 0))
    return {**header(tasks, fitted), "summary": totals, "rows": rows}


def audit(report, bounds):
    if any(report[k] != bounds[k] for k in ("matrix", "profiles", "threshold_fits", "policies")):
        raise ValueError("Closed-loop results and exact bounds use different tasks or priors")
    online = {row["id"]: row["profiles"] for row in report["rows"]}
    seen = set()
    for row in bounds["rows"]:
        name = row["profile"]
        keys = {(uid, name) for uid in row["worlds"]}
        if seen & keys:
            raise ValueError("A weighted case appeared in multiple oracle groups")
        scores = {arm: sum(weight * online[uid][name][str(date)][arm]["net"] for uid in row["worlds"]
                           for date, weight in PROFILES[name]) for arm in ARMS}
        if scores[WAIT] > row["wait"] or max(scores.values()) > row["adapt"]:
            raise ValueError("An online policy exceeded the weighted nonanticipative bound")
        seen.update(keys)
    if seen != {(uid, key) for uid, profiles in online.items() for key in profiles}:
        raise ValueError("Exact timing groups are missing online cases")
    return {"report": commitment(report), "bounds": commitment(bounds), "weighted_cohorts": len(bounds["rows"]),
            "paired_tasks": len(seen), "episodes": report["episodes"]}


def diagnostics(report, tasks):
    if report["matrix"] != commitment(tasks):
        raise ValueError("Paired contrasts require the same frozen tasks")
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in report["rows"]:
        layout = tasks[row["id"]]["layout"]
        for name, prior in PROFILES.items():
            for date, weight in prior:
                scores = row["profiles"][name][str(date)]
                correct = scores[TRUTH]
                for arm in (POINT, LATEST, MASS, EAGER, WAIT, BOOKED, THRESHOLD):
                    compared = scores[arm]
                    delta = correct["net"] - compared["net"]
                    totals[f"{name}/{arm}"][layout].update(
                        net=weight * delta, early_changed=weight * int(
                            [r for r in correct["receipts"] if r[0] < date] !=
                            [r for r in compared["receipts"] if r[0] < date]),
                        receipt_changed=weight * int(correct["receipts"] != compared["receipts"]),
                        wins=weight * int(delta > 0), losses=weight * int(delta < 0), worlds=weight,
                    )
    summary = {}
    for key, by_layout in totals.items():
        values = [by_layout[name]["net"] for name in sorted(by_layout)]
        rng = Random(16431)
        samples = sorted(sum(rng.choices(values, k=len(values))) for _ in range(20_000))
        summary[key] = {
            "net": sum(values), "positive_layouts": sum(value > 0 for value in values),
            "negative_layouts": sum(value < 0 for value in values),
            "descriptive_95pct": [samples[500], samples[19_499]], "layouts": by_layout,
        }
    return {"report": commitment(report), "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--exact", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.audit:
        result = audit(billing.load(REPORT), billing.load(BOUNDS))
        save_or_check(AUDIT, result, args.record)
        print(encode(result))
    elif args.diagnose:
        result = diagnostics(billing.load(REPORT), load_cohort())
        save_or_check(DIAGNOSTICS, result, args.record)
        print(encode({key: {k: v for k, v in value.items() if k != "layouts"} for key, value in result["summary"].items()}))
    elif args.exact:
        result = exact(load_cohort(), billing.load(THRESHOLD_FITS), args.workers)
        save_or_check(BOUNDS, result, args.record)
        print(encode(result["summary"]))
    else:
        result = study(load_cohort(), billing.load(THRESHOLD_FITS), args.workers, args.record)
        save_or_check(REPORT, result, args.record)
        print(encode({key: value for key, value in result["summary"].items() if "/all/" in key}))
