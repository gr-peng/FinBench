"""Vary verifier availability while keeping settlement and cash paths matched."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from financial_choice_release_belief import forecasts
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import (
    ROOT, TRANSFER_RULES, WINDOW, billing, commitment, encode, make_manifest, panel, run_contract, save_or_check,
)
from financial_choice_release_factorial_future_booking_transfer import OpeningCredit
from financial_choice_release_factorial_multidate import group_cases, study_cases
from financial_choice_release_factorial_serve import normalize_market_prior

MANIFEST = ROOT / "financial_choice_release_factorial_verification_market_manifest.json"
PUBLIC = ROOT / "financial_choice_release_factorial_verification_market_tasks.json"
EXACT = ROOT / "financial_choice_release_factorial_verification_market_bounds.json"
CONTROLS = ROOT / "financial_choice_release_factorial_verification_market_timing_controls.json"
SERIES = "release-verification-market-v1"
SEEDS = (14, 15)
MARKETS = {
    "continuous": ((WINDOW, 1),),
    "staggered": (((1, 3), 1), ((2, 3), 1)),
    "staggered-with-opening": (((0, 1, 3), 1), ((0, 2, 3), 1)),
    "same-opening-until-round-two": (((1, 2), 1), ((1, 3), 1)),
}
PRIORS = {"within-window": ((0, 1), (1, 1), (2, 2), (3, 1)),
          "straddling": ((1, 1), (2, 1), (4, 2))}


@cache
def market_layouts():
    families = defaultdict(list)
    positions = Counter()
    development = study_cases()
    cases = panel(32)
    for case in cases:
        group = case.case.group
        positions[group] += 1
        if positions[group] > 12 and case.case.name not in development and len(families[group]) < 2:
            listings, evidence, _, _ = suite(case, ())
            if forecasts(listings, evidence) == (True, False):
                families[group].append(case)
    layouts = {case.case.name: case for available in families.values() for case in available}
    if len(layouts) != 2 * len({case.case.group for case in cases}):
        raise ValueError("The verification market needs fresh quote layouts in every family")
    return layouts


def cohort(*, seeds=SEEDS, series=SERIES, scopes=("full",)):
    cases = market_layouts()
    private, public = make_manifest(cases, seeds=seeds, rule_ids=TRANSFER_RULES, series=series)
    tasks = []
    entries = {}
    for row in private["rows"]:
        if row["scope"] not in scopes or row["reuse"] != 10:
            continue
        key = row["layout"], row["seed"], row["fee"]
        if key not in entries:
            agents = {}

            def opener(evidence, announced, ranking, *_):
                agents["opening"] = OpeningCredit("no-audit", evidence, announced, ranking)
                return agents

            run_contract(cases[row["layout"]], row, opener)
            entries[key] = agents["opening"].entry
        tasks.append({**row, "entry_credit": entries[key]})
    ids = {row["id"] for row in tasks}
    if len(tasks) != len(entries) * len(TRANSFER_RULES) * len(scopes):
        raise ValueError("The market cohort is missing matched charge rules")
    private = {**private, "markets": MARKETS, "notice_priors": PRIORS, "rows": tasks}
    public = {**public, "markets": MARKETS, "notice_priors": PRIORS,
              "tasks": [task for task in public["tasks"] if task["id"] in ids]}
    return private, public


def priors_from(manifest):
    markets = {key: normalize_market_prior(value) for key, value in manifest["markets"].items()}
    notices = {key: tuple(map(tuple, value)) for key, value in manifest["notice_priors"].items()}
    return markets, notices


def variant(task, rounds):
    return {**task, "receipt_sale_rounds": rounds}


def market_bounds(case, tasks, prior, markets, *, first_open=False):
    paths = [(rounds, weight, [variant(task, rounds) for task in tasks]) for rounds, weight in markets]
    worlds = [row for _, weight, branch in paths for _ in range(weight) for row in branch]
    exact = solve_arrivals(case, worlds, 1, prior, fixed_timing=True, first_open_timing=first_open)
    by_path = [
        {"rounds": rounds, "weight": weight, **solve_arrivals(case, branch, 1, prior, fixed_timing=True)}
        for rounds, weight, branch in paths
    ]
    fixed = max(exact["fixed_timing"].values())
    known = sum(row["weight"] * row["adapt"] for row in by_path)
    if (any(row["adapt"] != max(row["fixed_timing"].values()) for row in by_path)
            or not exact["wait"] <= fixed <= exact["adapt"] <= known):
        raise ValueError("The verifier market did not preserve its information and fixed-timing bounds")
    return {**exact, "best_fixed": fixed, "known_market": known, "per_path": by_path}


def solve_cell(job):
    tasks, markets, notices, first_open = job
    first = tasks[0]
    case = market_layouts()[first["layout"]]
    return [{"layout": first["layout"], "seed": first["seed"], "fee": first["fee"], "condition": condition,
             "notice": name, "worlds": [row["id"] for row in tasks],
             **market_bounds(case, tasks, prior, paths, first_open=first_open)}
            for condition, paths in markets.items() for name, prior in notices.items()]


def solve_panel(manifest, workers, *, first_open=False):
    groups = group_cases(manifest["rows"])
    markets, notices = priors_from(manifest)
    with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        jobs = ((tasks, markets, notices, first_open) for tasks in groups)
        rows = [row for data in pool.map(solve_cell, jobs) for row in data]
    totals = defaultdict(Counter)
    for row in rows:
        timing = row["adapt"] - row["best_fixed"]
        for key in (f"{row['condition']}/{row['notice']}", f"{row['condition']}/{row['notice']}/seed-{row['seed']}"):
            totals[key].update(groups=1, early_purchase=row["adapt"] - row["wait"], timing=timing,
                               useful_groups=int(timing > 0), advance_market_info=row["known_market"] - row["adapt"])
    return {"manifest": commitment(manifest), "summary": totals, "rows": rows}


def timing_controls(manifest, exact, workers):
    report = solve_panel(manifest, workers, first_open=True)
    sealed = {**report, "rows": [{key: value for key, value in row.items() if key != "first_open"}
                                 for row in report["rows"]]}
    if commitment(sealed) != commitment(exact):
        raise ValueError("The first-open comparison changed the incumbent exact results")
    totals = defaultdict(Counter)
    for row in report["rows"]:
        extra = row["adapt"] - row["first_open"]
        best_simple = max(row["best_fixed"], row["first_open"])
        totals[f"{row['condition']}/{row['notice']}"].update(
            groups=1, beyond_first_open=extra, beyond_both=row["adapt"] - best_simple,
            first_open_sufficient=int(extra == 0), best_simple_sufficient=int(row["adapt"] == best_simple))
    return {"source": commitment(exact), "summary": totals, "rows": report["rows"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--timing-controls", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.prepare:
        private, public = cohort()
        save_or_check(MANIFEST, private, args.record)
        save_or_check(PUBLIC, public, args.record)
        print(encode({"tasks": len(private["rows"]), "manifest": commitment(private), "public": commitment(public)}))
    elif args.timing_controls:
        report = timing_controls(billing.load(MANIFEST), billing.load(EXACT), args.workers)
        save_or_check(CONTROLS, report, args.record)
        print(encode(report["summary"]))
    else:
        report = solve_panel(billing.load(MANIFEST), args.workers)
        save_or_check(EXACT, report, args.record)
        print(encode(report["summary"]))
