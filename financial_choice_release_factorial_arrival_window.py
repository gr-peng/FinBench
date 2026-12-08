"""Replay the absence update with both notice dates inside the procurement window."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, TRANSFER_SEEDS, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_notice_oracle import GROUP
from financial_choice_release_factorial_uncertain_arrival import (
    LATE, MATRIX, MIX, OUT, PROMPT, STALE, WAIT, ArrivalPolicy, check_pair, evaluate, miss_ablation, summarize,
)

PILOT = OUT.with_name(f"{OUT.stem}_inside_window_pilot.json")
EXACT = OUT.with_name(f"{OUT.stem}_inside_window_pilot_bound.json")
EARLY, LATER = 1, 3
SEED, FEE = TRANSFER_SEEDS[1], 1
LAYOUTS = ("collateral-10", "filing-frontier-18", "liquidity-10", "rebate-09", "renewal-10")
PRIOR = ((EARLY, 1), (LATER, 1))
MODELS = {
    MIX: ArrivalPolicy(PRIOR, EARLY, LATER),
    PROMPT: ArrivalPolicy(((EARLY, 1),), EARLY, LATER),
    STALE: ArrivalPolicy(((EARLY, 1),), EARLY, LATER, replan_on_miss=False),
    LATE: ArrivalPolicy(((LATER, 1),), EARLY, LATER),
    WAIT: ArrivalPolicy(PRIOR, EARLY, LATER, allow_early=False),
}


def run_layout(cell):
    layout, tasks = cell
    case = transfer_fixtures()[layout]
    cards = billing.load(BALANCED_OUT)["cards"]
    bank, rows = {}, []
    for task in tasks:
        early = evaluate(case, task, cards, bank, EARLY, models=MODELS)
        later = evaluate(case, task, cards, bank, LATER, models=MODELS)
        check_pair(early, later, first=EARLY)
        rows.append({"id": task["id"], "outcomes": {str(EARLY): early, str(LATER): later}})
    return rows


def cells_for(matrix):
    selected = {row["id"]: row for row in matrix["rows"]
                if row["seed"] == SEED and row["fee"] == FEE and row["layout"] in LAYOUTS}
    cells = [(name, [row for row in selected.values() if row["layout"] == name]) for name in LAYOUTS]
    if any(len(tasks) != 24 for _, tasks in cells):
        raise ValueError("The inside-window pilot requires the original 24 tasks per layout")
    return selected, cells


def panel(matrix):
    selected, cells = cells_for(matrix)
    with ProcessPoolExecutor(max_workers=len(cells)) as pool:
        rows = [row for layout_rows in pool.map(run_layout, cells) for row in layout_rows]
    report = {"matrix": commitment(matrix), "seed": SEED, "fee": FEE, "prior": [list(item) for item in PRIOR],
              "selection": commitment([row["id"] for row in rows]), "paired_episodes": 2 * len(rows), "rows": rows}
    effects = miss_ablation(report, selected, first=EARLY, late=LATER)
    totals = summarize(rows, selected, {})
    del report["rows"]
    return {**report, "summary": totals, "absence": effects}


def bound_layout(cell):
    layout, tasks = cell
    case = transfer_fixtures()[layout]
    groups = defaultdict(list)
    for row in tasks:
        groups[tuple(row[key] for key in GROUP)].append(row)
    totals = Counter()
    for worlds in groups.values():
        allowed = solve_arrivals(case, worlds, 1, PRIOR)
        waiting = solve_arrivals(case, worlds, 0, PRIOR)
        if not waiting["adapt"] == waiting["wait"] == allowed["wait"]:
            raise ValueError("The exact inside-window policies disagree on the waiting bound")
        timing = allowed["known_delivery"] - allowed["adapt"]
        timing_wait = waiting["known_delivery"] - waiting["adapt"]
        totals.update(groups=1, timing=timing, timing_without_purchase=timing_wait,
                      active=int(timing > 0), active_without_purchase=int(timing_wait > 0),
                      early_value=allowed["adapt"] - allowed["wait"])
    return totals


def exact_panel(matrix):
    selected, cells = cells_for(matrix)
    with ProcessPoolExecutor(max_workers=len(cells)) as pool:
        groups = dict(zip(LAYOUTS, pool.map(bound_layout, cells), strict=True))
    total = Counter()
    for group in groups.values():
        total.update(group)
    return {"matrix": commitment(matrix), "seed": SEED, "fee": FEE, "prior": [list(item) for item in PRIOR],
            "selection": commitment([row["id"] for _, tasks in cells for row in tasks]),
            "tasks": len(selected), "all": total, "layouts": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    matrix = billing.load(MATRIX)
    if args.exact:
        report = exact_panel(matrix)
        save_or_check(EXACT, report, args.record)
        print(encode(report["all"]))
    else:
        report = panel(matrix)
        save_or_check(PILOT, report, args.record)
        print(encode(report["absence"]["groups"]["all"]))
