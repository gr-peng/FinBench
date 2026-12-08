"""Freeze new quote layouts and audit the policies there with a third quote seed."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_belief import Learner
from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, FOCUS, TRANSFER_RULES, billing, commitment, encode, hindsight, make_manifest, panel,
    run_contract, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_future_booking import ARMS, REPORT as ORIGINAL, models
from financial_choice_release_factorial_notice_oracle import GROUP
from financial_choice_release_factorial_selective_arrival import run_task, summarize
from financial_choice_release_factorial_selective_arrival_bounds import audit

REPORT = ORIGINAL.with_name(f"{ORIGINAL.stem}_new_quotes.json")
PARTS = REPORT.with_suffix("")
SEED, CALENDARS = 13, ((0, 3), (1, 4))


class OpeningCredit(Learner):
    def start(self, epoch, end, prior):
        super().start(epoch, end, prior)
        if epoch == FOCUS:
            self.entry = self.guard.credit


def held_layouts():
    families = defaultdict(list)
    for case in panel(16):
        families[case.case.group].append(case)
    cases = {family[11].case.name: family[11] for family in families.values()}
    if not cases or cases.keys() & transfer_fixtures().keys():
        raise ValueError("The new quote cohort overlaps the development layouts")
    return cases


def run_cell(cell):
    layout, tasks, source, record = cell
    path = PARTS / f"{layout}.json"
    if record and path.is_file():
        saved = billing.load(path)
        if saved["cohort"] != source or [row["id"] for row in saved["tasks"]] != [row["id"] for row in tasks]:
            raise ValueError("A saved quote layout belongs to a different cohort")
        return saved
    case = held_layouts()[layout]
    cards = billing.load(BALANCED_OUT)["cards"]
    opened = {}

    def opener(evidence, announced, ranking, *_):
        opened["entry"] = OpeningCredit("no-audit", evidence, announced, ranking)
        return opened

    run_contract(case, tasks[0], opener)
    credit = opened["entry"].entry
    tasks = [{**task, "entry_credit": credit, "hindsight": hindsight(case, task, credit, ("shared", "no-audit"))}
             for task in tasks]
    bank, groups = {}, defaultdict(list)
    policies = {dates: models(*dates) for dates in CALENDARS}
    rows = [run_task(case, task, cards, bank, policies) for task in tasks]
    for task in tasks:
        groups[tuple(task[key] for key in GROUP)].append(task)
    bounds = []
    for worlds in groups.values():
        for first, last in CALENDARS:
            exact = solve_arrivals(case, worlds, 1, ((first, 1), (last, 1)))
            bounds.append({"calendar": f"{first}-{last}", "worlds": [task["id"] for task in worlds], **exact})
    result = {"cohort": source, "tasks": tasks, "rows": rows, "bounds": bounds}
    save_or_check(path, result, record)
    return result


def evaluate(workers, record):
    cases = held_layouts()
    manifest, public = make_manifest(cases, seeds=(SEED,), rule_ids=TRANSFER_RULES, series="release-future-booking-holdout-v1")
    source = commitment({"public": public, "calendars": CALENDARS, "policies": ARMS,
                         "notes": commitment(billing.load(BALANCED_OUT)["cards"])})
    jobs = [(layout, [task for task in manifest["rows"] if task["layout"] == layout], source, record) for layout in sorted(cases)]
    if record:
        PARTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        cells = list(pool.map(run_cell, jobs))
    tasks = {task["id"]: task for cell in cells for task in cell["tasks"]}
    rows = [row for cell in cells for row in cell["rows"]]
    header = {"matrix": commitment(tasks), "calendars": [list(dates) for dates in CALENDARS]}
    online = {**header, "policies": list(ARMS), "summary": summarize(rows, tasks, ARMS), "rows": rows}
    bounds = {**header, "rows": [row for cell in cells for row in cell["bounds"]]}
    return {**online, "cohort": source, "seed": SEED, "layout_count": len(cases), "episodes": len(rows) * len(CALENDARS) * 2,
            "bounds": bounds["rows"], "audit": audit(bounds, online, ARMS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    report = evaluate(args.workers, args.record)
    save_or_check(REPORT, report, args.record)
    print(encode({key: value for key, value in report["summary"].items() if "/all/" in key}))
