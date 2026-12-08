"""Exact timing bounds and an audit of the crossed selective-update panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_notice_oracle import GROUP
from financial_choice_release_factorial_selective_arrival import ARMS, CALENDARS, MATRIX, REPORT, WAIT

BOUND = REPORT.with_name(f"{REPORT.stem}_bound.json")
AUDIT = REPORT.with_name(f"{REPORT.stem}_audit.json")


def solve_layout(cell):
    name, groups, calendars = cell
    case = transfer_fixtures()[name]
    rows = []
    for worlds in groups:
        for first, last in calendars:
            prior = ((first, 1), (last, 1))
            allowed = solve_arrivals(case, worlds, 1, prior)
            waiting = solve_arrivals(case, worlds, 0, prior)
            if not allowed["known_delivery"] >= allowed["adapt"] >= allowed["wait"] == waiting["adapt"]:
                raise ValueError("The timing bounds are out of order")
            rows.append({"calendar": f"{first}-{last}", "worlds": [task["id"] for task in worlds], **allowed,
                         "known_delivery_without_early": waiting["known_delivery"]})
    return rows


def panel(matrix, workers, calendars=CALENDARS):
    cohorts = defaultdict(list)
    for task in matrix["rows"]:
        cohorts[tuple(task[key] for key in GROUP)].append(task)
    layouts = defaultdict(list)
    for cohort in cohorts.values():
        layouts[cohort[0]["layout"]].append(cohort)
    jobs = [(name, groups, calendars) for name, groups in sorted(layouts.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(layouts))) as pool:
        rows = [row for group in pool.map(solve_layout, jobs) for row in group]
    summary = defaultdict(Counter)
    for row in rows:
        timing = row["known_delivery"] - row["adapt"]
        waiting = row["known_delivery_without_early"] - row["wait"]
        summary[row["calendar"]].update(groups=1, timing=timing, timing_without_early=waiting,
                                       timing_positive=int(timing > 0), waiting_positive=int(waiting > 0),
                                       early_purchase_value=row["adapt"] - row["wait"])
    return {"matrix": commitment(matrix), "calendars": [list(pair) for pair in calendars], "summary": summary, "rows": rows}


def audit(bound, report, arms=ARMS):
    if any(bound[key] != report[key] for key in ("matrix", "calendars")) or report["policies"] != list(arms):
        raise ValueError("The online panel and the upper bounds must share the experiment manifest")
    online = {row["id"]: row["calendars"] for row in report["rows"]}
    seen = set()
    for row in bound["rows"]:
        calendar, ids = row["calendar"], row["worlds"]
        keys = {(uid, calendar) for uid in ids}
        if seen & keys:
            raise ValueError("The timing bound covers the same trajectory group twice")
        seen.update(keys)
        scores = {arm: sum(score[arm]["net"] for uid in ids for score in online[uid][calendar].values()) for arm in arms}
        if scores[WAIT] > row["wait"] or max(scores.values()) > row["adapt"]:
            raise ValueError("An online policy exceeded its observable-state oracle")
    if seen != {(uid, calendar) for uid, runs in online.items() for calendar in runs}:
        raise ValueError("The bounds do not cover the whole online panel")
    return {"online": commitment(report), "bound": commitment(bound), "group_calendars": len(bound["rows"]),
            "paired_cases": len(seen), "audited_scores": len(bound["rows"]) * len(arms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    if args.audit:
        report = audit(billing.load(BOUND), billing.load(REPORT))
        save_or_check(AUDIT, report, args.record)
        print(encode(report))
    else:
        report = panel(billing.load(MATRIX), args.workers)
        save_or_check(BOUND, report, args.record)
        print(encode(report["summary"]))
