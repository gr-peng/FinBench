"""Evaluate receipt pricing under the actual trade policy throughout the pending window."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from financial_choice_release_factorial_bench import BALANCED_OUT, PRICES, billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_selective_arrival import (
    LATE, MATRIX, MIX, PROMPT, PROCUREMENT_UPDATE, STALE, WAIT, compact, evaluate, models_for, panel,
)
from financial_choice_release_factorial_selective_arrival import REPORT as SELECTIVE
from financial_choice_release_factorial_selective_arrival_booking import DIAGNOSTIC, MATCHED
from financial_choice_release_factorial_selective_arrival_bounds import audit, panel as solve_panel
from financial_choice_release_factorial_selective_arrival_native import replay as signed_replay

REPORT = SELECTIVE.with_name(f"{SELECTIVE.stem}_future_booking.json")
PARTS = REPORT.with_suffix("")
BOUND = REPORT.with_name(f"{REPORT.stem}_bound.json")
AUDIT = REPORT.with_name(f"{REPORT.stem}_audit.json")
ADJACENT = REPORT.with_name(f"{REPORT.stem}_one_pending_round.json")
NATIVE = REPORT.with_name(f"{REPORT.stem}_native.json")
CALENDARS = ((0, 2), (1, 4))
FUTURE = "update-procurement-under-booking-policy"
ARMS = (MIX, PROMPT, LATE, STALE, WAIT, PROCUREMENT_UPDATE, MATCHED, FUTURE)


def models(first, last):
    fitted = models_for(first, last)
    fitted[MATCHED] = replace(fitted[PROCUREMENT_UPDATE], score_booked_action=True)
    fitted[FUTURE] = replace(fitted[PROCUREMENT_UPDATE], score_booked_future=True)
    return {arm: fitted[arm] for arm in ARMS}


def verify_layout(cell):
    layout, trials = cell
    case = transfer_fixtures()[layout]
    cards, bank = billing.load(BALANCED_OUT)["cards"], {}
    for task, row in trials:
        first, last = map(int, row["calendar"].split("-"))
        forecast = evaluate(case, task, cards, bank, last, arms=(FUTURE,), models=models(first, last))
        if compact(forecast)[FUTURE] != row["late"][MATCHED]:
            raise ValueError("A one-round continuation must reproduce immediate booked-action scoring")
    return len(trials)


def verify_adjacent(matrix, diagnostic, workers):
    if diagnostic["matrix"] != commitment(matrix):
        raise ValueError("The comparison needs the original prepared diagnostic tasks")
    tasks = {row["id"]: row for row in matrix["rows"]}
    layouts = defaultdict(list)
    for row in diagnostic["rows"]:
        first, last = map(int, row["calendar"].split("-"))
        task = tasks[row["id"]]
        if last - first == 1:
            layouts[task["layout"]].append((task, row))
    if not layouts:
        raise ValueError("Expected examples with exactly one pending trade")
    with ProcessPoolExecutor(max_workers=min(workers, len(layouts))) as pool:
        count = sum(pool.map(verify_layout, sorted(layouts.items())))
    return {"source": commitment(diagnostic), "matched_trajectories": count}


def witnesses(report):
    for pair in CALENDARS:
        first, last = pair
        for arms in ((FUTURE, MATCHED), (FUTURE, PROCUREMENT_UPDATE)):
            candidates = [row for row in report["rows"] if
                          row["calendars"][f"{first}-{last}"]["late"][arms[0]] != row["calendars"][f"{first}-{last}"]["late"][arms[1]]]
            if candidates:
                key = f"{first}-{last}"
                chosen = max(candidates, key=lambda row: abs(row["calendars"][key]["late"][arms[0]]["net"]
                                                            - row["calendars"][key]["late"][arms[1]]["net"]))
                yield chosen["id"], pair, arms, chosen["calendars"][key]["late"]
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout")
    parser.add_argument("--fee", type=int, choices=PRICES)
    parser.add_argument("--workers", type=int, default=12)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--exact", action="store_true")
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--adjacent", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or ((args.assemble or args.exact or args.audit or args.adjacent or args.native)
                            and (args.layout or args.fee is not None)):
        parser.error("Use at least one worker and reserve assembly and audits for the full matrix")
    if args.audit:
        report = audit(billing.load(BOUND), billing.load(REPORT), ARMS)
        save_or_check(AUDIT, report, args.record)
        print(encode(report))
    elif args.exact:
        result = solve_panel(billing.load(MATRIX), args.workers, CALENDARS)
        save_or_check(BOUND, result, args.record)
        print(encode(result["summary"]))
    elif args.adjacent:
        result = verify_adjacent(billing.load(MATRIX), billing.load(DIAGNOSTIC), args.workers)
        save_or_check(ADJACENT, result, args.record)
        print(encode(result))
    elif args.native:
        report = billing.load(REPORT)
        result = signed_replay(billing.load(MATRIX), report, selected=witnesses(report), model_factory=models)
        save_or_check(NATIVE, result, args.record)
        print(encode(result))
    else:
        report = panel(billing.load(MATRIX), layout=args.layout, price=args.fee, workers=args.workers,
                       assemble=args.assemble, record=args.record, calendars=CALENDARS, model_factory=models, parts=PARTS)
        if args.layout is None and args.fee is None:
            save_or_check(REPORT, report, args.record)
        print(encode({key: value for key, value in report["summary"].items() if "/all/" in key}))
