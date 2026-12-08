"""Compare receipt scoring against the settlement action that will actually be booked."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, PRICES, TRANSFER_SEEDS, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_selective_arrival import (
    CALENDARS, MATRIX, PROCUREMENT_UPDATE, PROMPT, REPORT, compact, evaluate, models_for, same_trace,
)
from financial_choice_release_factorial_selective_arrival_bounds import BOUND

BOOKING = REPORT.with_name(f"{REPORT.stem}_booked_action.json")
AUDIT = REPORT.with_name(f"{REPORT.stem}_booked_action_audit.json")
DIAGNOSTIC = REPORT.with_name(f"{REPORT.stem}_booked_action_diagnostic.json")
MATCHED = "update-procurement-for-booked-action"
ARMS = (PROCUREMENT_UPDATE, MATCHED)
SEED, FEE = TRANSFER_SEEDS[-1], PRICES[-1]


def run_layout(cell):
    name, trials = cell
    case = transfer_fixtures()[name]
    cards = billing.load(BALANCED_OUT)["cards"]
    bank, results = {}, []
    policies = {}
    for first, last in CALENDARS:
        models = models_for(first, last)
        models[MATCHED] = replace(models[PROCUREMENT_UPDATE], score_booked_action=True)
        policies[(first, last)] = models
    for (first, last), task in trials:
        models = policies[(first, last)]
        early = evaluate(case, task, cards, bank, first, models=models, arms=ARMS)
        late = evaluate(case, task, cards, bank, last, models=models, arms=ARMS)
        if not same_trace(early, PROCUREMENT_UPDATE, MATCHED):
            raise ValueError("Booked-action scoring changed a trajectory without a missed notice")
        for arm in ARMS:
            if early["decisions"][arm][:first] != late["decisions"][arm][:first]:
                raise ValueError("Booked-action scoring anticipated the realized notice date")
        if (late["receipts"][PROCUREMENT_UPDATE] == late["receipts"][MATCHED]
                and not same_trace(late, PROCUREMENT_UPDATE, MATCHED)):
            raise ValueError("Receipt scoring changed the booking with identical purchases")
        results.append({"id": task["id"], "calendar": f"{first}-{last}", "early": compact(early), "late": compact(late)})
    return results


def simulate_trials(trials, workers):
    with ProcessPoolExecutor(max_workers=min(workers, len(trials))) as pool:
        return [row for cell in pool.map(run_layout, sorted(trials.items())) for row in cell]


def panel(matrix, workers):
    tasks = defaultdict(list)
    for task in matrix["rows"]:
        if task["seed"] == SEED and task["fee"] == FEE:
            tasks[task["layout"]].append(task)
    if set(tasks) != set(transfer_fixtures()) or any(len(group) != 24 for group in tasks.values()):
        raise ValueError("Booked-action scoring requires every high-fee layout from the held-out seed")
    trials = {name: [(dates, task) for dates in CALENDARS for task in group] for name, group in tasks.items()}
    rows = simulate_trials(trials, workers)
    return {"matrix": commitment(matrix), "seed": SEED, "fee": FEE, "summary": summarize(rows), "rows": rows}


def diagnose(matrix, selective, workers):
    tasks = {row["id"]: row for row in matrix["rows"]}
    trials = defaultdict(list)
    for row in selective["rows"]:
        task = tasks[row["id"]]
        for dates in CALENDARS:
            first, last = dates
            late = row["calendars"][f"{first}-{last}"]["late"]
            if late[PROCUREMENT_UPDATE]["receipts"] != late[PROMPT]["receipts"]:
                trials[task["layout"]].append((dates, task))
    if not trials:
        raise ValueError("Expected differing procurement paths in the control panel")
    rows = simulate_trials(trials, workers)
    return {"matrix": commitment(matrix), "panel": commitment(selective), "summary": summarize(rows), "rows": rows}


def summarize(rows):
    summary = defaultdict(Counter)
    for row in rows:
        base, actual = (row["late"][arm] for arm in ARMS)
        net, fee = actual["net"] - base["net"], actual["fees"] - base["fees"]
        summary[row["calendar"]].update(episodes=1, net_delta=net, fee_delta=fee, ordinary_delta=net + fee,
                                        changed=int(actual["receipts"] != base["receipts"]),
                                        wins=int(net > 0), losses=int(net < 0), ties=int(net == 0))
    return summary


def verify_against_panel(report, selective):
    if report["matrix"] != selective["matrix"]:
        raise ValueError("The booked-action comparison uses a different manifest")
    rows = {row["id"]: row["calendars"] for row in selective["rows"]}
    for row in report["rows"]:
        frozen = rows[row["id"]][row["calendar"]]
        if any(row[step][PROCUREMENT_UPDATE] != frozen[step][PROCUREMENT_UPDATE] for step in ("early", "late")):
            raise ValueError("The procurement-only control diverged from its frozen trace")
        first = int(row["calendar"].split("-")[0])
        if ([r for r in row["early"][MATCHED]["receipts"] if r[0] < first]
                != [r for r in row["late"][MATCHED]["receipts"] if r[0] < first]):
            raise ValueError("The new policy moved an early payment before it could observe the missed notice")


def verify_bounds(report, bounds):
    if report["matrix"] != bounds["matrix"]:
        raise ValueError("The booked-action arm requires bounds from the same task matrix")
    scores = {(row["id"], row["calendar"]): row["early"][MATCHED]["net"] + row["late"][MATCHED]["net"]
              for row in report["rows"]}
    seen, audited = set(), 0
    for row in bounds["rows"]:
        keys = {(uid, row["calendar"]) for uid in row["worlds"]}
        selected = keys.intersection(scores)
        if not selected:
            continue
        if selected != keys or selected & seen or sum(scores[key] for key in keys) > row["adapt"]:
            raise ValueError("The new policy did not respect the grouped timing bound")
        seen.update(keys)
        audited += 1
    if seen != set(scores):
        raise ValueError("The booked-action experiment has incomplete timing bounds")
    return {"experiment": commitment(report), "bounds": commitment(bounds), "group_calendars": audited,
            "paired_cases": len(seen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--diagnose", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    if args.audit:
        report = billing.load(BOOKING)
    elif args.diagnose:
        report = diagnose(billing.load(MATRIX), billing.load(REPORT), args.workers)
    else:
        report = panel(billing.load(MATRIX), args.workers)
    if REPORT.is_file():
        verify_against_panel(report, billing.load(REPORT))
    elif args.audit:
        parser.error("The crossed panel must be assembled before the audit")
    if args.audit:
        audit = verify_bounds(report, billing.load(BOUND))
        save_or_check(AUDIT, audit, args.record)
        print(encode(audit))
    else:
        save_or_check(DIAGNOSTIC if args.diagnose else BOOKING, report, args.record)
    print(encode(report["summary"]))
