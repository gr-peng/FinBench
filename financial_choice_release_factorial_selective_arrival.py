"""Crossed benchmark for selective responses to missed finance-tool notices."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, PRICES, TRANSFER_SEEDS, WINDOW, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_notice import ArrivalPolicy
from financial_choice_release_factorial_notice_transfer import domain
from financial_choice_release_factorial_uncertain_arrival import (
    LATE, MATRIX, MIX, OUT, PROMPT, STALE, WAIT, check_pair, evaluate,
)

REPORT = OUT.with_name(f"{OUT.stem}_selective_update.json")
PARTS = REPORT.with_suffix("")
CALENDARS = ((1, 2), (2, 3), (2, 4))
WINDOW_UPDATE = "update-while-sale-possible"
PROCUREMENT_UPDATE = "update-procurement-only"
WINDOW_PROCUREMENT = "update-procurement-while-sale-possible"
VARIANTS = (WINDOW_UPDATE, PROCUREMENT_UPDATE, WINDOW_PROCUREMENT)
ARMS = (MIX, PROMPT, LATE, STALE, WAIT, *VARIANTS)


def models_for(first, last):
    weights = ((first, 1), (last, 1))
    early = ((first, 1),)
    return {
        MIX: ArrivalPolicy(weights, first, last),
        PROMPT: ArrivalPolicy(early, first, last),
        LATE: ArrivalPolicy(((last, 1),), first, last),
        STALE: ArrivalPolicy(early, first, last, replan_on_miss=False),
        WAIT: ArrivalPolicy(weights, first, last, allow_early=False),
        WINDOW_UPDATE: ArrivalPolicy(early, first, last, update_sale_only=True),
        PROCUREMENT_UPDATE: ArrivalPolicy(early, first, last, update_procurement_only=True),
        WINDOW_PROCUREMENT: ArrivalPolicy(early, first, last, update_sale_only=True, update_procurement_only=True),
    }


def same_trace(replay, a, b):
    return all(replay[key][a] == replay[key][b] for key in ("decisions", "receipts", "summary"))


def check_updates(early, late, first, last, policies):
    check_pair(early, late, first=first, arms=tuple(policies))
    selective = tuple(arm for arm, policy in policies.items() if policy.update_procurement_only or policy.update_sale_only)
    if any(not same_trace(early, arm, STALE) for arm in selective):
        raise ValueError("Selective missing-notice updates changed an on-time trajectory")
    sale_possible = any(step >= last for step in WINDOW)
    for selected, unconditional in zip((WINDOW_UPDATE, WINDOW_PROCUREMENT), (PROMPT, PROCUREMENT_UPDATE), strict=True):
        if selected in policies and not same_trace(late, selected, unconditional if sale_possible else STALE):
            raise ValueError("An update escaped the public sale-window gate")
    for arm in selective:
        if (policies[arm].update_procurement_only and late["receipts"][arm] == late["receipts"][STALE]
                and not same_trace(late, arm, STALE)):
            raise ValueError("The procurement-only update changed settlement with an identical receipt path")


def compact(replay):
    return {
        arm: {"net": score["net"], "fees": score["audit_fees"], "receipts": replay["receipts"][arm],
              "settlement": commitment(replay["decisions"][arm])}
        for arm, score in replay["summary"].items()
    }


def run_task(case, task, cards, bank, models):
    calendars = {}
    for (first, last), policies in models.items():
        early = evaluate(case, task, cards, bank, first, arms=tuple(policies), models=policies)
        late = evaluate(case, task, cards, bank, last, arms=tuple(policies), models=policies)
        check_updates(early, late, first, last, policies)
        calendars[f"{first}-{last}"] = {"early": compact(early), "late": compact(late)}
    return {"id": task["id"], "calendars": calendars}


def run_cell(job):
    name, fee, tasks, matrix_seal, models, arms, parts, assemble, record = job
    case = cards = None
    rows = []
    for seed in TRANSFER_SEEDS:
        selected = [task for task in tasks if task["seed"] == seed]
        ids = [task["id"] for task in selected]
        if len(ids) != 24:
            raise ValueError("Expected 24 matched tasks in each layout, price and seed cell")
        path = parts / f"{name}-fee-{fee}-seed-{seed}.json"
        meta = {"matrix": matrix_seal, "calendars": [list(dates) for dates in models],
                "policies": list(arms), "selection": commitment(ids)}
        if assemble or (record and path.is_file()):
            shard = billing.load(path)
        else:
            if case is None:
                case, cards = transfer_fixtures()[name], billing.load(BALANCED_OUT)["cards"]
            bank = {}
            part = [run_task(case, task, cards, bank, models) for task in selected]
            shard = {**meta, "rows": part}
            save_or_check(path, shard, record)
        if [row["id"] for row in shard["rows"]] != ids or any(shard.get(key) != value for key, value in meta.items()):
            raise ValueError("The frozen trial does not match its layout, seed, price or calendar")
        rows.extend(shard["rows"])
    return rows


def summarize(rows, tasks, arms=ARMS):
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        groups = ("all", task["layout"], domain(task), f"seed-{task['seed']}", f"fee-{task['fee']}")
        for dates, runs in row["calendars"].items():
            for timing, scores in runs.items():
                base, wait = (scores[arm] for arm in (STALE, WAIT))
                for group in groups:
                    for arm in arms:
                        score = scores[arm]
                        net, fees = score["net"], score["fees"]
                        totals[f"{dates}/{timing}/{group}/{arm}"].update(
                            episodes=1, net=net, fees=fees, paid=len(score["receipts"]), gain_wait=net - wait["net"],
                            gain_no_update=net - base["net"], trade_delta=net + fees - base["net"] - base["fees"],
                            receipt_changes=int(score["receipts"] != base["receipts"]),
                            trajectory_changes=int(score["settlement"] != base["settlement"]),
                            wins=int(net > base["net"]), losses=int(net < base["net"]),
                        )
    return totals


def panel(matrix, *, layout=None, price=None, workers=12, assemble=False, record=False,
          calendars=CALENDARS, model_factory=models_for, parts=PARTS):
    if commitment(billing.load(BALANCED_OUT)["cards"]) != matrix["notes"]:
        raise ValueError("The benchmark requires the original versioned rule notes")
    source = commitment(matrix)
    jobs = []
    tasks = {row["id"]: row for row in matrix["rows"]}
    models = {pair: model_factory(*pair) for pair in calendars}
    arms = tuple(next(iter(models.values())))
    if any(tuple(policy) != arms for policy in models.values()):
        raise ValueError("Every studied window needs the same policy arms")
    for name, fee in product([layout] if layout else sorted(transfer_fixtures()), [price] if price else PRICES):
        selected = [task for task in tasks.values() if task["layout"] == name and task["fee"] == fee]
        jobs.append((name, fee, selected, source, models, arms, parts, assemble, record))
    if record and not assemble:
        parts.mkdir(exist_ok=True)
    if assemble or len(jobs) == 1:
        rows = [row for job in jobs for row in run_cell(job)]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            rows = [row for cell in pool.map(run_cell, jobs) for row in cell]
    return {"matrix": source, "calendars": [list(dates) for dates in calendars], "policies": list(arms),
            "tasks": len(rows), "episodes": len(rows) * len(calendars) * 2, "summary": summarize(rows, tasks, arms), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout")
    parser.add_argument("--fee", type=int, choices=PRICES)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.assemble and (args.layout or args.fee is not None)):
        parser.error("Assembly requires the full matrix and at least one worker")
    report = panel(billing.load(MATRIX), layout=args.layout, price=args.fee, workers=args.workers,
                   assemble=args.assemble, record=args.record)
    if args.layout is None and args.fee is None:
        save_or_check(REPORT, report, args.record)
    print(encode({key: value for key, value in report["summary"].items() if "/late/all/" in key}))
