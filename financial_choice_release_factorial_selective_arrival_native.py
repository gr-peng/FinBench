"""Replay selected closed-loop differences through the public signed interface."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, TRANSFER_TASKS, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_selective_arrival import (
    CALENDARS, MATRIX, PROCUREMENT_UPDATE, PROMPT, REPORT, STALE, WINDOW_UPDATE, compact, evaluate, models_for,
)
from financial_choice_release_factorial_serve import PRE_NOTICE_PURCHASE_LIMIT, play_plan
from financial_choice_supplier import DIALECTS, provision

SIGNED = REPORT.with_name(f"{REPORT.stem}_native.json")


def witnesses(report):
    open_calendars, closed = CALENDARS[:-1], CALENDARS[-1]
    for rows, arms in ((open_calendars, (PROCUREMENT_UPDATE, STALE)), ((closed,), (WINDOW_UPDATE, PROMPT))):
        def candidates():
            for first, last in rows:
                for row in report["rows"]:
                    scores = row["calendars"][f"{first}-{last}"]["late"]
                    if scores[arms[0]] != scores[arms[1]]:
                        yield abs(scores[arms[0]]["net"] - scores[arms[1]]["net"]), row["id"], (first, last), scores

        selected = max(candidates(), key=lambda item: item[:3], default=None)
        if selected is not None:
            _, uid, dates, scores = selected
            yield uid, dates, arms, scores


def replay(matrix, report, *, selected=None, model_factory=models_for):
    if report["matrix"] != commitment(matrix):
        raise ValueError("The witness manifest does not match the evaluated tasks")
    cases = transfer_fixtures()
    cards = billing.load(BALANCED_OUT)["cards"]
    tasks = {row["id"]: row for row in matrix["rows"]}
    public = billing.load(TRANSFER_TASKS)
    plans = []
    for uid, dates, arms, scores in witnesses(report) if selected is None else selected:
        task = tasks[uid]
        case = cases[task["layout"]]
        prior = tuple((step, 1) for step in dates)
        actual = evaluate(case, task, cards, {}, dates[-1], arms=arms, models=model_factory(*dates))
        verified = compact(actual)
        for arm in arms:
            if verified[arm] != scores[arm]:
                raise ValueError("The witness policy did not recover its frozen trace")
            probes = {step: history for step, history, _ in actual["receipts"][arm]}
            plan = [(decision[0], probes.get(step, -1)) for step, decision in enumerate(actual["decisions"][arm])]
            plans.append((uid, case, task, arm, prior, plan, verified[arm]))
    return {"matrix": report["matrix"], "panel": commitment(report), "witnesses": replay_plans(plans, public)}


def replay_plans(plans, public):
    if not plans:
        raise ValueError("There are no differing traces to replay")
    public_rows = {task["id"]: task for task in public["tasks"]}

    def signed(job):
        (uid, case, task, arm, prior, plan, expected), dialect = job
        at = expected.get("notice_at", prior[-1][0])
        with TemporaryDirectory(prefix="financial-notice-selective-") as directory:
            root = Path(directory) / "wire"
            with Wire(root, "selective-arrival", dialect, provision(root), response_timeout=60) as wire:
                score, events = play_plan(case, task, public_rows[uid], public["interface"], plan,
                                          notice_at=at, arrival_weights=prior, wire=wire)
        notices = [(event["round"], event["version"]) for event in events if event["type"] == "notice"]
        receipts = [[event["round"], *event["receipt"][-2:]] for event in events if event["type"] == "receipt"]
        settlements = [event["action"] for event in events if event["type"] == "settlement"]
        opening = events[0]
        if (opening.get("notice_arrival_weights") != prior or "notice_reveal_round" in opening
                or opening.get("pre_notice_purchase_limit") != PRE_NOTICE_PURCHASE_LIMIT
                or notices != [(0, "archived"), (at, "current")] or receipts != expected["receipts"]
                or settlements != [action for action, _ in plan] or score["prefix_breach"]
                or score["net"] != expected["net"] or score["audit_fees"] != expected["fees"]):
            raise ValueError("The signed public ledger diverged from the planner trace")
        row = {"id": uid, "calendar": [date for date, _ in prior], "dialect": dialect, "policy": arm,
               "net": score["net"], "fees": score["audit_fees"], "receipts": receipts}
        if "notice_at" in expected:
            row["notice_at"] = at
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(signed, ((plan, dialect) for plan in plans for dialect in DIALECTS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = replay(billing.load(MATRIX), billing.load(REPORT))
    save_or_check(SIGNED, report, args.record)
    print(encode(report))
