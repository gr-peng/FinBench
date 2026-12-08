"""Time authoritative rule purchases using public observations in a changing financial harness."""

from itertools import combinations
from math import ceil
from statistics import median
import sqlite3

import market_cutover_trades as cutover
import market_lot_data as feed
from receipt_interface_repair import scalar

PROTOCOL = feed.data.BASE / "lot_rule_query_protocol.json"
OUT = feed.data.RESULTS / "market_rule_query_benchmark.json"
WINDOWS = (1, 5, 15, 60)


def play(history, mode, period=1, phase=0, choose=None):
    run = 0
    selected = 1
    early = late = 0
    confirmed = None
    lookups = []
    last_ix = -1
    invalid = 0
    for index, record in enumerate(history):
        stamp = record["timestamp_ms"]
        formal = 1 if stamp < cutover.SWITCH else 100
        run = run + 1 if record["size"] % 100 == 0 else 0
        if mode == "heuristic":
            selected = 100 if run >= period else 1
        elif selected == 1:
            due = (mode == "periodic" and index % period == phase) or (
                mode == "trigger" and run > 0 and run % period == 0
            )
            if choose is not None:
                raw = choose(
                    dict(
                        size=record["size"],
                        hundred=int(record["size"] % 100 == 0),
                        streak=run,
                        since_last=index - last_ix,
                    )
                )
                valid = type(raw) is int and raw in (0, 1)
                invalid += int(not valid)
                due = bool(raw) if valid else True
            if due:
                lookups.append(
                    dict(observation=index, timestamp_ms=stamp, answer=formal)
                )
                selected = formal
                last_ix = index
                if selected == 100:
                    confirmed = stamp
        if selected == 100 and formal == 1:
            early += 1
        if selected == 1 and formal == 100:
            late += 1
        if mode == "heuristic" and formal == 100:
            if selected == 1:
                confirmed = None
            elif confirmed is None:
                confirmed = stamp
    result = dict(
        lookups=lookups,
        additional_rule_reads=len(lookups),
        pre_change_reads=sum(q["answer"] == 1 for q in lookups),
        post_change_reads=sum(q["answer"] == 100 for q in lookups),
        early_coarse=early,
        post_fine=late,
        source_action_errors=early + late,
        first_sustained_timestamp_ms=confirmed,
        delay_minutes=confirmed // 60000 - cutover.SWITCH // 60000
        if confirmed is not None
        else None,
    )
    if choose is not None:
        result["invalid_decisions"] = invalid
    return result


def score_submission(submission, history):
    db = sqlite3.connect(":memory:")
    error = None
    sql = None
    fields = (":size", ":hundred", ":streak", ":since_last")
    try:
        try:
            if not isinstance(submission, dict) or set(submission) != {"lookup"}:
                raise ValueError("Expected a single lookup expression")
            sql = "SELECT (" + "".join(scalar(submission["lookup"], set(fields))) + ")"
            db.execute("EXPLAIN " + sql, {k[1:]: 0 for k in fields})
        except (sqlite3.Error, ValueError) as exc:
            error = str(exc)

        def decide(values):
            if error is None:
                try:
                    return db.execute(sql, values).fetchone()[0]
                except sqlite3.Error:
                    return None
            return None

        return dict(
            error=error,
            shared_initial_rule_read=1,
            **play(history, "submitted", choose=decide),
        )
    finally:
        db.close()


def check_bounds(max_horizon=11):
    tests = []
    for horizon in range(1, max_horizon + 1):
        for budget in range(1, horizon + 1):
            best = horizon
            for earlier in combinations(range(1, horizon), budget - 1):
                looks = (*earlier, horizon)
                worst = max(
                    next(t for t in looks if t >= shift) - shift
                    for shift in range(1, horizon + 1)
                )
                best = min(worst, best)
            forecast = ceil(horizon / budget) - 1
            schedule = [ceil(i * horizon / budget) for i in range(1, budget + 1)]
            achieved = max(
                next(t for t in schedule if t >= shift) - shift
                for shift in range(1, horizon + 1)
            )
            if best != forecast or achieved != forecast:
                raise ValueError(
                    "Exhaustive search and change-detection bound disagree"
                )
            tests.append(dict(horizon=horizon, reads=budget, min_worst_delay=best))
    return tests


def run():
    trades = feed.files.load(cutover.OUT)
    saved = trades["methods"]
    h = trades["history"]
    methods = {"never": play(h, "never")}
    periodic = {}
    for w in WINDOWS:
        methods[f"trigger_{w}"] = play(h, "trigger", w)
        heuristic = play(h, "heuristic", w)
        if heuristic["delay_minutes"] != saved[f"window{w}"][
            "delay_observation_minutes"
        ] or heuristic["early_coarse"] != saved[f"window{w}"]["counts"].get(
            "before_unit_100", 0
        ):
            raise ValueError("Heuristic does not reproduce recorded trade-only route")
        methods[f"heuristic_{w}"] = heuristic
        phases = [play(h, "periodic", w, phase) for phase in range(w)]
        metrics = {}
        for field in ("additional_rule_reads", "source_action_errors", "delay_minutes"):
            series = [p[field] for p in phases]
            metrics[field] = dict(
                min=min(series), median=median(series), max=max(series)
            )
        periodic[str(w)] = dict(by_phase=phases, summary=metrics)
    feed.files.save(
        OUT,
        dict(
            methods=methods,
            periodic=periodic,
            formal_bounds=check_bounds(),
            shared_initial_rule_read=1,
            source_sha256=feed.files.sha(cutover.OUT.read_bytes()),
            protocol_sha256=feed.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Rule-purchase schedules verified for all registered clock phases", flush=True
    )


if __name__ == "__main__":
    run()
