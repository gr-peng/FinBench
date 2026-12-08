"""Carry a learned verifier across two dated changes to the same market rule."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import sqlite3

import market_tick_continuous as continuous
import market_tick_repair as repair
import market_tick_transfer as transfer
import quantlib_calendar_data as files

PROTOCOL = repair.policy.data.BASE / "serial_tick_protocol.json"
SOURCES = repair.policy.data.BASE / "binance_serial_tick_sources.json"
OUT = repair.policy.data.RESULTS / "market_tick_sequence_benchmark.json"
DIGESTS = repair.policy.data.RESULTS / "market_tick_sequence_replay_sha256.json"


def sources():
    instruments = defaultdict(list)
    for event in files.load(PROTOCOL)["events"]:
        at = datetime.fromisoformat(event["utc"])
        first = at.date() - timedelta(days=1)
        start = int(
            datetime.combine(
                first, datetime.min.time(), tzinfo=timezone.utc
            ).timestamp()
            // 60
        )
        values = transfer.prices(event, first, SOURCES) + transfer.prices(
            event, at.date(), SOURCES
        )
        instruments[event["symbol"]].append(
            dict(
                start=start,
                shift=1440 + at.hour * 60 + at.minute,
                prices=values,
                old=Decimal(event["old"]),
                new=Decimal(event["updated"]),
            )
        )
    for sequence in instruments.values():
        if (
            len(sequence) != 2
            or sequence[0]["new"] != sequence[1]["old"]
            or sequence[0]["start"] + len(sequence[0]["prices"]) >= sequence[1]["start"]
        ):
            raise ValueError("Rule windows are not a joined chronological sequence")
    return instruments


def play(windows, decide, stop_after_one=False):
    tick = windows[0]["old"]
    last = windows[0]["start"] - 1
    changed = False
    parts = []
    for w in windows:
        stale = reads = invalid = 0
        delay = None
        streak = 0
        updates = []
        entering = str(tick)
        for i, value in enumerate(w["prices"]):
            t = w["start"] + i
            current = w["new"] if i >= w["shift"] else w["old"]
            observation = transfer.observation(value, tick, streak)
            streak = observation["streak"]
            answer = (
                0
                if stop_after_one and changed
                else decide(dict(observation, age=t - last))
            )
            if type(answer) is not int or answer not in (0, 1):
                answer = 1
                invalid += 1
            if answer:
                reads += 1
                last = t
                if tick != current:
                    updates.append(
                        dict(minute=i, previous=str(tick), installed=str(current))
                    )
                    tick = current
                    changed = True
                    streak = 0
            stale += int(tick != current)
            if delay is None and i >= w["shift"] and tick == current:
                delay = i - w["shift"]
        parts.append(
            dict(
                entering_tick=entering,
                leaving_tick=str(tick),
                additional_reads=reads,
                stale_minutes=stale,
                invalid=invalid,
                delay_minutes=delay,
                updates=updates,
            )
        )
    return parts


def score(submission, instruments=None, *, stop_after_one=False):
    if instruments is None:
        instruments = sources()
    with closing(sqlite3.connect(":memory:")) as db:
        sql, error = transfer.compile_policy(db, submission)
        scored = {
            k: play(w, lambda v: transfer.lookup(db, sql, v), stop_after_one)
            for k, w in instruments.items()
        }
    all_parts = [part for parts in scored.values() for part in parts]
    reads = sum(p["additional_reads"] for p in all_parts)
    stale = sum(p["stale_minutes"] for p in all_parts)
    return dict(
        error=error,
        episodes=scored,
        additional_reads=reads,
        stale_minutes=stale,
        missed_windows=sum(p["delay_minutes"] is None for p in all_parts),
        total_loss={str(c): stale + c * reads for c in transfer.WEIGHTS},
    )


def run():
    saved = files.load(repair.FROZEN)
    instruments = sources()
    parent = saved["development"]["parent"]
    programs = {
        "parent": parent,
        "cooldown_both_signals": {"lookup": continuous.COOLDOWN},
        "minimum_repurchase_age": {
            "lookup": repair.REFERENCES["minimum_repurchase_age"]
        },
        "never": {"lookup": "0"},
        **{k: v["source"] for k, v in saved["proposals"].items()},
    }
    methods = {k: score(v, instruments) for k, v in programs.items()}
    methods["parent_stop_after_one"] = score(parent, instruments, stop_after_one=True)
    files.save(
        OUT,
        dict(
            methods=methods,
            coverage={
                k: [sum(p is not None for p in w["prices"]) for w in ws]
                for k, ws in instruments.items()
            },
        ),
    )
    print(
        "Verified two successive windows on",
        len(instruments),
        "instruments",
        flush=True,
    )


def inputs():
    return (
        PROTOCOL,
        repair.FROZEN,
        SOURCES,
        *(transfer.fetch_data.RAW / n for n in files.load(SOURCES)),
    )


def verify_replay():
    from replay_receipt_design import verify

    expected = files.load(DIGESTS)
    verify(inputs(), expected["inputs"])
    run()
    verify((OUT,), expected["rebuilt"])
    print(
        "Verified", len(inputs()), "serial-rule inputs and rebuilt result", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        transfer.fetch(PROTOCOL, SOURCES, repair.FROZEN)
    elif args.verify:
        verify_replay()
    else:
        run()
