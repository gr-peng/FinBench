"""Keep the executable tick validator running after its first successful correction."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal
import sqlite3

import market_tick_repair as repair
import market_tick_transfer as transfer
import quantlib_calendar_data as files

PROTOCOL = repair.policy.data.BASE / "tick_continuous_protocol.json"
SOURCES = repair.policy.data.BASE / "binance_continuous_tick_sources.json"
OUT = repair.policy.data.RESULTS / "market_tick_continuous_benchmark.json"
DIGESTS = repair.policy.data.RESULTS / "market_tick_continuous_replay_sha256.json"
COOLDOWN = "(:off_old OR :streak>=15) AND :age>=15"


def sources():
    instruments = {}
    for event in files.load(PROTOCOL)["events"]:
        at = datetime.fromisoformat(event["utc"])
        opens = []
        for delta in (-1, 0, 1):
            manifest = SOURCES if delta == 1 else repair.SOURCES
            opens.extend(
                transfer.prices(event, (at + timedelta(days=delta)).date(), manifest)
            )
        instruments[event["symbol"]] = dict(
            prices=opens,
            old=Decimal(event["old"]),
            new=Decimal(event["updated"]),
            shift=1440 + at.hour * 60 + at.minute,
        )
    return instruments


def play(instrument, decide, stop_after_one=False):
    tick = instrument["old"]
    last = -1
    streak = 0
    confirmed = None
    by_date = [Counter() for _ in range((len(instrument["prices"]) + 1439) // 1440)]
    examples = {}
    for t, value in enumerate(instrument["prices"]):
        log = by_date[t // 1440]
        formal = instrument["new"] if t >= instrument["shift"] else instrument["old"]
        features = transfer.observation(value, tick, streak)
        streak = features["streak"]
        log["observed_opens"] += features["seen"]
        after = confirmed is not None
        raw = 0 if stop_after_one and after else decide(dict(features, age=t - last))
        if type(raw) is not int or raw not in (0, 1):
            log["invalid"] += 1
            raw = 1
        if raw:
            log["reads"] += 1
            if after:
                log["reads_after_confirmation"] += 1
                reason = (
                    "off_installed"
                    if features["off_old"]
                    else "on_coarse"
                    if features["on_coarse"]
                    else "other_or_empty"
                )
                log["post_" + reason] += 1
                examples.setdefault(
                    f"{t // 1440}/{reason}",
                    dict(
                        slot=t,
                        price=str(value) if value is not None else None,
                        formal_tick=str(formal),
                        installed_tick=str(tick),
                        age=t - last,
                        streak=streak,
                    ),
                )
            last = t
            if tick != formal:
                tick = formal
                streak = 0
                confirmed = t
        if tick != formal:
            log["stale"] += 1
    totals = sum(by_date, Counter())
    return dict(
        days=by_date,
        total=totals,
        post_examples=examples,
        post_confirmation_reads=None
        if confirmed is None
        else totals["reads_after_confirmation"],
        delay_minutes=None if confirmed is None else confirmed - instrument["shift"],
        total_loss={
            str(c): totals["stale"] + c * totals["reads"] for c in transfer.WEIGHTS
        },
    )


def score(submission, instruments=None, *, stop_after_one=False):
    if instruments is None:
        instruments = sources()
    with closing(sqlite3.connect(":memory:")) as db:
        sql, error = transfer.compile_policy(db, submission)
        results = {
            k: play(inst, lambda v: transfer.lookup(db, sql, v), stop_after_one)
            for k, inst in instruments.items()
        }
    total = sum((r["total"] for r in results.values()), Counter())
    last_day = sum((r["days"][-1] for r in results.values()), Counter())
    return dict(
        error=error,
        episodes=results,
        totals=total,
        new_day=last_day,
        missed_changes=sum(r["delay_minutes"] is None for r in results.values()),
        total_loss={
            str(c): total["stale"] + c * total["reads"] for c in transfer.WEIGHTS
        },
    )


def provenance_example():
    """Enumerate a newly submitted price on the old or a refreshed nested grid."""
    installed = Decimal(10)
    quoted = Decimal(11)
    rows = []
    for current in (installed, Decimal(1)):
        for born_after in (False, True):
            admission_tick = current if born_after else Decimal(1)
            if quoted % admission_tick:
                continue
            rows.append(
                dict(
                    last_confirmed=str(installed),
                    execution_price=str(quoted),
                    born_after_confirmation=born_after,
                    accept_new_order=(quoted % current == 0),
                )
            )

    def required(with_origin):
        groups = {}
        for r in rows:
            key = (
                r["last_confirmed"],
                r["execution_price"],
                r["born_after_confirmation"] if with_origin else None,
            )
            groups.setdefault(key, []).append(r["accept_new_order"])
        return sum(len(values) for values in groups.values() if len(set(values)) > 1)

    return dict(
        worlds=rows,
        worlds_requiring_source_without_origin=required(False),
        worlds_requiring_source_with_origin=required(True),
        scope="Constructed nested tick grids, a single possible relaxation after confirmation, a trade at 11 from the specified resting order, and no pricing exceptions. Uniform world counts illustrate an information bound. Order-admission timestamps are absent from the minute archives.",
    )


def run():
    saved = files.load(repair.FROZEN)
    instruments = sources()
    programs = {
        "parent": saved["development"]["parent"],
        **{k: {"lookup": v} for k, v in repair.REFERENCES.items()},
        "never": {"lookup": "0"},
        "cooldown_both_signals": {"lookup": COOLDOWN},
        **{k: v["source"] for k, v in saved["proposals"].items()},
    }
    results = {k: score(v, instruments) for k, v in programs.items()}
    results["parent_stop_after_one"] = score(
        programs["parent"], instruments, stop_after_one=True
    )
    files.save(
        OUT,
        dict(
            methods=results,
            controlled_order_provenance=provenance_example(),
            source_opens={
                k: sum(p is not None for p in e["prices"])
                for k, e in instruments.items()
            },
        ),
    )
    print(
        "Continued",
        len(results),
        "frozen or baseline policies through the next day on",
        len(instruments),
        "instruments",
        flush=True,
    )


def inputs():
    event, day, _ = next(
        (e, d, s)
        for e, d, s in transfer.episodes()
        if e["symbol"] == "LUNAUSDT" and s is None
    )
    return (
        PROTOCOL,
        repair.FROZEN,
        repair.OUT,
        transfer.OUT,
        repair.policy.PROTOCOL,
        transfer.SOURCES,
        transfer.fetch_data.RAW / transfer.location(event, day)[0],
        repair.SOURCES,
        SOURCES,
        *(
            transfer.fetch_data.RAW / n
            for src in (repair.SOURCES, SOURCES)
            for n in files.load(src)
        ),
    )


def verify_replay():
    from replay_receipt_design import verify
    import plot_market_tick_repair as figure

    expected = files.load(DIGESTS)
    verify(inputs(), expected["inputs"])
    run()
    repair.audit()
    figure.run()
    verify((OUT, repair.AUDIT, figure.PDF, figure.PNG), expected["rebuilt"])
    print("Verified", len(inputs()), "continuous inputs and rebuilt result", flush=True)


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
