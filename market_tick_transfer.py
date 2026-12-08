"""Measure paid verifier updates on real tightening, relaxation, and unchanged trading days."""

import argparse
import csv
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import TextIOWrapper
from zipfile import ZipFile

import requests

import fetch_data
import market_tick_policy as policy
import quantlib_calendar_data as files
from receipt_interface_repair import scalar

SOURCES = policy.data.BASE / "binance_tick_sources.json"
OUT = policy.data.RESULTS / "market_tick_transfer_benchmark.json"
DIGESTS = policy.data.RESULTS / "market_tick_replay_sha256.json"
WEIGHTS = (1, 5, 15, 60)
ASSUMED_CONTROL = "LUNAUSDT/2022-05-11"
SIGNALS = ":off_old OR (" + policy.PARENT + ")"
BASELINES = {
    "never": "0",
    "continuous": "1",
    "period15": ":age >= 15",
    "period60": ":age >= 60",
    "off_old": ":off_old",
    "parent": policy.PARENT,
    "both": SIGNALS,
    "both_or_60": SIGNALS + " OR :age >= 60",
}


def episodes(protocol=policy.PROTOCOL):
    registered = files.load(protocol)
    for event in registered["events"]:
        when = datetime.fromisoformat(event["utc"])
        for delta in registered.get("archive_day_offsets", (-1, 0)):
            day = (when + timedelta(days=delta)).date()
            yield event, day, None if delta else when.hour * 60 + when.minute


def location(event, day):
    symbol = event["symbol"]
    name = f"{symbol}-1m-{day}.zip"
    route = "spot" if event["market"] == "spot" else "futures/um"
    base = f"https://data.binance.vision/data/{route}/daily/klines/{symbol}/1m/"
    return "Binance_" + event["market"] + "_" + name, base + name


def fetch(protocol=policy.PROTOCOL, manifest=SOURCES, frozen=policy.FROZEN):
    if not frozen.exists():
        raise ValueError("Freeze model programs before collecting destination archives")
    prior = files.load(manifest) if manifest.exists() else {}
    found = {}
    for event, day, _ in episodes(protocol):
        name, url = location(event, day)
        checksum = requests.get(url + ".CHECKSUM", timeout=(12, 30))
        checksum.raise_for_status()
        digest, member = checksum.text.strip().split()
        if member.lstrip("*") != url.rsplit("/", 1)[1] or len(digest) != 64:
            raise ValueError("Unexpected official archive checksum")
        item = fetch_data.download(name, url, prior.get(name, {}).get("archive"))
        if digest.lower() != item["file_sha256"]:
            raise ValueError(f"Official checksum differs for {name}")
        found[name] = dict(
            archive=item, official_sha256=digest.lower(), checksum_url=url + ".CHECKSUM"
        )
        if name in prior and found[name] != prior[name]:
            raise ValueError(f"Archive or its checksum changed for {name}")
        print(name, item["source_bytes"], flush=True)
    files.save(manifest, found)


def prices(event, day, manifest=SOURCES):
    name, _ = location(event, day)
    path = fetch_data.RAW / name
    if files.sha(path.read_bytes()) != files.load(manifest)[name]["official_sha256"]:
        raise ValueError("Archived prices failed checksum")
    start = int(
        datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).timestamp()
        * 1000
    )
    result = [None] * 1440
    visited = set()
    with ZipFile(path) as archive:
        if len(archive.namelist()) != 1:
            raise ValueError("Expected one CSV in the exchange archive")
        with (
            archive.open(archive.namelist()[0]) as raw,
            TextIOWrapper(raw, encoding="ascii", newline="") as stream,
        ):
            for row in csv.reader(stream):
                if row[0] in ("open_time", "Open time"):
                    continue
                stamp = int(row[0])
                if event["market"] == "spot" and day.year >= 2025:
                    stamp, remainder = divmod(stamp, 1000)
                    if remainder:
                        raise ValueError("Microsecond bar is off the minute grid")
                elapsed = stamp - start
                if elapsed % 60000 or not 0 <= elapsed < 86400000:
                    raise ValueError("Unexpected bar open timestamp for this UTC date")
                minute = elapsed // 60000
                if minute in visited:
                    raise ValueError("Duplicate bar minute")
                visited.add(minute)
                count, value = int(row[8]), Decimal(row[1])
                if count < 0 or (count and value <= 0):
                    raise ValueError("Invalid trade count or open")
                if count:
                    result[minute] = value
    return result


def observation(value, tick, previous_streak):
    seen = value is not None
    off = seen and value % tick != 0
    coarse = seen and value % (tick * 10) == 0
    return dict(
        seen=int(seen),
        off_old=int(off),
        on_coarse=int(coarse),
        streak=previous_streak + 1 if coarse else 0,
    )


def tape(values, old_tick):
    history = []
    streak = 0
    for value in values:
        sample = observation(value, old_tick, streak)
        history.append(sample)
        streak = sample["streak"]
    return history


def sources(protocol=policy.PROTOCOL, manifest=SOURCES):
    all_days = {}
    for event, day, shift in episodes(protocol):
        old, new = Decimal(event["old"]), Decimal(event["updated"])
        values = prices(event, day, manifest)
        after = [] if shift is None else list(enumerate(values))[shift:]
        before = (
            list(enumerate(values))
            if shift is None
            else list(enumerate(values))[:shift]
        )
        evidence = {}
        for key, period, rule in (
            ("before_off_old", before, old),
            ("after_off_old", after, old),
            ("after_off_new", after, new),
        ):
            exceptions = [
                (t, str(value))
                for t, value in period
                if value is not None and value % rule
            ]
            evidence[key] = dict(
                count=len(exceptions),
                first=exceptions[0] if exceptions else None,
                last=exceptions[-1] if exceptions else None,
            )
        name = event["symbol"] + "/" + str(day)
        all_days[name] = dict(
            history=tape(values, old),
            shift=shift,
            direction="steady"
            if shift is None
            else "coarsen"
            if new > old
            else "refine",
            reference=event["time_semantics"] if shift is not None else "prior day",
            observations=sum(value is not None for value in values),
            evidence=evidence,
        )
    return all_days


def compile_policy(db, submission):
    try:
        if not isinstance(submission, dict) or set(submission) != {"lookup"}:
            raise ValueError("Expected a single lookup expression")
        params = {":" + f for f in policy.FIELDS}
        sql = "SELECT (" + "".join(scalar(submission["lookup"], params)) + ")"
        db.execute("EXPLAIN " + sql, dict.fromkeys(policy.FIELDS, 0))
        return sql, None
    except (ValueError, sqlite3.Error) as exc:
        return None, str(exc)


def lookup(db, sql, values):
    if sql:
        try:
            return db.execute(sql, values).fetchone()[0]
        except sqlite3.Error:
            pass
    return None


def play(day, decide):
    last = -1
    reads = []
    invalid = 0
    confirmed = None
    shift = day["shift"]
    for t, observation in enumerate(day["history"]):
        answer = decide(dict(observation, age=t - last), t)
        if type(answer) is not int or answer not in (0, 1):
            answer = 1
            invalid += 1
        if answer:
            reads.append(t)
            last = t
            if shift is not None and t >= shift:
                confirmed = t
                break
    end = len(day["history"]) if confirmed is None else confirmed
    stale = 0 if shift is None else end - shift
    return dict(
        additional_reads=len(reads),
        first_query_minutes=reads[:10],
        detected_at_minute=confirmed,
        delay_minutes=None if confirmed is None else confirmed - shift,
        missed_change=shift is not None and confirmed is None,
        stale_minutes=stale,
        false_accept_witness_minutes=stale if day["direction"] == "coarsen" else 0,
        false_reject_witness_minutes=stale if day["direction"] == "refine" else 0,
        invalid_decisions=invalid,
        loss={str(c): stale + c * len(reads) for c in WEIGHTS},
    )


def score(submission, days=None):
    if days is None:
        days = sources()
    with closing(sqlite3.connect(":memory:")) as db:
        sql, error = compile_policy(db, submission)

        scored = {
            name: play(day, lambda v, _t: lookup(db, sql, v))
            for name, day in days.items()
        }
    return dict(
        error=error,
        episodes=scored,
        totals={
            key: sum(row[key] for row in scored.values())
            for key in (
                "additional_reads",
                "stale_minutes",
                "missed_change",
                "invalid_decisions",
                "false_accept_witness_minutes",
                "false_reject_witness_minutes",
            )
        },
        total_loss={
            str(c): sum(row["loss"][str(c)] for row in scored.values()) for c in WEIGHTS
        },
    )


def sensitivity(scored):
    """Isolate the prior-day LUNA control whose all-day spot rule is unverified."""
    event_days = {
        e["symbol"] + "/" + str(day)
        for e, day, shift in episodes()
        if shift is not None
    }
    summary = {}
    for name, selected in (
        (
            "original_without_uncertain_control",
            [k for k in scored["episodes"] if k != ASSUMED_CONTROL],
        ),
        ("scheduled_event_days_only", sorted(event_days)),
        ("assumed_control_only", [ASSUMED_CONTROL]),
    ):
        rows = [scored["episodes"][k] for k in selected]
        summary[name] = dict(
            episodes=selected,
            additional_reads=sum(r["additional_reads"] for r in rows),
            stale_minutes=sum(r["stale_minutes"] for r in rows),
            missed_changes=sum(r["missed_change"] for r in rows),
            total_loss={str(c): sum(r["loss"][str(c)] for r in rows) for c in WEIGHTS},
        )
    return summary


def run():
    days = sources()
    proposals = files.load(policy.FROZEN)
    if proposals["protocol_sha256"] != files.sha(policy.PROTOCOL.read_bytes()):
        raise ValueError("Policies were frozen under a different protocol")
    results = {name: score({"lookup": expr}, days) for name, expr in BASELINES.items()}
    for name, program in proposals["proposals"].items():
        results[name] = score(program["source"], days)
        outcomes = {"better": [], "worse": [], "equal": []}
        for episode, row in results[name]["episodes"].items():
            delta = (
                row["loss"]["15"] - results["parent"]["episodes"][episode]["loss"]["15"]
            )
            outcomes[
                "better" if delta < 0 else "worse" if delta > 0 else "equal"
            ].append(episode)
        results[name]["compared_to_parent"] = outcomes
    offsets = {}
    for period in (15, 60):
        trials = []
        for offset in range(period):
            cells = [
                play(day, lambda _v, t: int(t % period == offset))
                for day in days.values()
            ]
            trials.append(
                dict(
                    offset=offset,
                    additional_reads=sum(c["additional_reads"] for c in cells),
                    stale_minutes=sum(c["stale_minutes"] for c in cells),
                    loss15=sum(c["loss"]["15"] for c in cells),
                )
            )
        offsets[str(period)] = trials
    files.save(
        OUT,
        dict(
            episodes={
                k: {f: v for f, v in day.items() if f != "history"}
                for k, day in days.items()
            },
            methods=results,
            periodic_offsets=offsets,
        ),
    )
    print(
        "Verified destination episodes",
        len(days),
        "model programs",
        len(proposals["proposals"]),
        flush=True,
    )


def verify_replay():
    from replay_receipt_design import verify

    expected = files.load(DIGESTS)
    inputs = (
        policy.PROTOCOL,
        policy.RESPONSES,
        SOURCES,
        *(fetch_data.RAW / name for name in files.load(SOURCES)),
    )
    verify(inputs, expected["inputs"])
    policy.freeze()
    verify((policy.FROZEN,), expected["programs"])
    run()
    verify((OUT,), expected["rebuilt"])
    print(
        f"Verified {len(inputs)} inputs, frozen programs, and rebuilt tick results",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    elif args.verify:
        verify_replay()
    else:
        run()
