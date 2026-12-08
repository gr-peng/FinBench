"""Learn the contracted size convention from trades during the actual XBTUSD switch."""

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
import requests

import market_lot_data as feed
from market_lot_learning import Choices

DAYS = ("2021-06-07", "2021-06-08", "2021-06-09")
SWITCH = int(datetime(2021, 6, 8, 4, 30, tzinfo=timezone.utc).timestamp()) * 1000
SOURCE = feed.data.BASE / "bitmex_cutover_trade_sources.json"
PROTOCOL = feed.data.BASE / "cutover_trade_protocol.json"
OUT = feed.data.RESULTS / "market_cutover_trades.json"
BASE = "https://github.com/jiachengpan/bitmex-dataset/releases/download/v2021-06/"


def path(day):
    return feed.data.fetch_data.RAW / f"XBTUSD.trades.{day}.db"


def fetch():
    old = feed.files.load(SOURCE) if SOURCE.exists() else {}
    latest = {}
    for day in DAYS:
        dest = path(day)
        url = BASE + dest.name
        if not dest.exists():
            tmp = None
            try:
                with requests.get(url, stream=True, timeout=(12, 60)) as r:
                    r.raise_for_status()
                    with NamedTemporaryFile(
                        dir=dest.parent, prefix=".trade.", delete=False
                    ) as f:
                        tmp = Path(f.name)
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                with tmp.open("rb") as f:
                    if f.read(16) != b"SQLite format 3\x00":
                        raise ValueError("Unexpected release asset")
                if day in old and feed.sha(tmp) != old[day]["sha256"]:
                    raise ValueError("Release asset changed")
                tmp.chmod(0o664)
                tmp.replace(dest)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        latest[day] = dict(
            file=dest.name, bytes=dest.stat().st_size, url=url, sha256=feed.sha(dest)
        )
        if day in old and old[day] != latest[day]:
            raise ValueError("Asset differs from manifest")
        print(day, latest[day]["bytes"], flush=True)
    feed.files.save(SOURCE, latest)


def records(day):
    p = path(day)
    if feed.sha(p) != feed.files.load(SOURCE)[day]["sha256"]:
        raise ValueError("Trade archive failed hash check")
    db = sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        if db.execute(
            "SELECT type FROM sqlite_master WHERE name='trades'"
        ).fetchone() != ("table",):
            raise ValueError("Missing physical trades table")
        cols = {r[1] for r in db.execute("PRAGMA table_info(trades)")}
        if not {"timestamp", "side", "price", "amount"} <= cols:
            raise ValueError("Trade schema changed")
        yield from db.execute(
            "SELECT timestamp,side,price,amount FROM trades ORDER BY timestamp,side,price"
        )
    finally:
        db.close()


def run():
    selector = Choices()
    rolling = {n: deque(maxlen=n) for n in (1, 5, 15)}
    days = {}
    history = []
    times = {}
    near_cutover = []
    prev = None
    for day in DAYS:
        midnight = (
            int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
            * 1000
        )
        seen = set()
        log = Counter()
        earlier = None
        groups = 0
        selector.start_day(day)
        for stamp, side, price, size in records(day):
            if not (type(stamp) is int and midnight <= stamp < midnight + 86400000):
                log["outside_or_invalid_timestamp"] += 1
                continue
            if (
                type(size) is not int
                or size <= 0
                or not isinstance(price, (int, float))
                or price <= 0
                or str(side).lower() not in ("buy", "sell")
            ):
                log["excluded_nonpositive_or_invalid"] += 1
                continue
            if stamp != earlier:
                groups += 1
                earlier = stamp
            phase = "before" if stamp < SWITCH else "after"
            if abs(stamp - SWITCH) <= 10_000:
                near_cutover.append(
                    dict(timestamp_ms=stamp, side=side, price=price, amount=size)
                )
            log[phase + "_amounts"] += 1
            odd = bool(size % 100)
            if odd:
                sample = dict(timestamp_ms=stamp, side=side, price=price, amount=size)
                times.setdefault(phase + "_first_nonmultiple", sample)
                times[phase + "_last_nonmultiple"] = sample
                log[phase + "_nonmultiple_amounts"] += 1
            minute = (stamp - midnight) // 60000
            if minute in seen:
                continue
            seen.add(minute)
            selector.observe(minute, stamp * 1000, size, size)
            units = dict(
                zip(
                    ("finest", "lifetime", "daily", "window60"),
                    selector.units[:4],
                    strict=True,
                )
            )
            now = stamp // 60000
            for n, window in rolling.items():
                if prev is not None and now - prev > n:
                    window.clear()
                window.append(odd)
                units["window" + str(n)] = 1 if any(window) else 100
            units["announced"] = 1 if phase == "before" else 100
            history.append(
                dict(timestamp_ms=stamp, size=size, units=units, phase=phase)
            )
            prev = now
        log["distinct_timestamps"] = groups
        log["sampled_minutes"] = len(seen)
        log["missing_minutes"] = 1440 - len(seen)
        days[day] = log
    if not history:
        raise ValueError("No valid aggregate trades")
    methods = {}
    for name in history[0]["units"]:
        counts = Counter()
        earliest = None
        switches = []
        prev = None
        for r in history:
            u = r["units"][name]
            counts[r["phase"] + "_unit_" + str(u)] += 1
            if prev is not None and prev != u:
                switches.append(r["timestamp_ms"])
            prev = u
        for r in reversed(history):
            if r["phase"] != "after" or r["units"][name] != 100:
                break
            earliest = r["timestamp_ms"]
        methods[name] = dict(
            counts=counts,
            switch_timestamps_ms=switches,
            first_sustained_post_timestamp_ms=earliest,
            delay_observation_minutes=(
                earliest // 60000 - SWITCH // 60000 if earliest is not None else None
            ),
        )
    feed.files.save(
        OUT,
        dict(
            days=days,
            methods=methods,
            history=history,
            nonmultiple_times=times,
            ten_second_window=near_cutover,
            announced_timestamp_ms=SWITCH,
            sources_sha256=feed.files.sha(SOURCE.read_bytes()),
            protocol_sha256=feed.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Trade cutover", len(history), "observed minutes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    fetch() if args.fetch else run()
