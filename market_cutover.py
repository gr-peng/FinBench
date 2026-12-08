"""Measure how long a quote-only verifier keeps the old unit at the actual exchange cutover."""

import argparse
from collections import Counter, deque
import csv
from decimal import Decimal, InvalidOperation
import gzip
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

import market_lot_data as feed
from market_lot_learning import Choices

DAY = "2021-06-08"
ANNOUNCED = 4 * 60 + 30
TICKERS = ("XBTUSD", "XBTM21", "XBTU21", "ETHUSD")
URL = "https://s3-eu-west-1.amazonaws.com/public.bitmex.com/data/quote/20210608.csv.gz"
ARCHIVE = feed.data.fetch_data.RAW / "BitMEX_20210608_official_quote.csv.gz"
PROTOCOL = feed.data.BASE / "cutover_protocol.json"
SOURCE = feed.data.BASE / "bitmex_cutover_source.json"
OUT = feed.data.RESULTS / "market_cutover_benchmark.json"


def fetch():
    if ARCHIVE.exists():
        if (
            not SOURCE.exists()
            or feed.sha(ARCHIVE) != feed.files.load(SOURCE)["sha256"]
        ):
            raise ValueError("Unverified local cutover archive")
        return
    tmp = None
    try:
        with requests.get(URL, stream=True, timeout=(12, 75)) as r:
            r.raise_for_status()
            with NamedTemporaryFile(
                dir=ARCHIVE.parent, prefix=".cutover.", delete=False
            ) as f:
                tmp = Path(f.name)
                for block in r.iter_content(1 << 20):
                    f.write(block)
        with gzip.open(tmp, "rt", encoding="ascii") as f:
            if not {
                "timestamp",
                "symbol",
                "bidSize",
                "askSize",
                "bidPrice",
                "askPrice",
            } <= set(next(csv.reader(f))):
                raise ValueError("Unexpected official quote columns")
        record = dict(url=URL, bytes=tmp.stat().st_size, sha256=feed.sha(tmp))
        tmp.chmod(0o664)
        tmp.replace(ARCHIVE)
        feed.files.save(SOURCE, record)
        print(record["bytes"], record["sha256"], flush=True)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read():
    if feed.sha(ARCHIVE) != feed.files.load(SOURCE)["sha256"]:
        raise ValueError("Cutover archive changed")
    counts = {s: Counter() for s in TICKERS}
    minute_books = {s: {} for s in TICKERS}
    times = {s: {} for s in TICKERS}
    with gzip.open(ARCHIVE, "rt", encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        stamp, symbol, bs, ap, az, bp = (
            header.index(c)
            for c in (
                "timestamp",
                "symbol",
                "bidSize",
                "askPrice",
                "askSize",
                "bidPrice",
            )
        )
        for row in reader:
            name = row[symbol]
            if name not in counts:
                continue
            log = counts[name]
            log["all_rows"] += 1
            t = row[stamp]
            if t[:10] != DAY:
                raise ValueError("Unexpected UTC date")
            minute = 60 * int(t[11:13]) + int(t[14:16])
            if not all((row[bs], row[az], row[bp], row[ap])):
                log["incomplete_quotes"] += 1
                continue
            try:
                raw_bid, raw_ask = Decimal(row[bs]), Decimal(row[az])
                bprice, aprice = Decimal(row[bp]), Decimal(row[ap])
                if not all(
                    x.is_finite() for x in (raw_bid, raw_ask, bprice, aprice)
                ) or any(x != x.to_integral_value() for x in (raw_bid, raw_ask)):
                    raise ValueError("Noninteger volume or nonfinite quote")
                bid, ask = int(raw_bid), int(raw_ask)
            except (ValueError, InvalidOperation):
                log["invalid_quote_values"] += 1
                continue
            if min(ask, bid, bprice, aprice) <= 0 or bprice >= aprice:
                log["nonpositive_or_crossed"] += 1
                continue
            phase = "before" if minute < ANNOUNCED else "after"
            log[phase + "_quotes"] += 1
            if bid % 100 or ask % 100:
                log[phase + "_nonmultiple_quotes"] += 1
                times[name].setdefault(phase + "_first_nonmultiple", t)
                times[name][phase + "_last_nonmultiple"] = t
            if minute not in minute_books[name]:
                minute_books[name][minute] = (t, bid, ask)
    return counts, minute_books, times


def receiver(symbol, observations):
    choices = Choices()
    choices.start_day(DAY)
    windows = {n: deque(maxlen=n) for n in (1, 5, 15)}
    history = {}
    prev = None
    for minute, (stamp, bid, ask) in sorted(observations.items()):
        choices.observe(minute, minute * 60_000_000, bid, ask)
        methods = dict(
            zip(
                ("finest", "lifetime", "daily", "window60", "monthly_notice"),
                choices.units,
                strict=True,
            )
        )
        del methods["monthly_notice"]
        for n, window in windows.items():
            if prev is not None and minute - prev > n:
                window.clear()
            window.append(bool(bid % 100 or ask % 100))
            methods["window" + str(n)] = 1 if any(window) else 100
        if symbol != "ETHUSD":
            methods["announced"] = 1 if minute < ANNOUNCED else 100
        history[minute] = dict(
            first_valid=stamp, best_bid_size=bid, best_ask_size=ask, units=methods
        )
        prev = minute
    metrics = {}
    if not history:
        return dict(history=history, metrics=metrics, missing_minutes=1440)
    for method in next(iter(history.values()))["units"]:
        s = Counter()
        post = []
        switches = []
        previous = None
        for m, o in history.items():
            u = o["units"][method]
            phase = "before" if m < ANNOUNCED else "after"
            s[f"{phase}_unit_{u}"] += 1
            if previous is not None and previous != u:
                switches.append(m)
            if m >= ANNOUNCED:
                post.append((m, u))
            previous = u
        entry = dict(choices=s, observed_switch_minutes=switches)
        if symbol != "ETHUSD":
            start = None
            for m, u in reversed(post):
                if u != 100:
                    break
                start = m
            entry.update(
                first_sustained_post_minute=start,
                delay_minutes=None if start is None else start - ANNOUNCED,
                early_coarse_minutes=s["before_unit_100"],
                post_fine_minutes=s["after_unit_1"],
            )
        metrics[method] = entry
    return dict(history=history, metrics=metrics, missing_minutes=1440 - len(history))


def run():
    raw, minutes, times = read()
    result = {s: receiver(s, minutes[s]) for s in TICKERS}
    feed.files.save(
        OUT,
        dict(
            by_symbol=result,
            raw=raw,
            nonmultiple_times=times,
            announced_utc_minute=ANNOUNCED,
            source_sha256=feed.files.sha(SOURCE.read_bytes()),
            protocol_sha256=feed.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Exchange cutover, sampled minutes",
        {s: len(v) for s, v in minutes.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    fetch() if args.fetch else run()
