"""Four public daily BitMEX books bracketing a documented exchange lot-size update."""

import argparse
import csv
from datetime import date, datetime, timezone
from decimal import Decimal
import gzip
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

import market_receipt_data as data
import quantlib_calendar_data as files

DATES = ("2021-04-01", "2021-05-01", "2021-07-01", "2021-08-01")
PROTOCOL = data.BASE / "lot_transfer_protocol.json"
SOURCES = data.BASE / "bitmex_sources.json"
LOT_DATE = date(2021, 6, 8)


def unit(day):
    return 1 if date.fromisoformat(day) < LOT_DATE else 100


def raw(day):
    return data.fetch_data.RAW / f"BitMEX_XBTUSD_{day}_Tardis_book_snapshot_5.csv.gz"


def url(day):
    return (
        "https://datasets.tardis.dev/v1/bitmex/book_snapshot_5/"
        + day.replace("-", "/")
        + "/XBTUSD.csv.gz"
    )


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def obtain(day, prior=None):
    path = raw(day)
    if not path.is_file():
        tmp = None
        try:
            with requests.get(url(day), stream=True, timeout=(12, 60)) as response:
                response.raise_for_status()
                with NamedTemporaryFile(
                    dir=path.parent, prefix=".tardis.", delete=False
                ) as f:
                    tmp = Path(f.name)
                    for b in response.iter_content(1 << 20):
                        f.write(b)
            with gzip.open(tmp, "rt", encoding="ascii", newline="") as f:
                header = next(csv.reader(f))
                if "asks[4].amount" not in header or "bids[4].price" not in header:
                    raise ValueError("Unexpected snapshot header")
            if prior is not None and sha(tmp) != prior["sha256"]:
                raise ValueError("Upstream snapshot changed")
            tmp.chmod(0o664)
            tmp.replace(path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    record = dict(
        file=path.name,
        url=url(day),
        bytes=path.stat().st_size,
        sha256=sha(path),
        lot=unit(day),
    )
    if prior is not None and record != prior:
        raise ValueError("Source manifest mismatch")
    return record


def fetch():
    prior = files.load(SOURCES) if SOURCES.exists() else {}
    found = {}
    for day in DATES:
        found[day] = obtain(day, prior.get(day))
        print(day, found[day]["bytes"], found[day]["sha256"][:12], flush=True)
    files.save(SOURCES, found)


def minutes(day, counts):
    manifest = files.load(SOURCES)[day]
    if sha(raw(day)) != manifest["sha256"]:
        raise ValueError("Local daily archive failed its checksum")
    midnight = (
        int(
            datetime.combine(
                date.fromisoformat(day), datetime.min.time(), timezone.utc
            ).timestamp()
        )
        * 1000000
    )
    last_min = -1
    counts["expected_minutes"] = 1440
    with gzip.open(raw(day), "rt", encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        names = next(rows)
        index = {name: j for j, name in enumerate(names)}
        columns = [
            [(index[f"{s}[{i}].price"], index[f"{s}[{i}].amount"]) for i in range(5)]
            for s in ("bids", "asks")
        ]
        for row in rows:
            counts["source_rows"] += 1
            stamp = int(row[index["local_timestamp"]])
            minute = (stamp - midnight) // 60000000
            if minute == last_min:
                continue
            if minute < 0 or minute >= 1440:
                counts["outside_day"] += 1
                continue
            if minute < last_min:
                raise ValueError("Source minutes moved backwards")
            if row[index["symbol"]] != "XBTUSD" or row[index["exchange"]] != "bitmex":
                raise ValueError("Unexpected exchange instrument")
            if any(not row[j] for side in columns for levels in side for j in levels):
                counts["incomplete_candidates"] += 1
                continue
            qty = []
            prices = []
            for cs in columns:
                prices.append([Decimal(row[p]) for p, _ in cs])
                qty.append([Decimal(row[q]) for _, q in cs])
            if (
                min(prices[0] + prices[1] + qty[0] + qty[1]) <= 0
                or prices[0][0] >= prices[1][0]
                or any(a <= b for a, b in zip(prices[0], prices[0][1:]))
                or any(a >= b for a, b in zip(prices[1], prices[1][1:]))
            ):
                counts["invalid_book_candidates"] += 1
                continue
            if any(x % unit(day) != 0 for side in qty for x in side):
                counts["lot_violating_candidates"] += 1
                continue
            counts["sampled_minutes"] += 1
            last_min = minute
            yield minute, stamp, [tuple(int(x) for x in side) for side in qty]
    counts["missing_minutes"] = 1440 - counts["sampled_minutes"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.parse_args()
    fetch()
