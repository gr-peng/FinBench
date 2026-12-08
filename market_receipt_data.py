"""Pin the five original LOBSTER five-level public Nasdaq samples and stream message/book pairs."""

import argparse
import csv
from decimal import Decimal
from io import TextIOWrapper
from itertools import zip_longest
from zipfile import ZipFile

import fetch_data
import quantlib_calendar_data as files

TICKERS = ("AAPL", "AMZN", "GOOG", "INTC", "MSFT")
BASE = fetch_data.ROOT / "data" / "market_receipts"
PROTOCOL = BASE / "protocol.json"
SOURCES = BASE / "sources.json"
PUBLIC = "https://php.lobsterdata.com/info/sample/"
RESULTS = fetch_data.ROOT / "native_route_results"


def filename(ticker):
    return f"LOBSTER_SampleFile_{ticker}_2012-06-21_5.zip"


def members(z, ticker):
    def pick(kind):
        choices = [
            n
            for n in z.namelist()
            if n.rsplit("/", 1)[-1].startswith(ticker + "_")
            and n.endswith(f"_{kind}_5.csv")
        ]
        if len(choices) != 1:
            raise ValueError(f"Expected one {kind} CSV for {ticker} in vendor archive")
        return choices[0]

    return pick("message"), pick("orderbook")


def freeze():
    previous = files.load(SOURCES) if SOURCES.is_file() else {}
    archive = {}
    for ticker in TICKERS:
        name = filename(ticker)
        old = previous.get(ticker, {}).get("archive")
        info = fetch_data.download(name, PUBLIC + name, old)
        with ZipFile(fetch_data.RAW / name) as z:
            members_here = members(z, ticker)
        archive[ticker] = dict(archive=info, members=members_here)
        print(ticker, info["source_bytes"], info["source_sha256"][:16], flush=True)
    files.save(SOURCES, archive)


def observations(ticker, *, stride=19, offset=0):
    if stride <= 0 or not 0 <= offset < stride:
        raise ValueError("Expected a positive stride and an offset in that stride")
    source = files.load(SOURCES)[ticker]
    path = fetch_data.RAW / filename(ticker)
    if files.sha(path.read_bytes()) != source["archive"]["file_sha256"]:
        raise ValueError(f"Changed market archive for {ticker}")
    with ZipFile(path) as z:
        ms, bs = members(z, ticker)
        if [ms, bs] != source["members"]:
            raise ValueError("Archived market member names changed")
        with (
            z.open(ms) as mr,
            z.open(bs) as br,
            TextIOWrapper(mr, encoding="ascii") as m,
            TextIOWrapper(br, encoding="ascii") as b,
        ):
            before = None
            for i, (raw, book) in enumerate(zip_longest(csv.reader(m), csv.reader(b))):
                if raw is None or book is None:
                    raise ValueError("Misaligned book and message stream")
                if i % stride == offset and before is not None:
                    time = int(Decimal(raw[0]) * 1_000_000_000)
                    yield (
                        i,
                        time,
                        tuple(map(int, raw[1:])),
                        tuple(map(int, before)),
                        tuple(map(int, book)),
                    )
                before = book


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.parse_args()
    freeze()
