"""Acquire two complete exchange archives and reconstruct their displayed executions by reference."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from io import TextIOWrapper
import struct
import time

import requests

import market_origin_data as data
from market_receipt_data import fetch_data

SOURCES = data.origin.data.BASE / "origin_itch_sources.json"
EXTRACT = data.origin.data.RESULTS / "origin_itch_extraction.json"
LENGTH = struct.Struct(">H").unpack_from
U32 = struct.Struct(">I").unpack_from
U64 = struct.Struct(">Q").unpack_from
SCHEMA = {
    "R": 39,
    "A": 36,
    "F": 40,
    "E": 31,
    "C": 36,
    "X": 23,
    "D": 19,
    "U": 35,
    "P": 44,
}
HEADER = (
    "symbol",
    "row",
    "time",
    "order",
    "side",
    "price",
    "shares",
    "previous_price",
    "first_fill",
    "birth",
    "root",
)


def registered():
    return data.files.load(data.PROTOCOL)["external_receiver"]


def archive_file(source):
    return fetch_data.RAW / source["url"].rsplit("/", 1)[1]


def extracted_file(venue, prefix="itch"):
    return data.origin.data.BASE / f"{prefix}_{venue.lower()}_executions.csv.gz"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(source, previous):
    path = archive_file(source)
    size = source["bytes"]
    tmp = path.with_name(path.name + ".partial")
    if not path.is_file():
        with requests.Session() as client:
            while not tmp.exists() or tmp.stat().st_size < size:
                offset = tmp.stat().st_size if tmp.exists() else 0
                end = min(offset + (16 << 20), size) - 1
                for attempt in range(3):
                    try:
                        url = source["url"]
                        headers = {
                            "Range": f"bytes={offset}-{end}",
                            "Accept-Encoding": "identity",
                        }
                        with client.get(
                            url, headers=headers, stream=True, timeout=(15, 55)
                        ) as resp:
                            resp.raise_for_status()
                            full = resp.status_code == 200 and offset == 0
                            if not full and (
                                resp.status_code != 206
                                or resp.headers.get("Content-Range")
                                != f"bytes {offset}-{end}/{size}"
                            ):
                                raise ValueError(
                                    f"Unexpected range response {resp.status_code} {resp.headers.get('Content-Range')}"
                                )
                            limit = size if full else end + 1
                            with tmp.open("ab") as out:
                                for chunk in resp.iter_content(1 << 20):
                                    if out.tell() + len(chunk) > limit:
                                        raise ValueError(
                                            "Archive exceeds its listed length"
                                        )
                                    out.write(chunk)
                            if tmp.stat().st_size != limit:
                                raise OSError("Truncated range response")
                        break
                    except (requests.RequestException, OSError, ValueError):
                        if tmp.exists():
                            with tmp.open("r+b") as out:
                                out.truncate(offset)
                        if attempt == 2:
                            raise
                        time.sleep(attempt + 1)
        if tmp.stat().st_size != size or (
            previous and digest(tmp) != previous["sha256"]
        ):
            raise ValueError("Exchange archive changed")
        tmp.replace(path)
    if path.stat().st_size != size:
        raise ValueError("Archive length disagrees with the exchange listing")
    fingerprint = digest(path)
    if previous:
        if fingerprint != previous["sha256"]:
            raise ValueError("Cached exchange archive hash changed")
        return previous
    check = requests.get(source["url"] + ".md5sum", timeout=(15, 30))
    md5_status = check.status_code
    if md5_status == 200:
        official = check.text.strip().split()[0].lower()
        with path.open("rb") as raw:
            if hashlib.file_digest(raw, "md5").hexdigest() != official:
                raise ValueError(
                    "Published MD5 differs from the downloaded compressed archive"
                )
    elif md5_status == 404:
        official = None
    else:
        check.raise_for_status()
    print(source["venue"], size, fingerprint[:16], flush=True)
    return dict(
        **source, sha256=fingerprint, published_md5=official, md5_http_status=md5_status
    )


def fetch(sources=SOURCES, specification=None):
    old = data.files.load(sources) if sources.exists() else {}
    specification = registered() if specification is None else specification

    def obtain(src):
        return src["venue"], download(src, old.get(src["venue"]))

    with ThreadPoolExecutor(max_workers=2) as workers:
        found = dict(workers.map(obtain, specification["files"]))
    data.files.save(sources, found)


def packets(raw, symbols, log):
    by_loc = {}
    tail = b""
    number = 0
    while block := raw.read(1 << 20):
        buf = tail + block
        end = len(buf)
        pos = 0
        while pos + 2 <= end:
            n = LENGTH(buf, pos)[0]
            if n < 11 or n > 200:
                raise ValueError("Invalid Nasdaq ITCH record length")
            start = pos + 2
            if start + n > end:
                break
            row = number
            number += 1
            pos = start + n
            kind = chr(buf[start])
            loc = LENGTH(buf, start + 1)[0]
            if kind == "R":
                if n != SCHEMA["R"]:
                    raise ValueError("Unexpected stock directory schema")
                symbol = buf[start + 11 : start + 19].decode("ascii").rstrip()
                if symbol in symbols:
                    if loc in by_loc and by_loc[loc] != symbol:
                        raise ValueError("Stock locate changed")
                    by_loc[loc] = symbol
                continue
            if loc in by_loc and kind in SCHEMA:
                if n != SCHEMA[kind]:
                    raise ValueError(f"Unexpected {kind} length {n}")
                yield row, by_loc[loc], kind, buf[start:pos]
        tail = buf[pos:]
    if tail:
        raise ValueError("Exchange archive ends inside a framed record")
    log["all_framed_messages"] = number
    log["located_symbols"] = sorted(by_loc.values())


def reconstruct(records, counters):
    orders = {}
    previous = {}
    for row, symbol, kind, msg in records:
        log = counters.setdefault(symbol, Counter())
        log["messages_" + kind] += 1
        t = int.from_bytes(msg[5:11], "big")
        oid = U64(msg, 11)[0]
        if kind in ("A", "F"):
            if msg[24:32].decode("ascii").rstrip() != symbol:
                raise ValueError("Stock directory and add symbol disagree")
            side = {66: 1, 83: -1}[msg[19]]
            if (symbol, oid) in orders:
                raise ValueError("Active order ID was reused")
            orders[symbol, oid] = [side, U32(msg, 32)[0], U32(msg, 20)[0], t, t, None]
            continue
        if kind == "P":
            price = U32(msg, 32)[0]
            if price > 0 and U32(msg, 20)[0] > 0:
                previous[symbol] = price
            continue
        key = (symbol, oid)
        active = orders.get(key)
        if active is None:
            log["unknown_reference_" + kind] += 1
            continue
        side, limit, remaining, birth, root, first = active
        if kind in ("D", "U"):
            del orders[key]
            if kind == "U":
                new = U64(msg, 19)[0]
                if (symbol, new) in orders:
                    raise ValueError("Replacement ID already active")
                orders[symbol, new] = [
                    side,
                    U32(msg, 31)[0],
                    U32(msg, 27)[0],
                    t,
                    root,
                    None,
                ]
            continue
        qty = U32(msg, 19)[0]
        if qty <= 0 or qty > remaining:
            raise ValueError("Invalid cancelled or filled quantity")
        active[2] -= qty
        if kind in ("E", "C"):
            if first is None:
                active[5] = t
            printable = kind == "E" or msg[31:32] == b"Y"
            price = limit if kind == "E" else U32(msg, 32)[0]
            if printable:
                if price != limit:
                    log["different_execution_price"] += 1
                prev = previous.get(symbol)
                previous[symbol] = price
                yield (
                    symbol,
                    data.Fill(row, t, oid, side, price, qty, prev, first, birth, root),
                )
            else:
                log["nonprintable_executions"] += 1
        if active[2] == 0:
            del orders[key]


def extract(sources=SOURCES, result=EXTRACT, prefix="itch", specification=None):
    manifest = data.files.load(sources)
    specification = registered() if specification is None else specification
    products = {}
    from dataclasses import astuple

    for venue, source in manifest.items():
        path = archive_file(source)
        if digest(path) != source["sha256"]:
            raise ValueError("Raw ITCH hash mismatch")
        to = extracted_file(venue, prefix)
        temp = to.with_name(to.name + ".partial")
        log = {}
        by_symbol = {}
        with (
            gzip.open(path, "rb") as raw,
            temp.open("wb") as file,
            gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as packed,
            TextIOWrapper(packed, encoding="ascii", newline="") as stream,
        ):
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            tracked = set(specification["symbols"])
            for symbol, fill in reconstruct(packets(raw, tracked, log), by_symbol):
                writer.writerow((symbol, *astuple(fill)))
        temp.replace(to)
        products[venue] = dict(
            file=to.name,
            sha256=digest(to),
            source_sha256=source["sha256"],
            coverage=log,
            by_symbol=by_symbol,
        )
        print(venue, log, flush=True)
    data.files.save(result, products)


def held(result=EXTRACT, prefix="itch", specification=None):
    specification = registered() if specification is None else specification
    output = {}
    for venue, meta in data.files.load(result).items():
        path = extracted_file(venue, prefix)
        if digest(path) != meta["sha256"]:
            raise ValueError("Derived executions have changed")
        for k in specification["symbols"]:
            output[f"{venue}/{k}"] = []
        with gzip.open(path, "rt", encoding="ascii", newline="") as src:
            rows = csv.reader(src)
            if tuple(next(rows)) != HEADER:
                raise ValueError("Changed execution columns")
            for symbol, *values in rows:
                fill = data.Fill(*(None if v == "" else int(v) for v in values))
                if data.NOON <= fill.time <= data.CLOSE:
                    output[f"{venue}/{symbol}"].append(fill)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    if parser.parse_args().fetch:
        fetch()
    else:
        extract()
