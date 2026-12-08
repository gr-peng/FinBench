"""Score automatic recompilation of evidence checks when GDP sign categories change."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from io import BytesIO
import re
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter

import vintage_probe_data as archives
import vintage_probe_uk as uk
import vintage_probe_writer as writer
import vintage_regime_monitor as monitor

PROTOCOL = writer.PROTOCOL.with_name("vintage_regime_protocol.json")
MANIFEST = writer.PROTOCOL.with_name("vintage_regime_ons.json")
OUT = writer.OUT / "vintage_regime_evaluation.json"
SEAL = writer.OUT / "vintage_regime_sha256.json"
GAPS = (2, 4, 8)
FEES = (2, 4, 20)
METHODS = ("full", "project_binary", "invalidate", "ascending", "midpoint", "greedy", "minimum")


def ons():
    meta = writer.files.load(MANIFEST)
    path = archives.vint.RAW / meta["file"]
    if path.stat().st_size != meta["bytes"] or archives.vint.codec.itch.digest(path) != meta["sha256"]:
        raise ValueError("ONS growth triangle differs from registered snapshot")
    with ZipFile(path) as archive:
        data = BytesIO(archive.read(meta["member"]))
    book = openpyxl.load_workbook(data, read_only=True, data_only=True)
    try:
        sheet = book[meta["sheet"]]
        rows = list(sheet.values)
        head = rows[3]
        if head[0] != "Relating to Period" or rows[-1][0] != "Latest Estimate":
            raise ValueError("Unrecognized ONS workbook shape")
        dates = [uk.release_month(r[0]) for r in rows[7:-1]]
        if dates[-1] != 2026 * 12 + 9 or any(b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("Unrecognized ONS publication calendar")
        for col, period in enumerate(head[1:], 1):
            if not isinstance(period, str) or not re.fullmatch(r"(?:19|20)\d\d Q[1-4]", period):
                raise ValueError("Malformed ONS reference period")
            values = [archives.vint.value(r[col]) for r in rows[7:-1]]
            yield period.replace(" ", ""), sheet.title, col + 1, 8, values
    finally:
        book.close()


def eurostat(code, display):
    meta = writer.files.load(archives.MANIFEST)
    doc = meta["panels"][code]
    path = archives.vint.RAW / doc["file"]
    if archives.vint.codec.itch.digest(path) != doc["sha256"]:
        raise ValueError("Eurostat revision triangle differs")
    edition = datetime.strptime(meta["snapshot_label"].split(",")[0], "%d/%m/%Y")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book[meta["sheet"]]
        rows = list(sheet.rows)
        for col, head in enumerate(rows[3][3:], 3):
            period = head.value
            if period < doc["after_test_estimates"]:
                continue
            values = []
            for rownum, row in enumerate(rows[4:], 5):
                date = row[2].value
                present = rownum != 220 and (not isinstance(date, datetime) or date <= edition)
                value = archives.vint.value(row[col].value) if present else None
                if display and value is not None:
                    if row[col].number_format != "0.0":
                        raise ValueError("Unrecognized Eurostat display accuracy")
                    value = value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                values.append(value)
            yield period, sheet.title, col + 1, 5, values
    finally:
        book.close()


def histories(source):
    patterns, eventful, witnesses, periods = defaultdict(Counter), defaultdict(set), {}, defaultdict(set)
    for period, sheet, col, row, values in source:
        year = int(period[:4])
        if year > 2025:
            continue
        panel = "2024_25" if year >= 2024 else "through_2023"
        start = next((i for i, v in enumerate(values) if v is not None), None)
        if not start:
            continue
        stop = next((i for i in range(start, len(values)) if values[i] is None), len(values))
        stop = min(stop, start + 13)
        for i in range(start, stop):
            for g in GAPS:
                if i + g >= stop:
                    continue
                xs = values[i:i + g + 1]
                word = tuple(0 if x < 0 else 2 if x > 0 else 1 for x in xs)
                patterns[panel][word] += 1
                periods[panel].add(period)
                if monitor.actual(word, 0):
                    eventful[panel].add(period)
                binary = tuple(int(v != 0) for v in word)
                if monitor.actual(word, 0) != monitor.actual(binary, 0) and panel not in witnesses:
                    witnesses[panel] = dict(period=period, growth=[str(v) for v in xs],
                                            cells=[f"{sheet}!{get_column_letter(col)}{row + i + j}"
                                                   for j in range(g + 1)])
    return patterns, periods, eventful, witnesses


@lru_cache(maxsize=65536)
def score_one(world, a, q, fee, method):
    if method != "minimum":
        return monitor.simulator(world, a, q, fee, method)
    reads = monitor.minimum(world, a, q)
    return dict(requests=1, cost=min(reads, fee), cells=reads if reads <= fee else 0,
                full=int(reads > fee), free=int(reads == 0), wrong=0, unsupported=0)


def score(source):
    groups, periods, eventful, witnesses = histories(source)
    result = {}
    for name, patterns in groups.items():
        totals = defaultdict(Counter)
        for ternary, n in patterns.items():
            binary = tuple(int(x != 0) for x in ternary)
            for a, world in ((2, binary), (3, ternary)):
                for q in (0, 2):
                    for fee in FEES:
                        for method in METHODS:
                            key = f"{a}/{q}/{fee}/{method}"
                            for metric, amount in score_one(world, a, q, fee, method).items():
                                totals[key][metric] += n * amount
        result[name] = dict(periods=len(periods[name]), eventful_periods=len(eventful[name]),
                            intervals=patterns.total(), witness=witnesses.get(name), policies=totals)
    return result


def run():
    test = monitor.verify()
    sources = {"ons": score(ons())}
    for code in ("eu", "ea"):
        for display in (False, True):
            sources[code + ("/display" if display else "/stored")] = score(eurostat(code, display))
    writer.files.save(OUT, dict(covered_observations=test, sources=sources))
    return len(sources), sum(test.values())


def signatures():
    paths = [OUT, PROTOCOL, MANIFEST, archives.MANIFEST,
             archives.vint.RAW / writer.files.load(MANIFEST)["file"],
             *(archives.vint.RAW / x["file"] for x in writer.files.load(archives.MANIFEST)["panels"].values()),
             writer.ROOT / "vintage_regime_experiment.py", writer.ROOT / "vintage_regime_monitor.py"]
    return {str(p.relative_to(writer.ROOT)): archives.vint.codec.itch.digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    n, s = run()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Regime reference already exists")
        writer.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writer.files.load(SEAL):
        raise ValueError("Regime replay differs")
    print(f"Verified {s} partial histories and scored {n} vintage panels")
