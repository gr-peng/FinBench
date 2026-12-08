"""Align GDP source snapshots by their original release dates and reference-quarter keys."""

import csv
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
import re
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter

import vintage_probe_writer as files
import vintage_regime_experiment as growth
import vintage_probe_uk as uk

MANIFEST = files.PROTOCOL.with_name("vintage_paired_sources.json")
RAW = growth.archives.vint.RAW


@dataclass(frozen=True)
class Observation:
    value: Decimal
    location: str


@dataclass
class Archive:
    release: str
    axes: tuple
    series: dict
    trim: bool


def verify(entry):
    path = RAW / entry["file"]
    if path.stat().st_size != entry["bytes"] or growth.archives.vint.codec.itch.digest(path) != entry["sha256"]:
        raise ValueError("Snapshot differs from recorded official copy")
    return path


def quarter(text):
    match = re.fullmatch(r"((?:19|20)\d\d) Q([1-4])", text)
    if match is None:
        return None
    return int(match[1]) * 4 + int(match[2]) - 1


def period_name(k):
    return f"{k // 4}Q{k % 4 + 1}"


def triangle(meta):
    path = verify(meta)
    with ZipFile(path) as archive:
        workbook = BytesIO(archive.read("ABMI - Quarterly GDP at Market Prices.xlsx"))
    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        if meta["edition_label"] not in book["Cover Sheet"]["A5"].value:
            raise ValueError("Triangle cover page names a different release")
        ws = book["triangle"]
        rows = list(ws.values)
        if rows[3][0] != "Relating to Period" or rows[-1][0] != "Latest Estimate":
            raise ValueError("Triangle schema changed")
        dates = tuple(uk.release_month(row[0]) for row in rows[7:-1])
        if any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError("Triangle dates must strictly increase")
        series = {}
        for col, label in enumerate(rows[3][1:], 1):
            ref = quarter(label)
            if ref is None:
                raise ValueError("Triangle reference period label is missing")
            col_letter = get_column_letter(col + 1)
            series[period_name(ref)] = {
                date: Observation(val, f"triangle!{col_letter}{i}")
                for i, (date, row) in enumerate(zip(dates, rows[7:-1]), 8)
                if (val := growth.archives.vint.value(row[col])) is not None
            }
        return Archive(meta["date"], dates, series, True)
    finally:
        book.close()


def qna(meta):
    path = verify(meta)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if (rows[1] != ["CDID", "IHYQ"] or rows[2] != ["Source dataset ID", "QNA"]
            or rows[5] != ["Release date", meta["edition_label"]]):
        raise ValueError("IHYQ series or source edition differs")
    cells = {}
    for i, row in enumerate(rows, 1):
        if len(row) != 2:
            raise ValueError("Wrong ONS CSV row width")
        ref = quarter(row[0])
        if ref is None or not 1997 * 4 <= ref <= 2026 * 4 + 1 or not row[1]:
            continue
        value = Decimal(row[1])
        if not value.is_finite() or ref in cells:
            raise ValueError("Missing or duplicate quarterly value")
        cells[ref] = Observation(value, f"{path.name}:{i}")
    dates = tuple(sorted(cells))
    if any(b != a + 1 for a, b in zip(dates, dates[1:])):
        raise ValueError("Noncontiguous quarterly IHYQ rows")
    return Archive(meta["date"], dates, {"IHYQ": cells}, False)


def align(left, right):
    stats = dict(numeric_keys_in_both=0, changed_keys=0, new_keys=0, removed_keys=0)
    witnesses = []
    for name in sorted(set(left.series) | set(right.series)):
        a, b = left.series.get(name, {}), right.series.get(name, {})
        stats["new_keys"] += len(b.keys() - a.keys())
        stats["removed_keys"] += len(a.keys() - b.keys())
        for k in sorted(a.keys() & b.keys()):
            stats["numeric_keys_in_both"] += 1
            if a[k].value != b[k].value:
                stats["changed_keys"] += 1
                if len(witnesses) < 12:
                    witnesses.append(dict(series=name, key=k, old_value=str(a[k].value),
                                          new_value=str(b[k].value), old_cell=a[k].location,
                                          new_cell=b[k].location))
    return dict(**stats, witnesses=witnesses)


def panel_sources():
    meta = files.files.load(MANIFEST)
    editions = [triangle(t) for t in meta["triangles"]]
    for ep in editions[:-1]:
        yield "triangle", ep, editions[-1]
    current = [qna(t) for t in meta["qna"]]
    for a, b in zip(current, current[1:]):
        yield "qna", a, b
