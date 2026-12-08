"""Freeze two additional official index archives and replay same-month growth across releases."""

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import re

import openpyxl
import fetch_data
import quantlib_calendar_data as files
import receipt_order_model as model

PROTOCOL = model.PROTOCOL.parent / "teaching_protocol.json"
MANIFEST = PROTOCOL.parent / "teaching_sources.json"
SERIES = {
    "cpi": (
        "cpiQvMd.xlsx",
        "CPI",
        r"(\d\d)Q([1-4])",
        "9659566E92130D1A394C7FEDB6EC4115",
    ),
    "production": (
        "iptMvMd.xlsx",
        "IPT",
        r"(\d\d)M(\d{1,2})",
        "71A0CD9AD2C8828F0B041196CBFB7E5E",
    ),
}
THRESHOLDS = (-5000, -2500, 0, 1000, 2500, 5000, 10000)


def freeze():
    pinned = files.load(MANIFEST) if MANIFEST.exists() else {}
    out = {}
    for group, (filename, _, _, upstream) in SERIES.items():
        url = f"{fetch_data.FED}{filename}?hash={upstream}&sc_lang=en"
        item = fetch_data.download(filename, url, pinned.get(group))
        out[group] = item
        print(
            "Official archive",
            filename,
            item["source_bytes"],
            item["file_sha256"][:16],
            flush=True,
        )
    files.save(MANIFEST, out)


def month_id(s):
    m = re.fullmatch(r"(\d{4}):(\d{1,2})", str(s).strip())
    if not m or not 1 <= int(m[2]) <= 12:
        raise ValueError(f"Unexpected observation month {s!r}")
    return 12 * int(m[1]) + int(m[2]) - 1


def vintage_id(name, prefix, pattern):
    g = re.fullmatch(prefix + pattern, str(name).strip(), re.I)
    if not g:
        return None
    year = int(g[1])
    year += 1900 if year >= 50 else 2000
    p = int(g[2])
    if prefix == "CPI":
        month = 3 * p - 1
    elif 1 <= p <= 12:
        month = p
    else:
        raise ValueError(f"Unexpected vintage month {p}")
    return 12 * year + month - 1


def growth(previous, current):
    return round(Fraction(1_000_000 * (current - previous), previous))


def load_vintages(group):
    manifest = files.load(MANIFEST)
    filename, prefix, pat, _ = SERIES[group]
    source = fetch_data.RAW / filename
    if files.sha(source.read_bytes()) != manifest[group]["file_sha256"]:
        raise ValueError("Official index archive differs from frozen digest")
    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        labels = next(rows)
        columns = []
        for i, label in enumerate(labels[1:], 1):
            vid = vintage_id(label, prefix, pat)
            if vid is not None and 1994 * 12 <= vid <= 2026 * 12 + 10:
                columns.append((vid, i, str(label)))
        if not columns or [a[0] for a in columns] != sorted({a[0] for a in columns}):
            raise ValueError("Missing, duplicate or unordered official vintage columns")
        histories = [{} for _ in columns]
        for row in rows:
            if not row[0]:
                continue
            period = month_id(row[0])
            for (_, i, _), history in zip(columns, histories, strict=True):
                value = row[i] if i < len(row) else None
                if type(value) in (int, float):
                    v = Fraction(Decimal(str(value)))
                    if v > 0:
                        history[period] = v
    finally:
        book.close()
    return columns, histories


def windows(summary, widths=(7, 9), offsets=(0, 3, 6, 9)):
    for group in SERIES:
        columns, histories = load_vintages(group)
        meta = Counter()
        meta["loaded_vintages"] = len(columns)
        received = []
        for j in range(1, len(columns)):
            old_date, _, old_name = columns[j - 1]
            new_date, _, new_name = columns[j]
            if new_date < 1995 * 12:
                continue
            meta["consecutive_available_vintage_pairs"] += 1
            meta["publication_gaps"] += new_date - old_date != (
                3 if group == "cpi" else 1
            )
            old, new = histories[j - 1 : j + 1]
            if not old or not new:
                meta["empty_pair"] += 1
                meta["incomplete_windows"] += len(widths) * len(offsets)
                continue
            end = max(old)
            available = False
            for n in widths:
                for lag in offsets:
                    months = range(end - lag - n, end - lag + 1)
                    if not all(t in old and t in new for t in months):
                        meta["incomplete_windows"] += 1
                        continue
                    x, y = (
                        tuple(growth(series[t - 1], series[t]) for t in months[1:])
                        for series in (old, new)
                    )
                    available = True
                    meta["windows"] += 1
                    meta["changed_growth_windows"] += x != y
                    meta["changed_growth_cells"] += sum(
                        a != b for a, b in zip(x, y, strict=True)
                    )
                    key = f"{old_name}->{new_name}/{n}/{lag}"
                    yield model.Ordered(key, group, x, y, (1,) * n, count=2), THRESHOLDS
            meta["eligible_pairs"] += available
            if available:
                received.append(new_name)
        summary[group] = dict(
            meta,
            first_eligible_vintage=received[0] if received else None,
            last_eligible_vintage=received[-1] if received else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    cmd = parser.parse_args()
    if cmd.fetch:
        freeze()
