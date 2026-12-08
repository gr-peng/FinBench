"""Transfer frozen evidence writers from exchange orders to quarterly GDP and CPI vintages."""

from collections import Counter
from decimal import Decimal
import re

import openpyxl

import market_origin_codec as codec
import market_origin_codec_repair as edits
import market_origin_unseen_calls as packed
from market_origin_codec import mem

PROTOCOL = mem.data.origin.data.BASE / "origin_vintage_transfer_protocol.json"
OUT = mem.RESULTS / "origin_vintage_transfer.json"
RAW = codec.itch.fetch_data.RAW
BASE = RAW.parent
MANIFESTS = (
    BASE / "sources.json",
    BASE / "receipt_discovery" / "teaching_sources.json",
)
NAMES = {"GDP": "ROUTPUTQvQd.xlsx", "CPI": "cpiQvMd.xlsx"}
AGES = (1, 4, 12)
CODES = tuple(
    (s, b)
    for s in ("root", "physical")
    for b in ("unused", "equal", "root_quarter", "physical_quarter")
)


def value(level):
    if type(level) not in (int, float):
        return None
    v = Decimal(str(level))
    return v if v.is_finite() else None


def history(cells, vintages):
    first = None
    latest = None
    previous = None
    snapshots = {}
    for i, level in enumerate(cells):
        cell = value(level)
        if first is None:
            if cell is None:
                continue
            if i == 0:
                return {}, "left_truncated"
            first = latest = i
        elif cell is None:
            return snapshots, "gap"
        elif cell != previous:
            latest = i
        previous = cell
        age = i - first
        if age in AGES:
            snapshots[age] = (vintages[first], vintages[latest], vintages[i], str(cell))
        if age == max(AGES):
            break
    return snapshots, "complete" if len(snapshots) == len(AGES) else "insufficient"


def ordinal(header):
    m = re.fullmatch(r"[A-Z]+(\d{2})Q([1-4])", header)
    if not m:
        raise ValueError("Unknown Philadelphia vintage column")
    y = int(m[1])
    return (1900 + y if y >= 65 else 2000 + y) * 4 + int(m[2]) - 1


def archive_rows(series, year_min, year_max):
    manifest = mem.data.files.load(MANIFESTS[1] if series == "CPI" else MANIFESTS[0])
    docs = manifest if isinstance(manifest, list) else list(manifest.values())
    item = next(x for x in docs if x["file"] == NAMES[series])
    path = RAW / NAMES[series]
    if codec.itch.digest(path) != item["file_sha256"]:
        raise ValueError("Changed vintage workbook")
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(w.active.values)
        _, *headers = next(rows)
        times = tuple(map(ordinal, headers))
        if any(b != a + 1 for a, b in zip(times, times[1:])):
            raise ValueError("Non-contiguous vintage columns")
        for row, (period, *cells) in enumerate(rows, 2):
            if not isinstance(period, str) or not re.fullmatch(
                r"\d{4}:(?:Q[1-4]|0[1-9]|1[012])", period
            ):
                continue
            if year_min <= int(period[:4]) <= year_max:
                yield period, row, cells, times, w.active.title
    finally:
        w.close()


def load(series):
    data = {}
    coverage = Counter()
    for period, _, cells, times, _ in archive_rows(series, 2000, 2019):
        snapshots, status = history(cells, times)
        if period in data:
            raise ValueError("Duplicate observation period")
        data[period] = snapshots
        coverage[status] += 1
    return data, coverage


def fixed(rows):
    out = {}
    prevalence = {}
    for age in AGES:
        seen = Counter()
        scores = {}
        for snapshots in rows.values():
            if age not in snapshots:
                continue
            r, b, t, _ = snapshots[age]
            c = t // 4 * 4
            known = (c, t - 1, t - 4)
            cut = sorted(set(known))
            encoded = packed.pack_at(cut, b, r)
            seen["snapshots"] += 1
            seen["strictly_revised"] += r < b
            for code in (*CODES, "four_bits", "two_times"):
                name = "/".join(code) if isinstance(code, tuple) else code
                record = (
                    codec.receipt(code, b, r, t, c) if isinstance(code, tuple) else None
                )
                for panel, qs in (
                    ("announced", known),
                    ("withheld", (t - 2, t - 3, t - 8)),
                ):
                    s = scores.setdefault(panel, {}).setdefault(name, Counter())
                    for q in qs:
                        for k in (0, 1):
                            truth = int((r if k else b) >= q)
                            if code == "two_times":
                                act = truth
                            elif code == "four_bits":
                                act = packed.unpack_at(cut, encoded, t, k, q)
                            else:
                                act = codec.answer(code, record, t, k, q)
                            s["requests"] += 1
                            s["reads"] += act == 2
                            s["wrong"] += act not in (2, truth)
                            if act not in (2, truth):
                                raise ValueError("Immutable-vintage certificate failed")
        out[str(age)] = scores
        prevalence[str(age)] = seen
    return dict(by_age=out, coverage=prevalence)


def stale(rows):
    counts = Counter()
    witness = None
    as_of_cache = {}
    for period, h in rows.items():
        if 1 not in h:
            continue
        root, old, first, initial_value = h[1]
        for age in (4, 12):
            if age not in h:
                continue
            r, b, t, x = h[age]
            counts["snapshots"] += 1
            counts["changed_revision_clock"] += b != old
            if (period, t) not in as_of_cache:
                as_of_cache[period, t] = (b, r)
                counts["as_of_reads"] += 1
            for q in (t - 2, t - 3, t - 8):
                for k in (0, 1):
                    pred = int((root if k else old) >= q)
                    true = int((r if k else b) >= q)
                    counts["followups"] += 1
                    counts["period_only_wrong"] += pred != true
                    counts["as_of_key_wrong"] += (
                        int(as_of_cache[period, t][k] >= q) != true
                    )
                    if pred != true and witness is None:
                        witness = dict(
                            period=period,
                            old_as_of=first,
                            new_as_of=t,
                            old_last_revision=old,
                            new_last_revision=b,
                            original_vintage=r,
                            query=q,
                            old_value=initial_value,
                            new_value=x,
                        )
    return dict(totals=counts, example=witness)


def run():
    parent = mem.data.files.load(codec.destination.FROZEN)
    children = mem.data.files.load(edits.FROZEN)
    frozen = {"calibrated": parent["development"]["chosen"]["all"]}
    frozen.update(
        {
            "initial/" + k: list(edits.as_code(p["source"]))
            for k, p in parent["programs"].items()
        }
    )
    frozen.update(
        {"revised/" + k: v["selected"] for k, v in children["decisions"].items()}
    )
    if any(tuple(c) not in CODES for c in frozen.values()):
        raise ValueError("A selected writer depends on a market-specific duration")
    results = {}
    for series in NAMES:
        rows, coverage = load(series)
        results[series] = dict(
            workbook=NAMES[series],
            state=coverage,
            fixed=fixed(rows),
            mutable=stale(rows),
        )
    mem.data.files.save(
        OUT,
        dict(
            frozen=frozen, series=results, protocol_sha256=codec.itch.digest(PROTOCOL)
        ),
    )
    print("Scored transfer to two archived vintage workbooks", flush=True)


if __name__ == "__main__":
    run()
