"""Construct caller-independent windows and keep workbook provenance for revision queries."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import re

import openpyxl
from openpyxl.utils import get_column_letter

import market_origin_vintage_transfer as vint
from vintage_probe_writer import PROTOCOL, files

MANIFEST = PROTOCOL.with_name("vintage_probe_eurostat.json")
GAPS = tuple(files.load(PROTOCOL)["gaps"])


@dataclass
class Panel:
    periods: dict = field(default_factory=lambda: defaultdict(Counter))
    witnesses: dict = field(default_factory=dict)

    def patterns(self):
        result = Counter()
        for hist in self.periods.values():
            result.update(hist)
        return result

    def add(self, period, levels, locations):
        start = next((k for k, v in enumerate(levels) if v is not None), None)
        if start is None or start == 0:
            return
        stop = start
        while stop < min(start + 13, len(levels)) and levels[stop] is not None:
            stop += 1
        for i in range(start + 1, stop):
            for g in GAPS:
                if i + g >= stop:
                    continue
                window = levels[i:i + g + 1]
                different = sum((x != window[-1]) << pos for pos, x in enumerate(window[:-1]))
                self.periods[period][g, different] += 1
                if different and not different & 1 and str(g) not in self.witnesses:
                    self.witnesses[str(g)] = dict(period=period, locations=locations[i:i + g + 1],
                                                  levels=[str(x) for x in window])

    def coverage(self):
        hist = self.patterns()
        return dict(periods=len(self.periods), intervals=hist.total(),
                    equal_endpoints=sum(n for (_, m), n in hist.items() if not m & 1),
                    reversions=sum(n for (_, m), n in hist.items() if m and not m & 1),
                    reversion_periods=sum(any(m and not m & 1 for _, m in hist) for hist in self.periods.values()),
                    witnesses=self.witnesses)


def philadelphia(series, years):
    panel = Panel()
    for period, row, cells, _, sheet in vint.archive_rows(series, *years):
        values = list(map(vint.value, cells))
        locations = [f"{sheet}!{get_column_letter(k + 2)}{row}" for k in range(len(cells))]
        panel.add(period, values, locations)
    return panel


def eurostat(code):
    meta = files.load(MANIFEST)
    panel = meta["panels"][code]
    path = vint.RAW / panel["file"]
    if path.stat().st_size != panel["bytes"] or vint.codec.itch.digest(path) != panel["sha256"]:
        raise ValueError("Eurostat workbook differs from snapshot")
    w = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        if w["Index"]["B2"].value != meta["snapshot_label"]:
            raise ValueError("Eurostat archive release differs")
        sheet = w[meta["sheet"]]
        rows = list(sheet.rows)
        if tuple(c.value for c in rows[3][:3]) != ("Release", "Event", "Publication"):
            raise ValueError("Unrecognized Eurostat revision triangle")
        as_of = datetime.strptime(meta["snapshot_label"].split(",")[0], "%d/%m/%Y")
        previous_date = None
        keep = []
        for rownum, row in enumerate(rows[4:], 5):
            label, _, date = (c.value for c in row[:3])
            if not isinstance(label, str) or not re.match(r"20\d{2}Q[1-4]", label):
                raise ValueError("Missing release identifier")
            ok = True
            if isinstance(date, datetime):
                ok = date <= as_of and (previous_date is None or date > previous_date)
                if ok:
                    previous_date = date
                elif date <= as_of and rownum != 220:
                    raise ValueError("Undocumented release date inversion")
            keep.append(ok)
        panels = {name: Panel() for name in ("stored", "display", "published_stored", "published_display")}
        for col, head in enumerate(rows[3][3:], 3):
            period = head.value
            if not isinstance(period, str) or not re.fullmatch(r"20\d\dQ[1-4]", period):
                raise ValueError("Missing reference period")
            if period < panel["first_reference_period"]:
                continue
            levels, display, locations = [], [], []
            for i, (row, ok) in enumerate(zip(rows[4:], keep), 5):
                cell = row[col]
                value = vint.value(cell.value) if ok else None
                if value is not None and cell.number_format != "0.0":
                    raise ValueError("Unexpected numerical display format")
                levels.append(value)
                display.append(value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) if value is not None else None)
                locations.append(f"{sheet.title}!{get_column_letter(col + 1)}{i}")
            for name, values in (("stored", levels), ("display", display)):
                panels[name].add(period, values, locations)
                if period >= panel["after_test_estimates"]:
                    panels["published_" + name].add(period, values, locations)
        return panels
    finally:
        w.close()


def datasets():
    panels = {"dev_cpi": philadelphia("CPI", (2000, 2019)),
              "us_cpi": philadelphia("CPI", (2020, 2023)),
              "us_gdp": philadelphia("GDP", (2020, 2023))}
    for code in ("eu", "ea"):
        for kind, panel in eurostat(code).items():
            panels[f"{code}/{kind}"] = panel
    return panels
