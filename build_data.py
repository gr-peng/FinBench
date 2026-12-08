"""Extract versioned numbers and period-selection controls from frozen sources."""

import collections
import datetime as dt
import gzip
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
TAGS = (
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "CostOfRevenue",
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "IncomeTaxExpenseBenefit",
)
DEV_FIRMS = {"AAPL", "MSFT", "PEP", "INTC", "XOM", "MCD", "KO", "IBM"}
PROBE_FIRMS = {"ORCL", "PFE", "CSCO", "CVX"}


def number(value):
    return format(Decimal(str(value)).normalize(), "f")


def key_for(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:18]


def row(at, period, value, ref):
    return {"at": at, "period": period, "value": number(value), "ref": ref}


def record(source, family, entity, metric, unit, period, entries, later, kind, split):
    return {
        "id": key_for(source, entity, metric, period, kind, entries[0]["at"]),
        "source": source,
        "family": family,
        "entity": entity,
        "metric": metric,
        "unit": unit,
        "period": period,
        "entries": entries,
        "later": later,
        "kind": kind,
        "split": split,
    }


def macro_split(first, later, obs_year):
    if first >= "2000" and later < "2012" and obs_year < 2012:
        return "probe"
    if first >= "2013" and later < "2019" and 2012 <= obs_year < 2019:
        return "incident"
    if first >= "2020" and later < "2025" and 2019 <= obs_year < 2025:
        return "holdout"


def fed_records(name, family):
    workbook = openpyxl.load_workbook(RAW / name, read_only=True, data_only=True)
    sheet = workbook.active
    rows = iter(sheet.values)
    header = next(rows)
    vintages = []
    for field in header[1:]:
        match = re.fullmatch(r"[A-Za-z]+(\d\d)Q([1-4])", field)
        year, qtr = map(int, match.groups())
        vintages.append(f"{1900 + year if year >= 65 else 2000 + year}-Q{qtr}")
    previous = None
    result = []
    for sheet_row, values in enumerate(rows, 2):
        period = str(values[0])
        raw = values[1:]
        series = []
        for col, val in enumerate(raw):
            if not isinstance(val, (int, float)):
                series.append(None)
            elif family == "ruc":
                series.append(number(val))
            elif previous and isinstance(previous[col], (int, float)) and previous[col] != 0:
                g = (Decimal(str(val)) / Decimal(str(previous[col])) - 1) * 100
                series.append(number(g.quantize(Decimal("0.0001"))))
            else:
                series.append(None)
        previous = raw
        if not re.match(r"^\d{4}:", period):
            continue
        y = int(period[:4])
        for i in range(len(vintages) - 2):
            a, b, c = series[i : i + 3]
            if a is None or b is None or a == b or b != c:
                continue
            cut, change, later = vintages[i : i + 3]
            split = macro_split(cut, later, y)
            if not split or not y <= int(cut[:4]) <= y + 3:
                continue

            def cell(j):
                col = openpyxl.utils.get_column_letter(j + 2)
                address = f"{col}{sheet_row}"
                if family != "ruc":
                    address += f"/{col}{sheet_row-1}"
                return f"{name}#{sheet.title}!{address}"

            entries = [row(vintages[j], period, series[j], cell(j)) for j in (i, i + 1, i + 2)]
            result.append(
                record(
                    "Philadelphia Fed",
                    family,
                    "US",
                    sheet.title,
                    "percentage points" if family == "ruc" else "percent QoQ",
                    period,
                    entries,
                    later,
                    "revision",
                    split,
                )
            )
            break
    workbook.close()
    return result


def sec_split(firm, first, later):
    if firm in PROBE_FIRMS and "2008" <= first and later < "2012":
        return "probe"
    if firm in DEV_FIRMS and "2013" <= first and later < "2019":
        return "incident"
    if firm not in DEV_FIRMS | PROBE_FIRMS and "2020" <= first and later < "2025":
        return "holdout"


def next_day(date):
    return (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()


def sec_records(path, split_for=sec_split):
    firm = path.name.split(".")[0]
    data = json.loads(gzip.decompress(path.read_bytes()))
    result = []
    for tag in TAGS:
        facts = data["facts"]["us-gaap"].get(tag, {}).get("units", {}).get("USD", [])
        by_period = collections.defaultdict(lambda: collections.defaultdict(dict))
        by_filing = collections.defaultdict(lambda: collections.defaultdict(dict))
        for fact in facts:
            if fact["form"] not in {"10-Q", "10-Q/A", "10-K", "10-K/A"} or "start" not in fact:
                continue
            start, end, at = fact["start"], fact["end"], fact["filed"]
            if not "2007" <= at < "2025" or end > at:
                continue
            period = start + "/" + end
            val = number(fact["val"])
            by_period[period][at][val] = fact["accn"]
            by_filing[(at, fact["accn"], end)][start][val] = period
        for period, releases in by_period.items():
            # Ambiguous same-day reports are excluded, rather than resolved by file order.
            if any(len(vals) != 1 for vals in releases.values()):
                continue
            entries = [
                row(at, period, next(iter(vals)), next(iter(vals.values())))
                for at, vals in sorted(releases.items())
            ]
            for i, (old, new) in enumerate(zip(entries, entries[1:])):
                later = next_day(new["at"])
                split = split_for(firm, old["at"], later)
                if old["value"] == new["value"] or not split:
                    continue
                if i + 2 < len(entries) and entries[i + 2]["at"] <= later:
                    continue
                result.append(
                    record(
                        "SEC",
                        "filings",
                        firm,
                        tag,
                        "USD",
                        period,
                        [old, new],
                        later,
                        "revision",
                        split,
                    )
                )
                break
        for (at, accession, end), starts in by_filing.items():
            later = next_day(at)
            split = split_for(firm, at, later)
            if not split or any(len(vals) != 1 for vals in starts.values()):
                continue
            enddate = dt.date.fromisoformat(end)
            lengths = {s: (enddate - dt.date.fromisoformat(s)).days for s in starts}
            quarters = [s for s, d in lengths.items() if 75 <= d <= 105]
            cumulative = [s for s, d in lengths.items() if 155 <= d <= 290]
            if len(quarters) != 1 or len(cumulative) != 1:
                continue
            values = [
                row(at, s + "/" + end, next(iter(starts[s])), accession)
                for s in [cumulative[0], quarters[0]]
            ]
            if values[0]["value"] == values[1]["value"] or later in by_period[values[1]["period"]]:
                continue
            result.append(
                record(
                    "SEC",
                    "filings",
                    firm,
                    tag,
                    "USD",
                    values[1]["period"],
                    values,
                    later,
                    "duration",
                    split,
                )
            )
    return result


def main():
    sources = json.loads((DATA / "sources.json").read_text())
    for entry in sources:
        actual = hashlib.sha256((RAW / entry["file"]).read_bytes()).hexdigest()
        if actual != entry["file_sha256"]:
            raise ValueError(f"Snapshot mismatch: {entry['file']}")
    records = fed_records("rucQvMd.xlsx", "ruc") + fed_records("ROUTPUTQvQd.xlsx", "gdp")
    for path in sorted(RAW.glob("*.json.gz")):
        records.extend(sec_records(path))
    records.sort(key=lambda r: r["id"])
    if len(records) != len({r["id"] for r in records}):
        raise ValueError("Duplicate records")
    (DATA / "records.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    )
    counts = collections.Counter((r["split"], r["family"], r["kind"]) for r in records)
    for group, n in sorted(counts.items()):
        print(*group, n)


if __name__ == "__main__":
    main()
