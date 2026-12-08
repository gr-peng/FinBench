"""Replay cross-company balance rankings at the close of each observed SEC filing day."""

import gzip
import json
from collections import defaultdict
from decimal import Decimal

import quantlib_calendar_data as files
from rank_transfer_data import Window

TAGS = ("Assets", "CashAndCashEquivalentsAtCarryingValue")
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}


def extract(tags=TAGS):
    raw = files.ROOT.parent / "raw"
    sources = files.load(raw.parent / "rank_transfer" / "companyfacts_sources.json")
    days = {tag: defaultdict(lambda: defaultdict(set)) for tag in tags}
    count = 0
    for identifier, manifest in sorted(
        sources.items(), key=lambda pair: pair[1]["file"]
    ):
        path = raw / manifest["file"]
        content = path.read_bytes()
        company = json.loads(gzip.decompress(content))
        if files.sha(content) != manifest["sha256"] or int(company["cik"]) != int(
            identifier
        ):
            raise ValueError("Companyfacts file differs from its manifest")
        cik = int(company["cik"])
        for tag in tags:
            fact = company["facts"]["us-gaap"].get(tag, {})
            for row in fact.get("units", {}).get("USD", []):
                filed, end = row.get("filed", ""), row.get("end", "")
                if (
                    row.get("form") not in FORMS
                    or "start" in row
                    or not end
                    or not end <= filed <= "2026-11-30"
                ):
                    continue
                val = Decimal(str(row["val"]))
                if val != val.to_integral_value():
                    raise ValueError("Non-integral dollar balance")
                days[tag][filed][cik, end].add(int(val))
                count += 1
    return days, sources, count


def replay(days, min_size=8, first_date="2020-01-01"):
    for tag, dates in days.items():
        latest = {}
        before = {}
        for filed, updates in sorted(dates.items()):
            for (cik, end), values in sorted(updates.items()):
                if cik not in latest or end >= latest[cik][0]:
                    latest[cik] = (
                        end,
                        next(iter(values)) if len(values) == 1 else None,
                    )
            after = {cik: v for cik, (end, v) in latest.items() if v is not None}
            if (
                filed >= first_date
                and len(before) >= min_size
                and len(after) >= min_size
            ):
                yield Window(filed, len(before), 0, "all_filers", tag, before, after)
            before = after
