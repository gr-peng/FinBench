"""Real filed revenue witnesses for replaying EdgarTools revisions and source choices."""

import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import edgartools_history as history
import edgartools_replay as native
from fetch_data import FIRMS, RAW

OUT = native.OUT.with_name("edgartools_release_panel.json")
REVISIONS = tuple(history.REVISIONS)[1:]
RECENT = "2020-01-01"
WINDOWS = {"annual": (345, 380), "quarterly": (60, 120)}
SOURCES = (
    Path(__file__).resolve().parent / "data" / "edgartools" / "release_witnesses.json"
)


@dataclass(frozen=True)
class Filing:
    ticker: str
    accession: str
    period: str
    frames: dict
    expected: int
    source: str
    line: str


def period_match(duration, period):
    low, high = WINDOWS[period]
    return low <= duration <= high


def annual(ticker):
    filers = defaultdict(list)
    for tag, records in native.company_facts(ticker).items():
        for row in records:
            if row["form"] == "10-K" and row["filed"] >= RECENT and "start" in row:
                filers[row["accn"]].append((tag, row))
    for accession, records in sorted(filers.items()):
        end = max(row["end"] for _, row in records)
        frames = native.shape_facts(
            (tag, row) for tag, row in records if row["end"] == end
        )
        values = {
            int(row.numeric_value)
            for frame in frames.values()
            for row in frame.itertuples()
            if period_match(row.duration_days, "annual")
        }
        if len(values) == 1:
            yield Filing(
                ticker,
                accession,
                "annual",
                frames,
                values.pop(),
                "unambiguous SEC Companyfacts",
                "reported annual revenue",
            )


def cases():
    grouped = {}
    for ticker in (*FIRMS, "ALL", "PRU", "MET"):
        yearly = list(annual(ticker))[-6:]
        quarter = [
            Filing(t, a, p, frames, goal, s, "reported discrete quarterly revenue")
            for t, a, s, p, frames, goal in native.cohort((ticker,))
        ][-6:]
        for case in (*yearly, *quarter):
            grouped[case.accession, case.period] = case
    for row in json.loads(SOURCES.read_text()):
        ticker, accession, end = (row[k] for k in ("ticker", "accession", "end"))
        frames = native.from_filings(ticker, accession, end)
        case = Filing(
            ticker,
            accession,
            row["period"],
            frames,
            row["expected"],
            row["url"],
            row["line"],
        )
        if not any(
            int(r.numeric_value) == case.expected
            and period_match(r.duration_days, case.period)
            for frame in frames.values()
            for r in frame.itertuples()
        ):
            raise ValueError(
                f"Filing reference absent from matched accession {accession}"
            )
        grouped[accession, row["period"]] = case
    return tuple(
        sorted(
            grouped.values(),
            key=lambda case: (case.ticker, case.period, case.accession),
        )
    )


def evidence(frames, value, period):
    matches = []
    for tag, frame in frames.items():
        for row in frame.itertuples():
            if row.numeric_value == value:
                matches.append((tag.split(":", 1)[1], int(row.duration_days)))
    return {
        "value": value,
        "matching_windows": sorted({d for _, d in matches if period_match(d, period)}),
        "other_windows": sorted({d for _, d in matches if not period_match(d, period)}),
        "matching_tags": sorted({t for t, d in matches if period_match(d, period)}),
    }


async def capture(case):
    outputs = {}
    for revision in REVISIONS:
        helpers, source = history.REVISIONS[revision]
        tool = native.load_tool(helpers, case.frames, trends=native.SOURCE / source)
        result = await tool(
            case.ticker, concepts=["revenue"], period=case.period, periods=1
        )
        payload = result.get("trends", {}).get("revenue", {})
        values = payload.get("values", [])
        if len(values) > 1:
            raise ValueError("Expected at most one current report cell")
        value = int(values[0]["value"]) if values else None
        outputs[revision] = {
            **evidence(case.frames, value, case.period),
            "reported_period": values[0]["period"] if values else None,
        }
    in_scope = {
        int(row.numeric_value)
        for frame in case.frames.values()
        for row in frame.itertuples()
        if period_match(row.duration_days, case.period)
    }
    return {
        "ticker": case.ticker,
        "accession": case.accession,
        "period": case.period,
        "expected": case.expected,
        "source": case.source,
        "line": case.line,
        "in_scope_figures": len(in_scope),
        "maximum_in_scope": max(in_scope),
        "outputs": outputs,
    }


def verify_inputs():
    history.verify_history_sources()
    primary = {
        r["file"]: r["file_sha256"]
        for r in json.loads((RAW.parent / "sources.json").read_text())
    }
    for ticker in FIRMS:
        name = f"{ticker}.json.gz"
        if sha256((RAW / name).read_bytes()).hexdigest() != primary[name]:
            raise ValueError(f"Frozen revenue input changed: {name}")


def run():
    verify_inputs()

    async def capture_all():
        return [await capture(case) for case in cases()]

    rows = asyncio.run(capture_all())
    result = {"revisions": REVISIONS, "rows": rows}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(len(rows), "report cells across", len({r["ticker"] for r in rows}), "issuers")
    return result


if __name__ == "__main__":
    run()
