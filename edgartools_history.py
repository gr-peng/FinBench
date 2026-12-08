"""Run the published trends implementation across successive repairs on frozen SEC data."""

import ast
import asyncio
import datetime as dt
import gzip
import hashlib
import json
from collections import defaultdict
from functools import cache
from types import SimpleNamespace

import pandas as pd

from edgartools_replay import (
    OUT as REPLAY_OUT,
    SOURCE,
    compile_nodes,
    load_tool,
    verify_sources,
)
from fetch_data import RAW

OUT = REPLAY_OUT.with_name("edgartools_history.json")
REVISIONS = {
    "issue_1138_before": ("before", "trends_1138_before.py"),
    "issue_1138_matching_and_windows": ("before", "trends_1138_windows.py"),
    "issue_1138_with_consolidation": ("before", "trends_1138_totals.py"),
    "v6.3.0": ("before", "trends_before.py"),
    "v6.4.0": ("after", "trends_after.py"),
}
QUERY_METHODS = {
    "__init__",
    "by_concept",
    "sort_by",
    "_apply_current_filters",
    "execute",
    "to_dataframe",
}


def verify_history_sources():
    verify_sources()
    manifest = json.loads((SOURCE / "history_sources.json").read_text())
    for row in manifest:
        if (
            hashlib.sha256((SOURCE / row["file"]).read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError("Unexpected upstream source for " + row["file"])


@cache
def load_series_function():
    query_path = SOURCE / "query_1138.py"
    query = next(
        node
        for node in ast.parse(query_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "FactQuery"
    )
    query.body = [
        node
        for node in query.body
        if isinstance(node, ast.FunctionDef) and node.name in QUERY_METHODS
    ]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    namespace = {"pd": pd, "date": dt.date}
    compile_nodes([future, query], str(query_path), namespace)

    facts_path = SOURCE / "entity_facts_1138.py"
    entity = next(
        node
        for node in ast.parse(facts_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "EntityFacts"
    )
    series = next(
        node
        for node in entity.body
        if isinstance(node, ast.FunctionDef) and node.name == "time_series"
    )
    series.body = [
        node
        for node in series.body
        if not (
            isinstance(node, ast.ImportFrom) and node.module == "edgar.entity.query"
        )
    ]
    compile_nodes([future, series], str(facts_path), namespace)
    return namespace["time_series"]


@cache
def company_snapshot(ticker, as_of):
    """Project the USD Companyfacts records filed up to a frozen cutoff."""
    raw = json.loads(gzip.decompress((RAW / f"{ticker}.json.gz").read_bytes()))
    facts, by_concept = [], defaultdict(list)
    for taxonomy, tags in raw["facts"].items():
        for tag, concept in tags.items():
            name = taxonomy + ":" + tag
            for row in concept["units"].get("USD", ()):
                if not row.get("filed") or row["filed"] > as_of:
                    continue
                fact = SimpleNamespace(
                    concept=name,
                    label=concept["label"],
                    value=row["val"],
                    numeric_value=row["val"],
                    unit="USD",
                    scale=None,
                    period_start=(
                        dt.date.fromisoformat(row["start"]) if "start" in row else None
                    ),
                    period_end=dt.date.fromisoformat(row["end"]),
                    period_type="duration" if "start" in row else "instant",
                    fiscal_year=row.get("fy"),
                    fiscal_period=row.get("fp"),
                    filing_date=dt.date.fromisoformat(row["filed"]),
                    form_type=row.get("form"),
                    accession=row["accn"],
                    data_quality=SimpleNamespace(value=None),
                    confidence_score=None,
                    is_audited=None,
                    is_estimated=None,
                    statement_type=None,
                )
                facts.append(fact)
                by_concept[name].append(fact)
    return SimpleNamespace(_facts=facts, _fact_index={"by_concept": by_concept})


def evaluate(ticker, cutoff, period, windows, year, expected):
    snapshot = company_snapshot(ticker, cutoff)
    time_series = load_series_function().__get__(snapshot)
    for revision, (utils, source) in REVISIONS.items():
        tool = load_tool(utils, series=time_series, trends=SOURCE / source)
        for count in windows:
            result = asyncio.run(
                tool(ticker, concepts=["revenue"], period=period, periods=count)
            )
            trend = result["trends"]["revenue"]
            values = [
                int(row["value"])
                for row in trend.get("values", [])
                if row["period"] == year
            ]
            yield {
                "revision": revision,
                "ticker": ticker,
                "as_of": cutoff,
                "period": period,
                "periods": count,
                "year": year,
                "observed": values,
                "expected": expected,
                "ok": values == [expected],
                "error": trend.get("error"),
            }


def run():
    verify_history_sources()
    cases = (
        ("AAPL", "2026-08-30", "annual", (3, 4, 5, 8), "2025", 416_161_000_000),
        ("NVDA", "2026-08-30", "annual", (3, 4, 5, 8), "2026", 215_938_000_000),
        ("MSFT", "2026-08-30", "annual", (3, 4, 5, 8), "2026", 331_839_000_000),
        ("MET", "2026-08-30", "annual", (3, 4, 5, 8), "2025", 77_084_000_000),
        ("AAPL", "2026-07-31", "quarterly", (3, 8), "2026-Q3", 109_417_000_000),
        ("MET", "2026-11-06", "quarterly", (3, 8), "2026-Q3", 20_522_000_000),
    )
    rows = [row for args in cases for row in evaluate(*args)]
    summary = {
        revision: sum(row["ok"] for row in rows if row["revision"] == revision)
        for revision in REVISIONS
    }
    OUT.write_text(
        json.dumps({"rows": rows, "passed": summary}, indent=2, sort_keys=True) + "\n"
    )
    print(summary)
    return summary


if __name__ == "__main__":
    run()
