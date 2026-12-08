"""Capture executable yfinance and EdgarTools evidence at native call boundaries."""

import ast
import asyncio
import io
import json
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import product

import pandas as pd

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as edgar
import yfinance_semantics as market
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "native_breadcrumbs.json"


def function(path, name):
    return next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def market_source(version):
    path = market.SOURCE / f"{version}_multi.py"
    node = function(path, "download")
    default = {
        arg.arg: value
        for arg, value in zip(
            node.args.args[-len(node.args.defaults) :], node.args.defaults, strict=True
        )
    }["auto_adjust"]
    semantics = []
    for child in ast.walk(node):
        if (
            isinstance(child, ast.If)
            and ast.unparse(child.test) == "auto_adjust is None"
        ):
            semantics.append(ast.get_source_segment(path.read_text(), child))
    return {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "source": "def download(" + ast.unparse(node.args) + "):",
        "branches": semantics,
        "declared_default": ast.literal_eval(default),
    }


def filing_source(revision):
    _, filename = history.REVISIONS[revision]
    path = edgar.SOURCE / filename
    node = function(path, "edgar_trends")
    consolidation = next(
        (
            ast.get_source_segment(path.read_text(), candidate)
            for candidate in ast.parse(path.read_text()).body
            if getattr(candidate, "name", None) == "_prefer_consolidated_totals"
        ),
        None,
    )
    selection = [
        ast.get_source_segment(path.read_text(), child)
        for child in ast.walk(node)
        if isinstance(child, ast.Assign)
        and len(child.targets) == 1
        and ast.unparse(child.targets[0]) in {"filtered", "period_rows"}
        and (
            "_of_period_type" in ast.unparse(child.value)
            or "_prefer_consolidated_totals" in ast.unparse(child.value)
        )
    ]
    return {
        "file": filename,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "source": "async def edgar_trends(" + ast.unparse(node.args) + "):",
        "branches": selection,
        "consolidation": consolidation,
    }


def market_rows():
    captures = []
    prior = json.loads(market.OUT.read_text())["rows"]
    expected = {
        (r["version"], r["call"], r["ticker"], r["trade_date"]): r["close"]
        for r in prior
    }
    for version in market.VERSIONS:
        boundary = []
        download, shared = market.download_from(
            version,
            observe_history=lambda symbol, actual: boundary.append((symbol, actual)),
        )
        for mode, ticker in product(market.CALLS, market.TICKERS):
            boundary.clear()
            options = market.CALLS[mode]
            with redirect_stdout(io.StringIO()) as stdout:
                result = download(
                    ticker,
                    threads=False,
                    progress=False,
                    multi_level_index=False,
                    **options,
                )
            if len(boundary) != 1 or boundary[0][0] != ticker or shared._ERRORS:
                raise ValueError(
                    "The observed call lost its binding to the requested ticker"
                )
            symbol, auto_adjust = boundary[0]
            chart = market.frozen_chart(ticker).tz_localize(None)
            for day, price in result["Close"].items():
                date = day.date().isoformat()
                value = float(price)
                key = (version, mode, ticker, date)
                if expected[key] != value:
                    raise ValueError(
                        f"An observer changed the published Close for {key}"
                    )
                row = chart.loc[day]
                captures.append(
                    {
                        "version": version,
                        "call": mode,
                        "ticker": ticker,
                        "date": date,
                        "request": options,
                        "warning": stdout.getvalue().strip(),
                        "response": {"value": value, "columns": list(result.columns)},
                        "backend": {"symbol": symbol, "auto_adjust": auto_adjust},
                        "reference": {
                            "quote": float(row["Close"]),
                            "adjusted": float(row["Adj Close"]),
                        },
                    }
                )
    return captures


def serialize_fact(row):
    def number(value):
        return None if pd.isna(value) else int(value)

    return {
        "period_end": str(row["period_end"]),
        "duration_days": number(row["duration_days"]),
        "fiscal_period": str(row["fiscal_period"]),
        "value": number(row["numeric_value"]),
    }


async def capture_filing(case, revision, period):
    observations = defaultdict(list)

    def observe(stage, quantity, amount=None, candidates=None):
        if stage == "filtered":
            observations[stage].extend(
                serialize_fact(r) for _, r in quantity.iterrows()
            )
        elif stage == "rendered":
            observations[stage].append(serialize_fact(quantity))
        else:
            previous = serialize_fact(quantity._asdict())
            source_rows = [previous]
            if stage == "substituted":
                matches = candidates[
                    (candidates["period_end"] == quantity.period_end)
                    & (candidates["numeric_value"] == amount)
                ]
                source_rows = [serialize_fact(row) for _, row in matches.iterrows()]
            if not source_rows:
                raise ValueError("A substituted value has no source row")
            observations["amount_origins"].append(
                {
                    "operation": stage,
                    "previous": previous,
                    "value": int(amount),
                    "source_rows": source_rows,
                }
            )

    helpers, source = history.REVISIONS[revision]
    tool = edgar.load_tool(
        helpers, case.frames, trends=edgar.SOURCE / source, observe_selection=observe
    )
    output = await tool(case.ticker, concepts=["revenue"], period=period, periods=1)
    response = [
        {"label": row["period"], "value": int(row["value"])}
        for row in output.get("trends", {}).get("revenue", {}).get("values", ())
    ]
    if [r["value"] for r in response] != [r["value"] for r in observations["rendered"]]:
        raise ValueError("A render trace could not be paired with the public response")
    origin = [
        {"tag": tag, **serialize_fact(row)}
        for tag, frame in case.frames.items()
        for _, row in frame.iterrows()
    ]
    origins = []
    for render in observations["rendered"]:
        matches = [
            event
            for event in observations["amount_origins"]
            if event["previous"]["period_end"] == render["period_end"]
            and event["value"] == render["value"]
        ]
        if len(matches) > 1 or (observations["amount_origins"] and not matches):
            raise ValueError(
                "The emitted value cannot be bound to a unique consolidation event"
            )
        origins.append(
            matches[0]
            if matches
            else {
                "operation": "direct",
                "value": render["value"],
                "source_rows": [render],
            }
        )
    return {
        "version": revision,
        "ticker": case.ticker,
        "accession": case.accession,
        "request": {"period": period, "periods": 1},
        "response": response,
        "filtered": observations["filtered"],
        "rendered": observations["rendered"],
        "amount_origins": origins,
        "raw_facts": origin,
        "reference": {
            "amount": case.expected if period == case.period else None,
            "source": case.source if period == case.period else None,
            "line": case.line if period == case.period else None,
        },
    }


async def filing_rows():
    cases = panel.cases()
    prior = {
        (row["ticker"], row["accession"], row["period"]): row["outputs"]
        for row in json.loads(panel.OUT.read_text())["rows"]
    }
    captures = []
    for case, revision in product(cases, panel.REVISIONS):
        result = await capture_filing(case, revision, case.period)
        resp = result["response"]
        key = (case.ticker, case.accession, case.period)
        if (resp[0]["value"] if resp else None) != prior[key][revision]["value"]:
            raise ValueError(f"An observer changed the upstream value for {key}")
        captures.append(result)
    return captures


def run():
    market.verify_sources()
    panel.verify_inputs()
    records = {
        "market": {
            "sources": {v: market_source(v) for v in market.VERSIONS},
            "rows": market_rows(),
        },
        "filing": {
            "sources": {v: filing_source(v) for v in panel.REVISIONS},
            "rows": asyncio.run(filing_rows()),
        },
    }
    OUT.write_text(json.dumps(records, sort_keys=True, separators=(",", ":")) + "\n")
    print(
        "; ".join(
            f"{name}: {len(lane['rows'])} native outputs"
            for name, lane in records.items()
        ),
        flush=True,
    )
    return records


if __name__ == "__main__":
    run()
