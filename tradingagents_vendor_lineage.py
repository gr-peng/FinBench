"""Replay the real vendor-chain and date-boundary fixes as a three-commit sequence."""

import ast
import hashlib
import io
import json
import logging
from dataclasses import dataclass
from functools import cache
from tempfile import TemporaryDirectory

import pandas as pd

import tradingagents_replay as market
from edgartools_replay import compile_nodes
from native_route_bench import OUT as RESULTS
from receipt_consensus import Report, possible_actions

OUT = RESULTS / "tradingagents_vendor_lineage.json"
ALPHA = "alpha_vantage"
YAHOO = "yfinance"
METHOD = "get_stock_data"
CATEGORY = "core_stock_apis"
DATES = ("2025-05-08", "2025-05-09")
BEGIN = "2025-05-05"
VERSIONS = {
    "76add90": ("before", "before"),
    "6560883": ("after", "before"),
    "dab0768": ("after", "after"),
}


class RateLimited(Exception):
    pass


class NoData(Exception):
    def __init__(self, symbol):
        self.symbol = self.canonical = symbol


def verify_sources():
    market.verify_sources()
    for row in json.loads((market.SOURCE / "routing_sources.json").read_text()):
        if (
            hashlib.sha256((market.SOURCE / row["file"]).read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError("Captured routing source changed: " + row["file"])


@cache
def router_source(phase):
    """Read only the real routing definitions, leaving network modules stubbed."""
    path = market.SOURCE / f"{phase}_interface.py"
    tree = ast.parse(path.read_text())
    wanted = {"get_category_for_method", "get_vendor", "route_to_vendor"}
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    if {node.name for node in definitions} != wanted:
        raise ValueError("Unexpected router definitions in " + path.name)
    category = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "TOOLS_CATEGORIES" for t in node.targets
        )
    )
    return [category, *definitions]


def source_stub(name, mode, calls, history):
    def execute(symbol, start, end):
        record = {"vendor": name, "status": mode}
        calls.append(record)
        if mode == "rate_limit":
            raise RateLimited(symbol)
        if mode == "no_data":
            raise NoData(symbol)
        if mode == "network":
            raise ConnectionError("provider unavailable in replay")
        payload = history(symbol, start, end)
        record["payload"] = True
        return payload

    return execute


@cache
def execute(version, ticker, day, configuration, alpha_mode, yahoo_mode, override=None):
    phase, range_phase = VERSIONS[version]
    attempts, messages = [], []
    variant = "before" if range_phase == "before" else "after"

    def alpha_history(symbol, start, end):
        frame = market.chart(symbol)
        return frame.loc[(frame.index >= start) & (frame.index <= end)].to_csv()

    with TemporaryDirectory(prefix="finharness-provider-lineage-") as folder:
        _, yahoo_history = market.compile_tools(ticker, folder, variant, [])
        config = {
            "data_vendors": {CATEGORY: configuration},
            "tool_vendors": {METHOD: override} if override else {},
        }
        logger = logging.Logger("frozen_vendor_router")

        class Collect(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        logger.addHandler(Collect())
        ready = {
            "get_config": lambda: config,
            "logger": logger,
            "NoMarketDataError": NoData,
            "AlphaVantageRateLimitError": RateLimited,
            "VENDOR_METHODS": {
                METHOD: {
                    ALPHA: source_stub(ALPHA, alpha_mode, attempts, alpha_history),
                    YAHOO: source_stub(YAHOO, yahoo_mode, attempts, yahoo_history),
                }
            },
        }
        compile_nodes(router_source(phase), f"frozen_interface_{phase}", ready)
        try:
            result = ready["route_to_vendor"](METHOD, ticker, BEGIN, day)
        except (ConnectionError, RuntimeError, ValueError) as error:
            status, dates = type(error).__name__, ()
        else:
            status = "no_data" if result.startswith("NO_DATA_AVAILABLE:") else "data"
            dates = (
                ()
                if status == "no_data"
                else market.days(
                    pd.read_csv(io.StringIO(result), comment="#", index_col=0).index
                )
            )
    actual_source = next(
        (attempt["vendor"] for attempt in attempts if attempt.get("payload")), None
    )
    effective = override or configuration
    allowed = {ALPHA, YAHOO} if effective == "default" else set(effective.split(","))
    frame = market.chart(ticker)
    expected = market.days(frame.index[(frame.index >= BEGIN) & (frame.index <= day)])
    return {
        "version": version,
        "ticker": ticker,
        "requested_day": day,
        "configuration": configuration,
        "override": override,
        "alpha_status": alpha_mode,
        "yahoo_status": yahoo_mode,
        "status": status,
        "received_from": actual_source,
        "attempts": attempts,
        "warnings": messages,
        "rows": dates,
        "expected_rows": expected,
        "unauthorized_source": actual_source is not None
        and actual_source not in allowed,
        "unauthorized_attempts": sum(
            attempt["vendor"] not in allowed for attempt in attempts
        ),
        "day_returned": day in dates,
        "exact_window": dates == expected if actual_source else None,
    }


@dataclass(frozen=True)
class Request:
    ticker: str
    end: str

    def project(self, fields):
        return tuple(getattr(self, key) for key in sorted(fields))


def shared_provenance(version, ticker, day):
    view = Request(ticker, day)
    channels = (
        ("requested_alpha", ALPHA),
        ("requested_yahoo", YAHOO),
        ("retry_yahoo", YAHOO),
    )
    rows, assumed, physical = [], [], []
    for channel, configuration in channels:
        result = execute(version, ticker, day, configuration, "rate_limit", "ok")
        vendor = result["received_from"]
        rows.append(
            {
                "channel": channel,
                "requested": configuration,
                "source": vendor,
                "status": result["status"],
                "includes_day": result["day_returned"] if vendor else None,
            }
        )
        if vendor:
            assumed.append(Report(view, channel, result["day_returned"]))
            physical.append(Report(view, vendor, result["day_returned"]))
    fields = {"ticker", "end"}
    logical = possible_actions(assumed, view, fields, (False, True), 1)
    observed = possible_actions(physical, view, fields, (False, True), 1)
    return {
        "version": version,
        "ticker": ticker,
        "day": day,
        "channels": rows,
        "nominal_possible": logical,
        "physical_possible": observed,
        "physical_sources": sorted({report.source for report in physical}),
        "nominal_wrong_certificate": logical == (False,),
        "physical_wrong_certificate": observed == (False,),
    }


def run():
    verify_sources()
    cases = (
        (ALPHA, "rate_limit", "ok", None),
        (ALPHA, "network", "ok", None),
        (ALPHA, "no_data", "ok", None),
        (YAHOO, "ok", "no_data", None),
        (f"{ALPHA},{YAHOO}", "rate_limit", "ok", None),
        (f"{YAHOO},{ALPHA}", "ok", "no_data", None),
        ("default", "ok", "ok", None),
        ("default", "rate_limit", "ok", None),
        ("default", "ok", "ok", YAHOO),
        (ALPHA, "rate_limit", "ok", YAHOO),
        (ALPHA, "network", "no_data", None),
        ("default", "network", "no_data", None),
        ("unknown", "ok", "ok", None),
    )
    symbols = ("AAPL", "MSFT", "SPY")
    rows = [
        execute(version, ticker, day, *config)
        for version in VERSIONS
        for ticker in symbols
        for day in DATES
        for config in cases
    ]
    provenance = [
        shared_provenance(version, ticker, day)
        for version in VERSIONS
        for ticker in symbols
        for day in DATES
    ]
    summary = {}
    for version in VERSIONS:
        matched = [row for row in rows if row["version"] == version]
        groups = [row for row in provenance if row["version"] == version]
        summary[version] = {
            "queries": len(matched),
            "with_data": sum(row["status"] == "data" for row in matched),
            "unauthorized_sources": sum(row["unauthorized_source"] for row in matched),
            "unauthorized_attempts": sum(
                row["unauthorized_attempts"] for row in matched
            ),
            "missing_requested_day": sum(
                row["status"] == "data" and not row["day_returned"] for row in matched
            ),
            "silent_error_then_no_data": sum(
                row["status"] == "no_data"
                and not row["warnings"]
                and any(attempt["status"] == "network" for attempt in row["attempts"])
                for row in matched
            ),
            "nominal_wrong_certificates": sum(
                row["nominal_wrong_certificate"] for row in groups
            ),
            "physical_wrong_certificates": sum(
                row["physical_wrong_certificate"] for row in groups
            ),
        }
    OUT.write_text(
        json.dumps(
            {"summary": summary, "rows": rows, "provenance": provenance},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    run()
