"""Replay TradingAgents issues #986/#987 on frozen Yahoo daily chart responses."""

import ast
import datetime as dt
import hashlib
import io
import json
import os
from functools import cache
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
from dateutil.relativedelta import relativedelta

from benchmark import ROOT
from edgartools_replay import compile_nodes
from native_route_bench import OUT as RESULTS

SOURCE = ROOT / "data" / "tradingagents"
OUT = RESULTS / "tradingagents_replay.json"
FROZEN_DAY = "2025-05-16"
WINDOW_START = "2025-05-05"
VARIANTS = {
    "before": ("before", "before", None),
    "range_only": ("before", "after", None),
    "cache_only": ("after", "before", None),
    "after": ("after", "after", None),
    "widen_range_too_far": ("after", "after", "extra_day"),
    "drop_asof_filter": ("after", "after", "drop_asof_filter"),
}


class NoMarketData(Exception):
    pass


class FrozenPandas:
    def __init__(self, today):
        self.Timestamp = SimpleNamespace(today=lambda: pd.Timestamp(today))

    def __getattr__(self, name):
        return getattr(pd, name)


def verify_sources():
    records = [
        row
        for f in ("sources.json", "quotes.json")
        for row in json.loads((SOURCE / f).read_text())
    ]
    for row in records:
        if (
            hashlib.sha256((SOURCE / row["file"]).read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError("Captured TradingAgents input changed: " + row["file"])


@cache
def chart(ticker):
    result = json.loads((SOURCE / f"{ticker}_chart.json").read_text())["chart"][
        "result"
    ][0]
    tz = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    stamps = [
        dt.datetime.fromtimestamp(n, tz).date().isoformat() for n in result["timestamp"]
    ]
    frame = pd.DataFrame(result["indicators"]["quote"][0], index=pd.to_datetime(stamps))
    frame.columns = frame.columns.str.title()
    adjustments = (
        pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=frame.index)
        / frame["Close"]
    )
    frame[["Open", "High", "Low", "Close"]] = frame[
        ["Open", "High", "Low", "Close"]
    ].mul(adjustments, axis=0)
    frame.index.name = "Date"
    return frame.dropna(subset=["Close"])


def extract(phase, module, names):
    path = SOURCE / f"{phase}_{module}.py"
    tree = ast.parse(path.read_text())
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in body} != names:
        raise ValueError("Unexpected pinned dataflow for " + path.name)
    return body


def set_days(node, count):
    shifts = [
        node
        for node in ast.walk(node)
        if isinstance(node, ast.keyword) and node.arg == "days"
    ]
    if len(shifts) != 1 or ast.literal_eval(shifts[0].value) != 1:
        raise ValueError("Expected one provider day adjustment in the published source")
    shifts[0].value = ast.Constant(count)


def compile_tools(
    ticker,
    cache_dir,
    variant,
    requests,
    *,
    today=FROZEN_DAY,
    offsets=None,
    inclusive=(),
):
    cache_phase, range_phase, mutation = VARIANTS[variant]

    def download(symbol, start, end, *, endpoint, **kwargs):
        if symbol != ticker:
            raise ValueError("Unexpected symbol during offline replay")
        frame = chart(symbol)
        upper = (
            frame.index <= pd.Timestamp(end)
            if endpoint in inclusive
            else frame.index < pd.Timestamp(end)
        )
        response = frame.loc[(pd.Timestamp(start) <= frame.index) & upper].copy()
        if offsets is None:
            receipt = {"start": start, "end_exclusive": end}
        else:
            receipt = {
                "start": start,
                "end": end,
                "endpoint": endpoint,
                "provider_rows": days(response.index),
            }
        requests.append(receipt)
        return response

    yf = SimpleNamespace(
        download=lambda *args, **kwargs: download(*args, endpoint="cache", **kwargs),
        Ticker=lambda symbol: SimpleNamespace(
            history=lambda **kwargs: download(symbol, endpoint="range", **kwargs)
        ),
    )
    namespace = {
        "pd": FrozenPandas(today),
        "datetime": dt.datetime,
        "relativedelta": relativedelta,
        "yf": yf,
        "yf_retry": lambda call: call(),
        "get_config": lambda: {"data_cache_dir": cache_dir},
        "os": os,
        "normalize_symbol": str.upper,
        "safe_ticker_component": lambda symbol: symbol,
        "NoMarketDataError": NoMarketData,
    }
    cached = extract(
        cache_phase,
        "stockstats_utils",
        {"_ensure_date_column", "_clean_dataframe", "load_ohlcv"},
    )
    date_range = extract(range_phase, "y_finance", {"get_YFin_data_online"})
    load = next(node for node in cached if node.name == "load_ohlcv")
    if offsets is not None:
        if variant != "after" or set(offsets) != {"cache", "range"}:
            raise ValueError(
                "A controlled provider replay requires both published adapter slots"
            )
        set_days(load, offsets["cache"])
        set_days(date_range[0], offsets["range"])
    if mutation == "drop_asof_filter":
        position = next(
            i
            for i, node in enumerate(load.body)
            if ast.unparse(node) == "data = data[data['Date'] <= curr_date_dt]"
        )
        load.body.pop(position)
    elif mutation == "extra_day":
        set_days(date_range[0], 2)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    compile_nodes([future, *cached, *date_range], "frozen_tradingagents", namespace)
    return namespace["load_ohlcv"], namespace["get_YFin_data_online"]


def days(when):
    return tuple(pd.Timestamp(day).date().isoformat() for day in when)


def outcome(ticker, variant):
    receipts = []
    frame = chart(ticker)
    with TemporaryDirectory(prefix="financial-harness-tradingagents-") as cache_dir:
        cached, ranged = compile_tools(ticker, cache_dir, variant, receipts)
        for operation, start, end in (
            ("cache_historical_cold", None, "2025-05-09"),
            ("cache_current_warm", None, FROZEN_DAY),
            ("cache_historical_warm", None, "2025-05-10"),
            ("range_trading_end", WINDOW_START, "2025-05-09"),
            ("range_adjacent_sessions", WINDOW_START, "2025-05-08"),
            ("range_weekend_end", WINDOW_START, "2025-05-10"),
            ("range_single_session", "2025-05-09", "2025-05-09"),
            ("range_single_weekend", "2025-05-10", "2025-05-10"),
        ):
            mark = len(receipts)
            if start is None:
                actual = days(cached(ticker, end)["Date"])
                expected = days(frame.index[frame.index <= end])
            else:
                try:
                    csv = ranged(ticker, start, end)
                    if f"from {start} to {end}" not in csv.splitlines()[0]:
                        raise ValueError("Requested endpoint changed the public header")
                    actual = days(
                        pd.read_csv(io.StringIO(csv), comment="#", index_col=0).index
                    )
                except NoMarketData:
                    actual = ()
                expected = days(
                    frame.index[(start <= frame.index) & (frame.index <= end)]
                )
            yield {
                "ticker": ticker,
                "variant": variant,
                "operation": operation,
                "end": end,
                "observed": actual,
                "expected": expected,
                "requests": receipts[mark:],
                "missing": len(set(expected) - set(actual)),
                "future": sum(day > end for day in actual),
                "ok": actual == expected,
            }


def run():
    verify_sources()
    symbols = [
        row["ticker"] for row in json.loads((SOURCE / "quotes.json").read_text())
    ]
    rows = [
        row
        for ticker in symbols
        for variant in VARIANTS
        for row in outcome(ticker, variant)
    ]
    variants = {
        name: {
            "exact": sum(row["ok"] for row in rows if row["variant"] == name),
            "future_rows": sum(row["future"] for row in rows if row["variant"] == name),
            "missing_rows": sum(
                row["missing"] for row in rows if row["variant"] == name
            ),
        }
        for name in VARIANTS
    }
    summary = {
        "tickers": symbols,
        "frozen_day": FROZEN_DAY,
        "variants": variants,
        "rows": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(variants, flush=True)
    return summary


if __name__ == "__main__":
    run()
