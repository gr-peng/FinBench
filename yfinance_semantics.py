"""Replay changes to the meaning of the Close column in yfinance.download."""

import ast
import io
import json
import logging
import re
import traceback
from contextlib import redirect_stdout
from functools import cache, lru_cache
from hashlib import sha1
from types import SimpleNamespace
from typing import Union

import pandas as pd

import tradingagents_replay as market
from benchmark import ROOT
from edgartools_replay import compile_nodes
from native_route_bench import OUT as RESULTS

SOURCE = ROOT / "data" / "yfinance"
OUT = RESULTS / "yfinance_semantics.json"
VERSIONS = ("0.2.50", "0.2.51", "0.2.54")
TICKERS = ("AAPL", "MSFT", "SPY")
CALLS = {
    "omitted": {},
    "quote": {"auto_adjust": False},
    "adjusted": {"auto_adjust": True},
}


def verify_sources():
    market.verify_sources()
    for record in json.loads((SOURCE / "sources.json").read_text()):
        content = (SOURCE / record["file"]).read_bytes()
        blob = b"blob %d\0" % len(content) + content
        if sha1(blob).hexdigest() != record["git_blob"]:
            raise ValueError(f"Captured yfinance source changed: {record['file']}")


@cache
def frozen_chart(ticker):
    path = market.SOURCE / f"{ticker}_chart.json"
    result = json.loads(path.read_text())["chart"]["result"][0]
    timezone = result["meta"]["exchangeTimezoneName"]
    index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(timezone)
    prices = pd.DataFrame(result["indicators"]["quote"][0], index=index)
    prices.columns = prices.columns.str.title()
    prices["Adj Close"] = result["indicators"]["adjclose"][0]["adjclose"]
    return prices.dropna(subset=["Close", "Adj Close"])


def upstream(version, module, functions, namespace):
    source = SOURCE / f"{version}_{module}.py"
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in functions]
    if {node.name for node in nodes} != set(functions):
        raise ValueError(f"Required functions missing from {source.name}")
    for node in nodes:
        if node.name == "download":
            node.decorator_list = []  # Logging indentation does not affect results.
    compile_nodes(nodes, str(source), namespace)
    return namespace


def download_from(version, *, observe_history=None):
    shared = SimpleNamespace()
    util = upstream(
        version,
        "utils",
        ("auto_adjust", "print_once", "empty_df", "is_isin"),
        {"_pd": pd, "_re": re, "lru_cache": lru_cache},
    )
    util["get_yf_logger"] = lambda: logging.getLogger("frozen-yfinance")

    def ticker(symbol):
        def history(*, auto_adjust, **_options):
            if observe_history is not None:
                observe_history(symbol, auto_adjust)
            frame = frozen_chart(symbol).copy()
            return util["auto_adjust"](frame) if auto_adjust else frame

        return SimpleNamespace(history=history)

    run = upstream(
        version,
        "multi",
        ("download", "_download_one", "_realign_dfs"),
        {
            "_pd": pd,
            "Union": Union,
            "traceback": traceback,
            "shared": shared,
            "logging": logging,
            "utils": SimpleNamespace(**util),
            "Ticker": ticker,
            "YfData": SimpleNamespace,
        },
    )
    return run["download"], shared


def run():
    verify_sources()
    rows = []
    summary = {}
    for version in VERSIONS:
        download, shared = download_from(version)
        for mode, options in CALLS.items():
            counts = {
                "quotes": 0,
                "matches_quote": 0,
                "matches_adjusted": 0,
                "warnings": [],
            }
            for ticker in TICKERS:
                notice = io.StringIO()
                with redirect_stdout(notice):
                    frame = download(
                        ticker,
                        threads=False,
                        progress=False,
                        multi_level_index=False,
                        **options,
                    )
                if shared._ERRORS:
                    raise ValueError(f"Offline {version} download failed for {ticker}")
                control = frozen_chart(ticker).tz_localize(None)
                for date, price in frame["Close"].items():
                    reference = control.loc[date]
                    match_quote = abs(price - reference["Close"]) < 0.005
                    match_adjusted = abs(price - reference["Adj Close"]) < 0.005
                    rows.append(
                        {
                            "version": version,
                            "call": mode,
                            "ticker": ticker,
                            "trade_date": date.date().isoformat(),
                            "close": float(price),
                            "quote_close": float(reference["Close"]),
                            "adjusted_close": float(reference["Adj Close"]),
                            "has_separate_adjusted_column": "Adj Close" in frame,
                        }
                    )
                    counts["quotes"] += 1
                    counts["matches_quote"] += int(match_quote)
                    counts["matches_adjusted"] += int(match_adjusted)
                counts["warnings"].extend(notice.getvalue().splitlines())
            summary[f"{version}/{mode}"] = counts

    result = {"summary": summary, "rows": rows}
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return result


if __name__ == "__main__":
    run()
