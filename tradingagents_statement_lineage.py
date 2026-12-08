"""Replay the release sequence for EDGAR statement selection and run-scoped routing."""

import ast
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cache
from threading import Barrier
from types import SimpleNamespace

from build_data import DATA
from edgartools_replay import compile_nodes
from native_route_bench import OUT as RESULTS
from native_sec_clocks import FOLDER as SUBMISSIONS
from tradingagents_replay import SOURCE

OUT = RESULTS / "tradingagents_statement_lineage.json"
WITNESSES = SOURCE / "statement_witnesses.json"
VERSIONS = {
    "2d17df8": ("old", "old"),
    "c78fa86": ("capex", "old"),
    "a9cc3be": ("annual", "old"),
    "96daaf1": ("annual", "run"),
}
FIRMS = {
    "AMZN": 1018724,
    "NVDA": 1045810,
    "AAPL": 320193,
    "MSFT": 789019,
    "GOOG": 1652044,
    "META": 1326801,
}
TOOLS = ("get_balance_sheet", "get_income_statement", "get_cashflow")
POLICIES = (
    "cold",
    "retain_all",
    "file_version",
    "dependencies",
    "dependencies_and_facts",
)
DEFAULTS = {"data_vendors": {"fundamental_data": "yfinance"}, "tool_vendors": {}}
EDGAR = "sec_edgar,yfinance"


def verify_sources():
    for item in json.loads((SOURCE / "sec_lineage_sources.json").read_text()):
        contents = (SOURCE / item["file"]).read_bytes()
        git_blob = f"blob {len(contents)}\0".encode() + contents
        if hashlib.sha1(git_blob).hexdigest() != item["blob"]:
            raise ValueError("Pinned source hash mismatch: " + item["file"])
    raw = {row["file"]: row for row in json.loads((DATA / "sources.json").read_text())}
    index = {
        row["source"]: row
        for row in json.loads((SUBMISSIONS / "sources.json").read_text())
    }
    for ticker, cik in FIRMS.items():
        facts_file = f"{ticker}.json.gz"
        content = (DATA / "raw" / facts_file).read_bytes()
        if hashlib.sha256(content).hexdigest() != raw[facts_file]["file_sha256"]:
            raise ValueError("Pinned Companyfacts changed: " + ticker)
        metadata = f"CIK{cik:010d}.json.gz"
        decoded = gzip.decompress((SUBMISSIONS / metadata).read_bytes())
        if hashlib.sha256(decoded).hexdigest() != index[metadata]["sha256"]:
            raise ValueError("Pinned Submissions changed: " + ticker)


@cache
def source_ast(name):
    return ast.parse((SOURCE / f"{name}.py").read_text())


def functions(tree, names):
    found = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in found} != set(names):
        raise ValueError("Pinned definitions missing: " + str(names))
    return found


def constants(tree, names):
    return {
        node.target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in names
    }


@cache
def facts(ticker):
    return json.loads(
        gzip.decompress((DATA / "raw" / f"{ticker}.json.gz").read_bytes())
    )


@cache
def reports(ticker):
    path = SUBMISSIONS / f"CIK{FIRMS[ticker]:010d}.json.gz"
    block = json.loads(gzip.decompress(path.read_bytes()))["filings"]["recent"]
    return tuple(
        zip(
            *(
                block[k]
                for k in ("form", "reportDate", "filingDate", "accessionNumber")
            ),
            strict=True,
        )
    )


@cache
def statement_code(phase):
    tree = source_ast(f"{phase}_sec_edgar")
    requested = ("_as_of", "_statement", *TOOLS)
    body = functions(tree, requested)
    # Read the literal values even when the pinned source omits annotations.
    names = {"_STATEMENTS", "_SPANS", "_ANNUAL_FORMS", "_FACTS_URL"}
    symbols = constants(tree, names)
    symbols.update(
        {
            t.id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            for t in node.targets
            if isinstance(t, ast.Name) and t.id in names
        }
    )
    if not {"_STATEMENTS", "_SPANS", "_FACTS_URL"} <= symbols.keys():
        raise ValueError("Pinned EDGAR mappings missing")
    by_cik = {f"CIK{cik:010d}.json": ticker for ticker, cik in FIRMS.items()}
    namespace = {
        **symbols,
        "date": date,
        "datetime": datetime,
        "NoMarketDataError": LookupError,
        "cik_for": lambda ticker: f"{FIRMS[ticker]:010d}",
        "_cached_json": lambda url, name: facts(by_cik[name]),
    }
    compile_nodes(body, f"tradingagents_{phase}_statement", namespace)
    return namespace, {node.name: ast.dump(node) for node in body}


@dataclass(frozen=True)
class Query:
    ticker: str
    method: str
    frequency: str
    cutoff: str

    @property
    def key(self):
        return self.ticker, self.method, self.frequency, self.cutoff


def execute(phase, query):
    env, _ = statement_code(phase)
    text = env[query.method](query.ticker, query.frequency, query.cutoff)
    rows = [
        row
        for row in csv.reader(io.StringIO(text))
        if row and not row[0].startswith("#")
    ]
    periods = tuple(rows[0][1:])
    amounts = {row[0]: dict(zip(periods, row[1:], strict=True)) for row in rows[1:]}
    return {"periods": periods, "amounts": amounts}


def suite():
    for ticker in FIRMS:
        years = sorted(
            {
                (filed, period)
                for form, period, filed, _ in reports(ticker)
                if form == "10-K" and "2023" <= filed <= "2026-09-18"
            }
        )
        if not years:
            raise ValueError("Expected an official annual filing for " + ticker)
        latest = date.fromisoformat(years[-1][0])
        for cutoff in (
            (latest - timedelta(days=1)).isoformat(),
            latest.isoformat(),
            "2026-09-18",
        ):
            for method in TOOLS:
                for frequency in ("quarterly", "annual"):
                    yield Query(ticker, method, frequency, cutoff)


def validate_statement(query, result, witnesses):
    observed_periods = set(result["periods"])
    timely_reports = {
        (period, form): filed
        for form, period, filed, _ in reports(query.ticker)
        if form in ("10-K", "10-Q") and "2018" <= period and filed <= query.cutoff
    }
    invalid_annual = sorted(
        period
        for period in observed_periods
        if query.frequency == "annual"
        and (period, "10-Q") in timely_reports
        and (period, "10-K") not in timely_reports
    )
    only_future = sorted(period for period in observed_periods if period > query.cutoff)
    cells = []
    if query.method == "get_cashflow" and query.frequency == "annual":
        capex = result["amounts"]["Capital Expenditure"]
        for item in witnesses:
            if item["ticker"] == query.ticker and item["filed"] <= query.cutoff:
                value = capex.get(item["period"])
                cells.append(
                    {
                        "period": item["period"],
                        "expected": item["usd_millions"],
                        "observed": int(value) if value and value.isdecimal() else None,
                    }
                )
    return {
        "quarterly_ends_in_annual": invalid_annual,
        "period_after_cutoff": only_future,
        "capex": cells,
    }


@cache
def eligible_tags(ticker, cutoff):
    """Index tag visibility by filing date without using reported amounts."""
    return frozenset(
        tag
        for tag, body in facts(ticker)["facts"]["us-gaap"].items()
        if any(
            item["filed"] <= cutoff
            for entries in body["units"].values()
            for item in entries
        )
    )


def statement_signature(phase, query, policy):
    env, code = statement_code(phase)
    mapping = env["_STATEMENTS"][query.method.removeprefix("get_")]
    if policy == "dependencies_and_facts":
        visible = eligible_tags(query.ticker, query.cutoff)
        mapping = [
            (row, tuple(tag for tag in tags if tag in visible)) for row, tags in mapping
        ]
    return (
        tuple(mapping),
        env["_SPANS"][query.frequency],
        env.get("_ANNUAL_FORMS", ()),
        env["_FACTS_URL"],
        code[query.method],
        code["_statement"],
        code["_as_of"],
    )


def reuse_statements(cases, reference):
    rows = []
    store = {}
    for version, (phase, _) in VERSIONS.items():
        for query in cases:
            for policy in POLICIES:
                if policy == "cold":
                    suffix = version
                elif policy == "retain_all":
                    suffix = None
                elif policy == "file_version":
                    suffix = phase
                else:
                    suffix = statement_signature(phase, query, policy)
                key = (policy, query.key, suffix)
                hit = key in store
                if not hit:
                    store[key] = (version, execute(phase, query))
                origin, got = store[key]
                rows.append(
                    {
                        "policy": policy,
                        "version": version,
                        "query": query.key,
                        "queried": not hit,
                        "origin": origin,
                        "matches_fresh": got == reference[phase, query],
                    }
                )
    return rows


def isolated_graphs(binding):
    config = source_ast(f"{binding}_config")
    body = [
        node
        for node in config.body
        if not (
            isinstance(node, ast.Import)
            and any(n.name == "tradingagents.default_config" for n in node.names)
        )
    ]
    env = {"default_config": SimpleNamespace(DEFAULT_CONFIG=DEFAULTS)}
    compile_nodes(body, f"tradingagents_{binding}_config", env)
    compile_nodes(
        functions(source_ast("router"), ("get_vendor",)),
        "tradingagents_vendor_resolution",
        env,
    )
    graph_name = "new_graph" if binding == "run" else "old_graph"
    graph = next(
        n
        for n in source_ast(graph_name).body
        if isinstance(n, ast.ClassDef) and n.name == "TradingAgentsGraph"
    )
    compile_nodes(
        functions(graph, ("propagate", "settle_pending")),
        "tradingagents_run_entry",
        env,
    )
    env["_validate_trade_date"] = lambda text: text
    return env


def route_replay(binding, order, entry, concurrent):
    env = isolated_graphs(binding)
    rendezvous = Barrier(2, timeout=5) if concurrent else None
    observed = {}

    def build(name):
        config = {"tool_vendors": {"get_cashflow": EDGAR} if name == "explicit" else {}}
        # This is the set_config(self.config) call at the pinned graph constructor boundary.
        env["set_config"](config)

        def read(*args, **kwargs):
            if rendezvous is not None:
                rendezvous.wait()
            observed[name] = env["get_vendor"]("fundamental_data", "get_cashflow")

        return SimpleNamespace(
            config=config,
            _run_graph=read,
            _resolve_pending_entries=read,
            checkpoint_scope=lambda *args: nullcontext(None),
        )

    endpoints = {name: build(name) for name in order}

    def run_one(name):
        args = ("AMZN", "2026-09-18") if entry == "propagate" else ("AMZN",)
        env[entry](endpoints[name], *args)

    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as executor:
            tuple(executor.map(run_one, order))
    else:
        for name in order:
            run_one(name)
    return observed


def run():
    verify_sources()
    witnesses = json.loads(WITNESSES.read_text())
    for item in witnesses:
        if not any(
            form == "10-K" and filed == item["filed"] and accession == item["accession"]
            for form, _, filed, accession in reports(item["ticker"])
        ):
            raise ValueError("Witness accession does not match the SEC filing index")
    cases = tuple(suite())
    reference = {
        (phase, query): execute(phase, query)
        for phase in dict.fromkeys(phase for phase, _ in VERSIONS.values())
        for query in cases
    }
    statements = []
    routes = []
    for version, (phase, binding) in VERSIONS.items():
        for query in cases:
            result = reference[phase, query]
            statements.append(
                {
                    "version": version,
                    "query": query.key,
                    **validate_statement(query, result, witnesses),
                }
            )
        for order in (("explicit", "default"), ("default", "explicit")):
            for entry in ("propagate", "settle_pending"):
                for concurrent in (False, True):
                    actual = route_replay(binding, order, entry, concurrent)
                    routes.append(
                        {
                            "version": version,
                            "order": order,
                            "entry": entry,
                            "concurrent": concurrent,
                            "observed": actual,
                            "expected": {"explicit": EDGAR, "default": "yfinance"},
                        }
                    )
    reuse = reuse_statements(cases, reference)
    summary = {}
    for version in VERSIONS:
        checks = [row for row in statements if row["version"] == version]
        cells = [cell for row in checks for cell in row["capex"]]
        selected_routes = [row for row in routes if row["version"] == version]
        summary[version] = {
            "statement_queries": len(checks),
            "capex_cells_correct": sum(c["expected"] == c["observed"] for c in cells),
            "capex_cells": len(cells),
            "annual_quarter_leaks": sum(
                len(r["quarterly_ends_in_annual"]) for r in checks
            ),
            "future_periods": sum(len(r["period_after_cutoff"]) for r in checks),
            "route_scenarios": len(selected_routes),
            "misrouted_calls": sum(
                r["observed"][name] != r["expected"][name]
                for r in selected_routes
                for name in r["expected"]
            ),
        }
    reuse_summary = {}
    for policy in POLICIES:
        rows = [r for r in reuse if r["policy"] == policy]
        reuse_summary[policy] = {
            "checks": len(rows),
            "queries": sum(r["queried"] for r in rows),
            "stale": sum(not r["matches_fresh"] for r in rows),
        }
    OUT.write_text(
        json.dumps(
            {
                "summary": summary,
                "reuse_summary": reuse_summary,
                "routes": routes,
                "statements": statements,
                "reuse": reuse,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps({"versions": summary, "reuse": reuse_summary}, sort_keys=True),
        flush=True,
    )
    return summary, reuse_summary


if __name__ == "__main__":
    run()
