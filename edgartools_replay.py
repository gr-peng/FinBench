"""Replay a pinned public edgartools defect against SEC facts with offline data loaders."""

import argparse
import ast
import asyncio
import datetime as dt
import gzip
import hashlib
import json
import logging
from collections import Counter, defaultdict
from functools import cache
from types import SimpleNamespace

import pandas as pd

from benchmark import ROOT
from fetch_data import FIRMS, RAW, download

SOURCE = ROOT / "data" / "edgartools"
OUT = ROOT / "native_route_results" / "edgartools_regression.json"
COVERAGE = OUT.with_name("edgartools_coverage.json")
REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
TAGS = (REVENUE, "SalesRevenueNet", "Revenues")
NAMES = {
    "_prefer_consolidated_totals",
    "_of_period_type",
    "_concept_series",
    "edgar_trends",
}
VARIANTS = (
    ("upstream_before", "before", None),
    ("upstream_after", "after", None),
    ("drop_upgrade", "before", "drop_upgrade"),
    ("deduplicated_only", "before", "deduplicated_only"),
    ("quarterly_only", "before", "quarterly_only"),
    ("filtered_window", "before", "filtered_window"),
)


def verify_sources():
    manifest = json.loads((SOURCE / "sources.json").read_text())
    for row in manifest:
        if (
            hashlib.sha256((SOURCE / row["file"]).read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError("Unexpected upstream source for " + row["file"])
    met = json.loads((SOURCE / "met_companyfacts.json").read_text())
    insurance = json.loads((SOURCE / "insurance_companyfacts.json").read_text())
    for source in [met, *insurance]:
        if not (RAW / source["file"]).is_file():
            raise FileNotFoundError(
                "Missing Companyfacts snapshot for " + source["file"]
            )
        download(source["file"], source["url"], source)


def compile_nodes(nodes, label, namespace):
    fragment = ast.Module(body=nodes, type_ignores=[])
    exec(
        compile(ast.fix_missing_locations(fragment), label, "exec", dont_inherit=True),
        namespace,
    )


class BoundedEdit(ast.NodeTransformer):
    """Change only the input to the original consolidated total helper."""

    def __init__(self, mode, replacement=None):
        self.mode = mode
        self.replacement = replacement
        self.edits = 0

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "_prefer_consolidated_totals"
        ):
            if self.replacement is not None:
                result = self.replacement
            elif self.mode == "drop_upgrade":
                result = node.args[1]
            elif self.mode == "deduplicated_only":
                node.args[0] = node.args[1]
                result = node
            elif self.mode in {"filtered_window", "quarterly_only"}:
                period = (
                    ast.Name("period", ast.Load())
                    if self.mode == "filtered_window"
                    else ast.Constant("quarterly")
                )
                node.args[0] = ast.Call(
                    ast.Name("_of_period_type", ast.Load()),
                    [ast.Name("ts", ast.Load()), period],
                    [],
                )
                result = node
            else:
                return node
            self.edits += 1
            return ast.copy_location(result, node)
        return node


class ObserveSelection(ast.NodeTransformer):
    """Emit raw intermediates immediately after filtering and before rendering."""

    def __init__(self):
        self.stages = set()

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        call = node.value
        if (
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "_of_period_type"
            and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"filtered", "period_rows"}
        ):
            self.stages.add("filtered")
            receipt = ast.Expr(ast.Call(
                ast.Name("_observe_selection", ast.Load()),
                [ast.Constant("filtered"), ast.Name(node.targets[0].id, ast.Load())], [],
            ))
            return [node, ast.copy_location(receipt, node)]
        return node

    def visit_Expr(self, node):
        node = self.generic_visit(node)
        call = node.value
        if (
            isinstance(call, ast.Call) and ast.unparse(call.func) == "values.append"
            and len(call.args) == 1 and ast.unparse(call.args[0]) == "entry"
        ):
            self.stages.add("rendered")
            receipt = ast.Expr(ast.Call(
                ast.Name("_observe_selection", ast.Load()),
                [ast.Constant("rendered"), ast.Name("row", ast.Load())], [],
            ))
            return [ast.copy_location(receipt, node), node]
        return node


class ObserveAmountOrigin(ast.NodeTransformer):
    """Record the candidates behind the numeric value selected by consolidation."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.branches = set()

    def visit_Return(self, node):
        expression = ast.unparse(node.value) if node.value else ""
        if expression not in {"candidate", "row.numeric_value"}:
            return node
        self.branches.add(expression)
        args = [
            ast.Constant("substituted" if expression == "candidate" else "retained"),
            ast.Name("row", ast.Load()),
            node.value,
            ast.Name(self.candidates, ast.Load()),
        ]
        call = ast.Expr(ast.Call(ast.Name("_observe_selection", ast.Load()), args, []))
        return [ast.copy_location(call, node), node]


def load_tool(
    version,
    frames=None,
    transformation=None,
    *,
    series=None,
    trends=None,
    replacement=None,
    observe_selection=None,
    require_filter_observation=True,
):
    if series is None:

        def series(name, periods):
            return frames.get(name)

    namespaces = {
        "__name__": "captured_edgartools",
        "logger": logging.getLogger("edgartools.capture"),
        "tool": None,
        "success": lambda data, **kwargs: data,
        "error": lambda message, **kwargs: {"error": message},
        "get_error_suggestions": lambda error: [],
        "ERROR_SUGGESTIONS": {},
        "resolve_company": lambda key: SimpleNamespace(
            name=key,
            cik=key,
            get_facts=lambda: SimpleNamespace(time_series=series),
        ),
    }
    if observe_selection is not None:
        namespaces["_observe_selection"] = observe_selection
    utils = ast.parse((SOURCE / f"entity_utils_{version}.py").read_text())
    helpers = [
        node
        for node in utils.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "is_consolidated_total_over"
        )
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "_CONSOLIDATED_TOTAL_FACTOR"
                for t in node.targets
            )
        )
    ]
    if len(helpers) != 2:
        raise ValueError("Pin changed the upstream revenue helper")
    compile_nodes(helpers, f"edgartools-{version}:entity/utils.py", namespaces)
    path = trends or SOURCE / f"trends_{version}.py"
    source = ast.parse(path.read_text())
    body = []
    for node in source.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name)
            and t.id
            in {
                "CONCEPT_MAP",
                "_ANNUAL_DAYS",
                "_QUARTERLY_DAYS",
                "_FACT_ROW_CAP",
                "_CONSOLIDATED_TOTAL_CONCEPTS",
            }
            for t in node.targets
        ):
            body.append(node)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in NAMES
        ):
            if node.name == "edgar_trends":
                node.decorator_list = []
                if transformation or replacement is not None:
                    editor = BoundedEdit(transformation, replacement)
                    node = editor.visit(node)
                    if editor.edits != 1:
                        raise ValueError(
                            "Expected one consolidated-total call to modify"
                        )
                if observe_selection is not None:
                    observer = ObserveSelection()
                    node = observer.visit(node)
                    required = {"filtered", "rendered"} if require_filter_observation else {"rendered"}
                    if not required.issubset(observer.stages):
                        raise ValueError("The pinned trends function changed its observation points")
            if node.name == "_prefer_consolidated_totals":
                if observe_selection is not None:
                    observer = ObserveAmountOrigin(node.args.args[0].arg)
                    node = observer.visit(node)
                    if observer.branches != {"candidate", "row.numeric_value"}:
                        raise ValueError("The consolidation helper changed its amount selection")
                node.body = [
                    line
                    for line in node.body
                    if not (
                        isinstance(line, ast.ImportFrom)
                        and line.module == "edgar.entity.utils"
                    )
                ]
            body.append(node)
    compile_nodes(body, str(path), namespaces)
    return namespaces["edgar_trends"]


def shape(end, duration, value, fiscal_period):
    return {
        "period_end": dt.date.fromisoformat(end),
        "duration_days": duration,
        "numeric_value": value,
        "fiscal_period": fiscal_period,
    }


@cache
def company_facts(ticker):
    facts = json.loads(gzip.decompress((RAW / f"{ticker}.json.gz").read_bytes()))[
        "facts"
    ]["us-gaap"]
    return {tag: facts.get(tag, {}).get("units", {}).get("USD", []) for tag in TAGS}


def shape_facts(records):
    grouped = defaultdict(list)
    for tag, row in records:
        start = dt.date.fromisoformat(row["start"])
        end = dt.date.fromisoformat(row["end"])
        grouped[tag].append(
            shape(row["end"], (end - start).days, row["val"], row["fp"])
        )
    return {"us-gaap:" + tag: pd.DataFrame(rows) for tag, rows in grouped.items()}


def from_filings(ticker, accession, expected_end):
    return shape_facts(
        (tag, row)
        for tag, rows in company_facts(ticker).items()
        for row in rows
        if row["accn"] == accession and row["end"] == expected_end and "start" in row
    )


def experiments():
    for ticker, accession, end, period, expected in (
        ("AAPL", "0000320193-26-000020", "2026-06-27", "quarterly", 109_417_000_000),
        ("AAPL", "0000320193-26-000013", "2026-03-28", "quarterly", 111_184_000_000),
        ("AMZN", "0001018724-26-000026", "2026-06-30", "quarterly", 200_606_000_000),
        ("MET", "0001099219-26-000062", "2026-09-30", "quarterly", 20_522_000_000),
        ("MET", "0001099219-26-000013", "2025-12-31", "annual", 77_084_000_000),
    ):
        yield ticker, accession, "SEC Companyfacts", period, from_filings(
            ticker, accession, end
        ), expected
    yield (
        "MET",
        "Q3-2026",
        "upstream regression fixture",
        "quarterly",
        {
            "us-gaap:"
            + REVENUE: pd.DataFrame(
                [
                    shape("2026-09-30", 91, 728_000_000, "Q3"),
                    shape("2026-09-30", 272, 2_186_000_000, "Q3"),
                ]
            ),
            "us-gaap:Revenues": pd.DataFrame(
                [
                    shape("2026-09-30", 91, 20_522_000_000, "Q3"),
                    shape("2026-09-30", 272, 58_750_000_000, "Q3"),
                ]
            ),
        },
        20_522_000_000,
    )
    yield (
        "MET",
        "FY-2025",
        "upstream regression fixture",
        "annual",
        {
            "us-gaap:"
            + REVENUE: pd.DataFrame([shape("2025-12-31", 364, 2_436_000_000, "FY")]),
            "us-gaap:Revenues": pd.DataFrame(
                [
                    shape("2025-12-31", 364, 77_084_000_000, "FY"),
                    shape("2025-12-31", 730, 200_000_000_000, "FY"),
                ]
            ),
        },
        77_084_000_000,
    )


def evaluate(cases, variants=VARIANTS):
    outputs = []
    for ticker, accession, source, period, frames, expected in cases:
        for name, version, transform in variants:
            tool = load_tool(version, frames, transform)
            result = asyncio.run(
                tool(ticker, concepts=["revenue"], period=period, periods=1)
            )
            values = result["trends"]["revenue"]["values"]
            actual = int(values[0]["value"])
            outputs.append(
                {
                    "variant": name,
                    "ticker": ticker,
                    "accession": accession,
                    "source": source,
                    "period_type": period,
                    "observed": actual,
                    "expected": expected,
                    "ok": actual == expected,
                }
            )
    return outputs


def cohort(tickers):
    """Quarterly filing groups with both a direct and a cumulative USD observation."""
    for ticker in sorted(tickers):
        by_accession = defaultdict(list)
        for tag, rows in company_facts(ticker).items():
            for row in rows:
                if (
                    row["form"] == "10-Q"
                    and row["fp"] in {"Q2", "Q3"}
                    and "start" in row
                ):
                    by_accession[row["accn"]].append((tag, row))
        for accession, reported in sorted(by_accession.items()):
            latest = max(row["end"] for _, row in reported)
            records = [(tag, row) for tag, row in reported if row["end"] == latest]
            frames = shape_facts(records)
            amounts_by_window = defaultdict(set)
            for df in frames.values():
                for row in df.itertuples():
                    if 60 <= row.duration_days <= 120:
                        amounts_by_window["quarter"].add(row.numeric_value)
                    elif 150 <= row.duration_days <= 290:
                        amounts_by_window["ytd"].add(row.numeric_value)
            if len(amounts_by_window["quarter"]) != 1 or not amounts_by_window["ytd"]:
                continue
            expected = next(iter(amounts_by_window["quarter"]))
            yield ticker, accession, "SEC Companyfacts cohort", "quarterly", frames, expected


def summarize_coverage(outputs):
    by_ticker = defaultdict(Counter)
    passed = Counter({variant[0]: 0 for variant in VARIANTS})
    for row in outputs:
        if row["variant"] == "upstream_before":
            by_ticker[row["ticker"]]["evaluated"] += 1
        if not row["ok"]:
            by_ticker[row["ticker"]][row["variant"] + "_incorrect"] += 1
        passed[row["variant"]] += row["ok"]
    return {
        "issuers": len(by_ticker),
        "filings": sum(r["evaluated"] for r in by_ticker.values()),
        "passed": dict(passed),
        "by_issuer": dict(by_ticker),
        "rows": outputs,
    }


def coverage():
    summary = {
        "primary": summarize_coverage(evaluate(cohort(FIRMS))),
        "insurance_holdout": summarize_coverage(evaluate(cohort({"ALL", "PRU"}))),
    }
    COVERAGE.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    for group, result in summary.items():
        print(group, {key: result[key] for key in ("issuers", "filings", "passed")})
    return summary


def run():
    verify_sources()
    outputs = evaluate(experiments())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n")
    for row in outputs:
        if not row["ok"] or row["variant"] == "upstream_after":
            print(
                row["ticker"],
                row["accession"],
                row["variant"],
                row["observed"],
                row["expected"],
            )
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args()
    run()
    if args.coverage:
        coverage()
