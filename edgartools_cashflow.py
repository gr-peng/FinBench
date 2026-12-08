"""Replay the public operating cash flow subtotal bug from EdgarTools issue #1987."""

import ast
import datetime as dt
import gzip
import hashlib
import json
import warnings
from collections import defaultdict
from functools import cache
from types import SimpleNamespace

from edgartools_replay import SOURCE, compile_nodes
from fetch_data import RAW, download
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "edgartools_cashflow.json"
GROUP = "operating_cash_flow"
TOTAL = "NetCashProvidedByUsedInOperatingActivities"
CONTINUING = TOTAL + "ContinuingOperations"
DISCONTINUED = "CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations"
METHODS = {"get_concept", "get_fact", "_has_discontinued_operating_cash"}
CASES = (
    ("SIF", "0001628280-25-058405", "2025-09-30", "2025-FY", None),
    ("T", "0000732717-26-000297", "2026-06-30", "2026-Q2", None),
    ("T", "0000732717-26-000297", "2025-06-30", "2026-Q2", 18_812_000_000),
    ("GE", "0000040545-24-000027", "2023-12-31", "2023-FY", 5_179_000_000),
)


def verify_sources():
    source_manifest = json.loads((SOURCE / "cash_sources.json").read_text())
    for row in source_manifest:
        if (
            hashlib.sha256((SOURCE / row["file"]).read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError("Unexpected upstream source for " + row["file"])
    data_manifest = json.loads((SOURCE / "cash_companyfacts.json").read_text())
    for row in data_manifest:
        if not (RAW / row["file"]).is_file():
            raise FileNotFoundError("Missing Companyfacts snapshot for " + row["file"])
        download(row["file"], row["url"], row)


def normalize_usd(fact, target_unit, apply_scale, strict_unit_match):
    if target_unit != "USD" or fact.unit != "USD" or fact.scale != 0:
        raise ValueError("Replay supports original unscaled USD amounts")
    return SimpleNamespace(
        success=True, value=fact.numeric_value, normalized_unit="USD"
    )


@cache
def compile_lookup(version, predicate=None):
    path = SOURCE / f"cash_entity_facts_{version}.py"
    tree = ast.parse(path.read_text())
    lookup = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EntityFacts"
    )
    lookup.body = [
        node
        for node in lookup.body
        if isinstance(node, ast.FunctionDef) and node.name in METHODS
    ]
    for method in lookup.body:
        if method.name == "get_concept":
            method.body = [
                node for node in method.body if not isinstance(node, ast.ImportFrom)
            ]
            if predicate is not None:
                build_result = next(
                    node
                    for node in method.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_build_result"
                )
                build_result.body[:0] = ast.parse(
                    "discontinued = self._fact_index['by_concept'].get("
                    + repr("us-gaap:" + DISCONTINUED)
                    + ", ())\n"
                    "if " + predicate + ":\n"
                    "    return None\n"
                ).body
    group = SimpleNamespace(name=GROUP, synonyms=(TOTAL, CONTINUING), basis=None)
    globals_ = {
        "get_synonym_groups": lambda: SimpleNamespace(
            get_group=lambda name: group if name == GROUP else None
        ),
        "UnitNormalizer": SimpleNamespace(get_normalized_value=normalize_usd),
        "normalize_period_to_entity_facts": lambda period: period,
        "date": dt.date,
        "warnings": warnings,
    }
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    compile_nodes([future, lookup], str(path), globals_)
    return globals_["EntityFacts"]


@cache
def company_facts(ticker):
    return json.loads(gzip.decompress((RAW / f"{ticker}.json.gz").read_bytes()))[
        "facts"
    ]["us-gaap"]


def populate(lookup, ticker, accession, end):
    by_concept = defaultdict(list)
    for tag in (TOTAL, CONTINUING, DISCONTINUED):
        rows = company_facts(ticker).get(tag, {}).get("units", {}).get("USD", [])
        qualified = "us-gaap:" + tag
        for row in rows:
            if row["accn"] != accession or (tag != DISCONTINUED and row["end"] != end):
                continue
            fact = SimpleNamespace(
                concept=qualified,
                numeric_value=row["val"],
                fiscal_year=row["fy"],
                fiscal_period=row["fp"],
                filing_date=dt.date.fromisoformat(row["filed"]),
                period_start=dt.date.fromisoformat(row["start"]),
                period_end=dt.date.fromisoformat(row["end"]),
                is_dimensioned=False,
                unit="USD",
                scale=0,
            )
            by_concept[qualified].append(fact)
            by_concept[tag].append(fact)
    lookup._fact_index = {"by_concept": by_concept}
    return by_concept


def evaluate():
    variants = ("before", "after", "always_abstain", "same_fiscal_label", "zero_counts")
    for ticker, accession, end, period, expected in CASES:
        for variant in variants:
            lookup = compile_lookup("before" if variant == "before" else "after")()
            facts = populate(lookup, ticker, accession, end)
            discontinued = facts["us-gaap:" + DISCONTINUED]
            if variant == "always_abstain":
                lookup._has_discontinued_operating_cash = lambda continuing: True
            elif variant == "same_fiscal_label":
                lookup._has_discontinued_operating_cash = lambda continuing: any(
                    f.fiscal_year == continuing.fiscal_year
                    and f.fiscal_period == continuing.fiscal_period
                    and f.numeric_value != 0
                    for f in discontinued
                )
            elif variant == "zero_counts":
                lookup._has_discontinued_operating_cash = lambda continuing: any(
                    f.period_start == continuing.period_start
                    and f.period_end == continuing.period_end
                    for f in discontinued
                )
            result = lookup.get_concept(GROUP, period, "USD", return_metadata=True)
            yield {
                "ticker": ticker,
                "accession": accession,
                "end": end,
                "fiscal_label": period,
                "variant": variant,
                "expected": expected,
                "observed": result["value"] if result else None,
                "tag": result["tag_used"] if result else None,
                "ok": (result["value"] if result else None) == expected,
            }


def run():
    verify_sources()
    rows = list(evaluate())
    OUT.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    for row in rows:
        if row["variant"] in {"before", "after"}:
            print(
                row["ticker"],
                row["end"],
                row["variant"],
                row["observed"],
                row["expected"],
            )
    return rows


if __name__ == "__main__":
    run()
