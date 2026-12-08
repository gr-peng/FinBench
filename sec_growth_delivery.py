"""Separate the calculation from the source-selection contract in native QoQ results."""

import ast
import asyncio
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from functools import cache
from hashlib import sha256

import pandas as pd

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as native
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import days

OUT = RESULTS / "sec_growth_delivery.json"
REVISIONS = tuple(history.REVISIONS)
SIGN_METHODS = ("signed", "absolute")
INPUT_METHODS = ("discrete", "largest")


@dataclass(frozen=True)
class FilingPeriod:
    accession: str
    filed: str
    end: str
    quarter: str
    fiscal_year: int
    facts: tuple[tuple[int, int], ...]
    discrete: tuple[int, int]

    def document(self):
        return {
            "accession": self.accession,
            "filed": self.filed,
            "end": self.end,
            "quarter": self.quarter,
            "fiscal_year": self.fiscal_year,
            "facts": self.facts,
            "discrete": self.discrete,
        }


@cache
def filing_series(issuer):
    with gzip.open(native.RAW / f"{issuer}.json.gz", "rt") as file:
        fact = json.load(file)["facts"]["us-gaap"]["NetIncomeLoss"]
    by_period = defaultdict(lambda: defaultdict(set))
    for row in fact["units"]["USD"]:
        if (
            row["form"] != "10-Q"
            or row.get("fp") not in ("Q1", "Q2", "Q3")
            or not row.get("start")
            or not 2018 <= row.get("fy", 0) <= 2025
            or not 0 <= days(row["end"], row["filed"]) <= 100
        ):
            continue
        duration = days(row["start"], row["end"])
        if not 60 <= duration <= 300 or type(row["val"]) is not int:
            continue
        period = row["fy"], row["fp"], row["end"]
        filed = row["filed"], row["accn"]
        by_period[period][filed].add((duration, row["val"]))
    resolved = defaultdict(list)
    for (year, quarter, end), filed in by_period.items():
        filed_on, accession = min(filed)
        facts = tuple(sorted(filed[filed_on, accession]))
        figures = [fact for fact in facts if 60 <= fact[0] <= 120]
        if len(figures) == 1:
            resolved[year, quarter].append(
                FilingPeriod(accession, filed_on, end, quarter, year, facts, figures[0])
            )
    return {key: periods[0] for key, periods in resolved.items() if len(periods) == 1}


def growth(a, b, sign="absolute"):
    if b == 0:
        return None
    return f"{(a - b) / (abs(b) if sign == 'absolute' else b) * 100:.1f}%"


def valid_previous(current, previous):
    return 60 <= days(previous["end"], current["end"]) <= 120


def select(period, mode):
    if mode == "discrete":
        return period["discrete"]
    return max(period["facts"], key=lambda row: row[1])


@cache
def formula_scope(revision):
    """Hash the executable growth component separately from source selection."""
    path = native.SOURCE / history.REVISIONS[revision][1]
    source = ast.parse(path.read_text())
    scopes = [
        node
        for node in ast.walk(source)
        if isinstance(node, ast.For)
        and ast.unparse(node.iter) == "range(len(values) - 1)"
        and any(
            isinstance(inner, ast.Assign)
            and any(isinstance(x, ast.Name) and x.id == "rate" for x in inner.targets)
            for inner in ast.walk(node)
        )
    ]
    if len(scopes) != 1:
        raise ValueError("Cannot isolate the native growth calculation")
    return sha256(ast.dump(scopes[0], include_attributes=False).encode()).hexdigest()


async def capture():
    frames = None
    observed = []

    def series(concept, periods):
        return frames if concept.split(":")[-1] == "NetIncomeLoss" else None

    def observe(stage, quantity, *_):
        if stage == "rendered":
            observed.append(
                {
                    "end": quantity["period_end"].date().isoformat(),
                    "duration": int(quantity["duration_days"]),
                    "accession": quantity["accession"],
                    "value": int(quantity["numeric_value"]),
                }
            )

    tools = {}
    for revision, (helpers, path) in history.REVISIONS.items():
        tools[revision] = native.load_tool(
            helpers,
            series=series,
            trends=native.SOURCE / path,
            observe_selection=observe,
            require_filter_observation=False,
        )
    captures = []
    for issuer in panel.FIRMS:
        filings = filing_series(issuer)
        for (year, q), current in sorted(filings.items()):
            if q == "Q1":
                continue
            prior = filings.get((year, "Q" + str(int(q[1]) - 1)))
            if prior is None or not valid_previous(
                current.document(), prior.document()
            ):
                continue
            if prior.filed > current.filed:
                continue
            alternatives = [("adjacent", prior)]
            earlier = filings.get((year, "Q1"))
            if (
                q == "Q3"
                and earlier
                and earlier.filed <= current.filed
                and 145 <= days(earlier.end, current.end) <= 230
            ):
                alternatives.append(("missing_middle", earlier))
            for workload, comparator in alternatives:
                frames = pd.DataFrame(
                    [
                        {
                            "period_end": pd.Timestamp(date.fromisoformat(period.end)),
                            "duration_days": duration,
                            "numeric_value": value,
                            "fiscal_period": period.quarter,
                            "accession": period.accession,
                        }
                        for period in (current, comparator)
                        for duration, value in period.facts
                    ]
                )
                for revision, tool in tools.items():
                    observed.clear()
                    result = await tool(
                        issuer, concepts=["net_income"], period="quarterly", periods=2
                    )
                    output = result.get("trends", {}).get("net_income", {})
                    values = output.get("values", [])
                    growths = output.get("growth_rates", [])
                    if len(values) != 2 or len(growths) != 1 or len(observed) != 2:
                        raise ValueError(
                            f"Missing native growth response for {issuer} {year} {q} "
                            f"{workload} at {revision}: {result!r}, rendered {observed!r}"
                        )
                    if [v["value"] for v in values] != [v["value"] for v in observed]:
                        raise ValueError(
                            "Growth operands are not bound to their native rows"
                        )
                    a, b = observed
                    verified = [
                        (o["duration"], o["value"]) in period.facts
                        and (o["accession"], o["end"]) == (period.accession, period.end)
                        for o, period in zip(
                            observed, (current, comparator), strict=True
                        )
                    ]
                    if not all(verified):
                        raise ValueError("Emitted operand lacks a pinned fiscal fact")
                    reported = growths[0]["growth"]
                    if growths[0]["period"] != values[0]["period"]:
                        raise ValueError(
                            "Growth was attached to a different output period"
                        )
                    captures.append(
                        {
                            "issuer": issuer,
                            "revision": revision,
                            "workload": workload,
                            "kernel": formula_scope(revision),
                            "cutoff": current.filed,
                            "current": current.document(),
                            "prior": comparator.document(),
                            "observed": observed.copy(),
                            "reported": reported,
                            "reference": growth(current.discrete[1], prior.discrete[1])
                            if workload == "adjacent"
                            else None,
                        }
                    )
    return captures


def scope_matches(row):
    return valid_previous(row["current"], row["prior"]) and all(
        (observed["duration"], observed["value"]) == tuple(row[key]["discrete"])
        for observed, key in zip(row["observed"], ("current", "prior"), strict=True)
    )


def diagnose(rows):
    result = {}
    for row in rows:
        stats = result.setdefault(row["revision"], Counter())
        scoped = scope_matches(row)
        growth_output = row["reported"]
        expected = row["reference"]
        stats.update(
            rows=1,
            adjacent=row["workload"] == "adjacent",
            missing_middle=row["workload"] == "missing_middle",
            kernel_wrong=growth_output
            != growth(*(o["value"] for o in row["observed"])),
            wrong_number=growth_output != expected,
            unsafe_scope=growth_output is not None and not scoped,
            bad_scope_equal=growth_output is not None
            and not scoped
            and growth_output == expected,
            safe_publication=growth_output is not None
            and growth_output == expected
            and scoped,
            recoverable=expected is not None
            and (not scoped or growth_output != expected),
        )
    return result


def run():
    panel.verify_inputs()
    rows = asyncio.run(capture())
    kernels = {version: formula_scope(version) for version in REVISIONS}
    result = {"rows": rows, "kernels": kernels, "summary": diagnose(rows)}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(rows)} actual quarterly growth responses with operand receipts",
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
