"""Find real filing pairs that no predicate in a metadata-limited edit surface can separate."""

import itertools
import json
import math
from collections import defaultdict

import edgartools_cashflow as cash
from edgartools_cashflow_render import OUT as MODEL_RENDER
from edgartools_model_repair import Call
from edgartools_patch_space import CASH_DATES, CASH_FIELDS
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "edgartools_alias_audit.json"


def public_views():
    """Enumerate filing inputs without asking the reporting contract for an answer."""
    for ticker in ("GE", "SIF", "T"):
        rows = (
            cash.company_facts(ticker)
            .get(cash.CONTINUING, {})
            .get("units", {})
            .get("USD", [])
        )
        keys = {
            (r["accn"], r["end"], f"{r['fy']}-{r['fp']}")
            for r in rows
            if r["end"] >= "2023-01-01"
            and r["form"] in {"10-K", "10-Q"}
            and r.get("fy") is not None
            and r.get("fp")
        }
        for accession, end, label in sorted(keys):
            tool = cash.compile_lookup("before")()
            facts = cash.populate(tool, ticker, accession, end)
            tool._suppress_warnings = True
            selected = tool.get_fact(cash.CONTINUING, label)
            if selected is None or tool.get_fact(cash.TOTAL, label) is not None:
                continue
            discontinued = facts[cash.DISCONTINUED]
            yield {
                "ticker": ticker,
                "accession": accession,
                "end": end,
                "label": label,
                "selected": selected,
                "discontinued": discontinued,
            }


def acquire():
    """Enumerate actual comparator views holding accessions and namespaces fixed."""
    for row in public_views():
        selected = row["selected"]
        missing = any(
            f.period_start == selected.period_start
            and f.period_end == selected.period_end
            and f.unit == selected.unit
            and not f.is_dimensioned
            and f.numeric_value not in (0, None)
            for f in row["discontinued"]
        )
        yield {**row, "needs_missing": missing}


def projection(row, extra):
    fields = sorted(CASH_FIELDS | set(extra))
    selected = tuple(getattr(row["selected"], field) for field in fields)
    discontinued = tuple(
        (*[getattr(fact, field) for field in fields], fact.numeric_value)
        for fact in row["discontinued"]
    )
    return selected, discontinued


def compare(rows, extra):
    groups = defaultdict(list)
    for row in rows:
        groups[projection(row, extra)].append(row)
    conflicts = []
    candidates = 0
    total_ceil = 0
    for group in groups.values():
        missing = [row for row in group if row["needs_missing"]]
        observed = [row for row in group if not row["needs_missing"]]
        total_ceil += max(len(missing), len(observed))
        candidates += math.comb(len(group), 2)
        for left, right in itertools.product(missing, observed):
            conflicts.append((left, right))
    return {
        "candidate_pairs": candidates,
        "conflict_pairs": conflicts,
        "max_correct": total_ceil,
    }


def run():
    cash.verify_sources()
    rows = list(acquire())
    calls = {
        (row["accession"], row["end"]): Call(
            "cash_flow",
            row["ticker"],
            row["accession"],
            row["label"],
            None if row["needs_missing"] else row["selected"].numeric_value,
            row["end"],
        )
        for row in rows
    }
    if any(call.execute(version="after") != call.expected for call in calls.values()):
        raise ValueError(
            "The published code disagrees with the reporting contract on an audit case"
        )
    counts = {}
    for size in range(len(CASH_DATES) + 1):
        for fields in itertools.combinations(sorted(CASH_DATES), size):
            measured = compare(rows, fields)
            summary = {
                "candidate_pairs": measured["candidate_pairs"],
                "max_correct": measured["max_correct"],
                "conflicts": [
                    [
                        {
                            k: r[k]
                            for k in (
                                "ticker",
                                "accession",
                                "end",
                                "label",
                                "needs_missing",
                            )
                        }
                        for r in pair
                    ]
                    for pair in measured["conflict_pairs"]
                ],
            }
            counts["+".join(fields) or "restricted"] = summary
    report = {
        "lookup_views": len(rows),
        "issuers": sorted({row["ticker"] for row in rows}),
        "projections": counts,
    }
    if MODEL_RENDER.exists():
        # The generation experiments exposed the SIF incident and the AT&T Q2 comparison.
        disclosed = {cash.CASES[0][1], cash.CASES[2][1]}
        other_filings = [
            call for call in calls.values() if call.accession not in disclosed
        ]
        outputs = json.loads(MODEL_RENDER.read_text())["rows"]
        report["transfer"] = [
            {
                "incident": row["incident"],
                "typed": row["typed"],
                "structured": row["structured"],
                "replayed": row["replayed"],
                "deployed": row["chosen"] is not None,
                "passed": sum(
                    call.execute(row["chosen"]) == call.expected
                    for call in other_filings
                ),
                "total": len(other_filings),
            }
            for row in outputs
        ]
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        {
            "views": len(rows),
            "conflicts": {k: len(v["conflicts"]) for k, v in counts.items()},
        },
        flush=True,
    )
    return report


if __name__ == "__main__":
    run()
