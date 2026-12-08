"""Replay actual EdgarTools net-income growth semantics across input signs."""

import asyncio
import gzip
import json
from collections import Counter, defaultdict

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as native
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import days

OUT = RESULTS / "sec_native_growth.json"


def original_years(issuer):
    with gzip.open(native.RAW / f"{issuer}.json.gz", "rt") as stream:
        raw = json.load(stream)
    by_end = defaultdict(list)
    for row in (
        raw["facts"]["us-gaap"].get("NetIncomeLoss", {}).get("units", {}).get("USD", ())
    ):
        if (
            row["form"] == "10-K"
            and row.get("start")
            and row["end"] >= "2015-01-01"
            and 345 <= days(row["start"], row["end"]) <= 380
        ):
            by_end[row["end"]].append(row)
    by_year = defaultdict(list)
    for end, records in sorted(by_end.items()):
        first = min(r["filed"] for r in records)
        original = [r for r in records if r["filed"] == first]
        scopes = {(r["start"], r["val"], r["accn"]) for r in original}
        if len(scopes) == 1:
            by_year[end[:4]].append(original[0])
    return {year: rows[0] for year, rows in by_year.items() if len(rows) == 1}


async def capture():
    records = []
    for ticker in panel.FIRMS:
        years = original_years(ticker)
        if len(years) < 2:
            continue
        frames = native.shape_facts(("NetIncomeLoss", row) for row in years.values())
        for revision in panel.REVISIONS:
            helpers, file = history.REVISIONS[revision]
            tool = native.load_tool(helpers, frames, trends=native.SOURCE / file)
            response = await tool(
                ticker, concepts=["net_income"], period="annual", periods=15
            )
            result = response.get("trends", {}).get("net_income", {})
            cells = result.get("values", [])
            growth = result.get("growth_rates", [])
            if len(growth) != max(0, len(cells) - 1):
                raise ValueError(
                    "The response lacks growth results for some annual operands"
                )
            for current, prior, reported in zip(
                cells[:-1], cells[1:], growth, strict=True
            ):
                a, b = years[current["period"]], years[prior["period"]]
                if (a["val"], b["val"]) != (current["value"], prior["value"]):
                    raise ValueError(
                        "The emitted operands differ from the filed annual cells"
                    )
                if reported["period"] != current["period"]:
                    raise ValueError("Growth refers to another reporting period")
                if not 345 <= days(b["end"], a["end"]) <= 380 or b["val"] == 0:
                    continue
                diff = a["val"] - b["val"]
                records.append(
                    {
                        "issuer": ticker,
                        "revision": revision,
                        "current_period": a["end"],
                        "prior_period": b["end"],
                        "current_accession": a["accn"],
                        "prior_accession": b["accn"],
                        "current": a["val"],
                        "prior": b["val"],
                        "tool_growth": reported["growth"],
                        "signed": f"{diff / b['val'] * 100:.1f}%",
                        "absolute": f"{diff / abs(b['val']) * 100:.1f}%",
                    }
                )
    return records


def grade(rows):
    summary = defaultdict(Counter)
    for row in rows:
        totals = summary["negative_prior" if row["prior"] < 0 else "positive_prior"]
        totals.update(
            observations=1,
            different=row["signed"] != row["absolute"],
            signed_correct=row["signed"] == row["tool_growth"],
            absolute_correct=row["absolute"] == row["tool_growth"],
        )
    split = []
    issuers = sorted({row["issuer"] for row in rows})
    for revision in panel.REVISIONS:
        for fold in range(3):
            held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
            available = [
                row
                for row in rows
                if row["revision"] == revision and row["issuer"] not in held
            ]
            # A single archived contrast can invalidate a formula, while every
            # observed positive-denominator row leaves both formulas viable.
            audit = next(
                (row for row in available if row["signed"] != row["absolute"]), None
            )
            test = [
                row
                for row in rows
                if row["revision"] == revision and row["issuer"] in held
            ]
            surviving = (
                ("signed", "absolute")
                if audit is None
                else tuple(
                    key
                    for key in ("signed", "absolute")
                    if audit[key] == audit["tool_growth"]
                )
            )
            totals = Counter(released=0, wrong=0, uncertain=0, legacy_wrong=0)
            for row in test:
                values = {row[key] for key in surviving}
                totals["legacy_wrong"] += row["signed"] != row["tool_growth"]
                if len(values) == 1:
                    totals["released"] += 1
                    totals["wrong"] += next(iter(values)) != row["tool_growth"]
                else:
                    totals["uncertain"] += 1
            split.append(
                {
                    "revision": revision,
                    "fold": fold,
                    "held": sorted(held),
                    "audit_issuer": audit["issuer"] if audit else None,
                    "metrics": dict(totals),
                }
            )
    return summary, split


def run():
    panel.verify_inputs()
    rows = asyncio.run(capture())
    summary, split = grade(rows)
    result = {"rows": rows, "summary": summary, "issuer_holdout": split}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(rows)} actual growth results across {len(panel.REVISIONS)} tool revisions",
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
