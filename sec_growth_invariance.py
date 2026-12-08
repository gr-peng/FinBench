"""Replay endpoint-preserving omissions against the real EdgarTools CAGR path."""

import asyncio
import json
from collections import Counter
from decimal import Decimal, localcontext
from functools import cache
from itertools import pairwise

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as native
import sec_native_growth as annual
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import days

OUT = RESULTS / "sec_growth_invariance.json"
REVISIONS = tuple(history.REVISIONS)


@cache
def years_for(issuer):
    return annual.original_years(issuer)


def windows():
    for issuer in panel.FIRMS:
        source = years_for(issuer)
        years = sorted(source)
        for i in range(0, len(years) - 4, 2):
            window = tuple(years[i : i + 5])
            facts = [source[year] for year in window]
            if int(window[-1]) - int(window[0]) != 4:
                continue
            if any(row.get("fp") != "FY" for row in facts):
                continue
            if any(
                not 345 <= days(a["end"], b["end"]) <= 380 for a, b in pairwise(facts)
            ):
                continue
            if facts[0]["val"] <= 0 or facts[-1]["val"] <= 0:
                continue
            yield issuer, window


def endpoints(issuer, years):
    facts = years_for(issuer)
    first, last = (facts[str(year)] for year in (min(years), max(years)))
    return [
        {"end": row["end"], "accession": row["accn"], "value": row["val"]}
        for row in (first, last)
    ]


def span_percent(first, last, periods):
    if min(first, last, periods) <= 0:
        return None
    with localcontext() as context:
        context.prec = 52
        exponent = (Decimal(last) / Decimal(first)).ln() / Decimal(periods)
        return f"{(exponent.exp() - 1) * 100:.1f}%"


class Native:
    def __init__(self, revision):
        helpers, path = history.REVISIONS[revision]
        self.revision = revision
        self.frames = None

        def series(concept, periods):
            return (
                self.frames.get("us-gaap:NetIncomeLoss")
                if concept.split(":")[-1] == "NetIncomeLoss"
                else None
            )

        self.tool = native.load_tool(
            helpers, series=series, trends=native.SOURCE / path
        )

    async def capture(self, issuer, chosen_years):
        chosen = tuple(sorted(chosen_years))
        facts = years_for(issuer)
        self.frames = native.shape_facts(
            ("NetIncomeLoss", facts[year]) for year in chosen
        )
        result = await self.tool(
            issuer,
            concepts=["net_income"],
            period="annual",
            periods=len(chosen),
            include_growth=True,
        )
        topic = result.get("trends", {}).get("net_income", {})
        values = [
            (cell["period"], int(cell["value"])) for cell in topic.get("values", ())
        ]
        if values != [(year, facts[year]["val"]) for year in reversed(chosen)]:
            raise ValueError(
                f"Native CAGR operands lost their binding for {issuer} {self.revision}: "
                f"expected {chosen!r}, observed {values!r}, payload {topic!r}"
            )
        return {
            "cagr": topic.get("cagr"),
            "reported_years": topic.get("cagr_years"),
            "years": list(chosen),
            "endpoints": endpoints(issuer, chosen),
        }


def elapsed(record):
    return int(record["years"][-1]) - int(record["years"][0])


def correct_cagr(record):
    return span_percent(*(x["value"] for x in record["endpoints"]), elapsed(record))


def grade_pair(original, followup):
    if original["endpoints"] != followup["endpoints"] or elapsed(original) != elapsed(
        followup
    ):
        raise ValueError("Invalid invariant test: the follow-up moved an endpoint")
    expected = correct_cagr(original)
    native_wrong = followup["cagr"] != expected
    return {
        "expected": expected,
        "changed": original["cagr"] != followup["cagr"],
        "native_wrong": native_wrong and followup["cagr"] is not None,
        "native_missing": followup["cagr"] is None,
    }


async def all_replays():
    cohort = tuple(windows())
    records = []
    for version in REVISIONS:
        replay = Native(version)
        for issuer, years in cohort:
            full = await replay.capture(issuer, years)
            sparse = await replay.capture(issuer, (years[0], years[2], years[-1]))
            endpoints_only = await replay.capture(issuer, (years[0], years[-1]))
            cropped = await replay.capture(issuer, years[:-1])
            records.append(
                {
                    "issuer": issuer,
                    "revision": version,
                    "full": full,
                    "sparse": sparse,
                    "endpoints_only": endpoints_only,
                    "cropped": cropped,
                    "sparse_test": grade_pair(full, sparse),
                    "endpoint_test": grade_pair(full, endpoints_only),
                }
            )
    return records


def run():
    panel.verify_inputs()
    rows = asyncio.run(all_replays())
    summary = {}
    for row in rows:
        totals = summary.setdefault(row["revision"], Counter())
        totals.update(
            windows=1,
            contiguous_errors=row["full"]["cagr"] != correct_cagr(row["full"]),
            sparse_changed=row["sparse_test"]["changed"],
            sparse_errors=row["sparse_test"]["native_wrong"],
            endpoint_missing=row["endpoint_test"]["native_missing"],
            cropped_endpoint_wrong=row["cropped"]["endpoints"]
            != row["full"]["endpoints"],
            sparse_wrong_span=elapsed(row["sparse"]) != row["sparse"]["reported_years"],
        )
    result = {"rows": rows, "summary": summary}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(rows)} native annual windows, each with two endpoint-preserving omissions",
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
