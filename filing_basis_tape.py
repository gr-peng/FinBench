"""Cross genuine report vintages with pinned EdgarTools code revisions."""

import asyncio
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import edgartools_release_panel as release
import edgartools_replay as native
from tradingagents_filing_revisions import ROWS as ARRIVALS

OUT = native.OUT.with_name("filing_basis_tape.json")
CODES = release.REVISIONS
PFE_2023 = {
    "issuer": "PFE",
    "frequency": "annual",
    "period": "2023-12-31",
    "prior_support": {"accession": "0000078003-24-000039", "filed": "2024-02-22"},
    "fresh_support": {"accession": "0000078003-25-000054", "filed": "2025-02-27"},
    "prior": 58_496_000_000,
    "fresh": 59_553_000_000,
}
PFE_CITATIONS = (
    "https://www.sec.gov/Archives/edgar/data/78003/000007800324000039/pfe-20231231.htm",
    "https://www.sec.gov/Archives/edgar/data/78003/000007800325000054/pfe-20241231.htm",
)


@dataclass(frozen=True)
class BasisInput:
    issuer: str
    period: str
    frequency: str
    before: release.Filing
    after: release.Filing
    old_filed: str
    new_filed: str
    independently_read: bool


def project(row, independent=False):
    issuer = row["issuer"]
    assets = []
    for index, (side, value_key) in enumerate(
        (("prior_support", "prior"), ("fresh_support", "fresh"))
    ):
        source = row[side]
        frames = native.from_filings(issuer, source["accession"], row["period"])
        expected = row[value_key]
        amounts = {
            int(v.numeric_value)
            for frame in frames.values()
            for v in frame.itertuples()
            if release.period_match(v.duration_days, row["frequency"])
        }
        if expected not in amounts or (not independent and amounts != {expected}):
            return None
        assets.append(
            release.Filing(
                issuer,
                source["accession"],
                row["frequency"],
                frames,
                expected,
                PFE_CITATIONS[index] if independent else "unambiguous SEC Companyfacts",
                "Total revenues" if independent else "reported revenue",
            )
        )
    return BasisInput(
        issuer,
        row["period"],
        row["frequency"],
        *assets,
        row["prior_support"]["filed"],
        row["fresh_support"]["filed"],
        independent,
    )


def population():
    candidates = {}
    with gzip.open(ARRIVALS, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if (
                row.get("metric") != "Revenue"
                or row["delay_days"] != 0
                or row["cutoff"] != row["filed"]
            ):
                continue
            older = row["prior_support"]
            newer = row["fresh_support"]
            if (
                not older
                or not newer
                or older["filed"] >= newer["filed"]
                or newer["accession"] != row["accession"]
            ):
                continue
            candidates[
                row["issuer"],
                row["period"],
                row["frequency"],
                older["accession"],
                newer["accession"],
            ] = row
    return tuple(candidates[key] for key in sorted(candidates))


def select():
    controls = defaultdict(list)
    changes = []
    for row in population():
        pair = project(row)
        if pair is None:
            continue
        if pair.before.expected != pair.after.expected:
            changes.append(pair)
        else:
            controls[pair.issuer, pair.frequency].append(pair)
    example = project(PFE_2023, independent=True)
    if example is None:
        raise ValueError("Verified Pfizer revenue line missing from frozen statements")
    pairs = (
        example,
        *changes,
        *(p for cohort in controls.values() for p in cohort[-1:]),
    )
    return pairs


async def capture(case):
    before, after = await release.capture(case.before), await release.capture(
        case.after
    )
    before["filed"], after["filed"] = case.old_filed, case.new_filed
    return {
        "issuer": case.issuer,
        "period": case.period,
        "frequency": case.frequency,
        "anchor": case.independently_read,
        "before": before,
        "after": after,
    }


def run():
    release.verify_inputs()

    async def capture_all():
        return [await capture(pair) for pair in select()]

    rows = asyncio.run(capture_all())
    table = Counter(
        (r["frequency"], r["before"]["expected"] != r["after"]["expected"])
        for r in rows
    )
    outcome = {"revisions": CODES, "population": len(population()), "rows": rows}
    OUT.write_text(json.dumps(outcome, sort_keys=True, indent=2) + "\n")
    print(len(rows), "basis transitions", dict(table), flush=True)
    return outcome


if __name__ == "__main__":
    run()
