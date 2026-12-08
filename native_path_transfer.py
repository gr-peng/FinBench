"""Transport verified scoped facts across real connector and filing changes."""

import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import product

import filing_basis_tape as basis
import native_breadcrumbs as traces
from native_receipt_paths import filing_details
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "native_path_transfer.json"
FIRST, BROKEN, REGRESSED, FIXED = basis.CODES
SEQUENCE = (
    ("before", FIRST),
    ("before", BROKEN),
    ("after", BROKEN),
    ("after", FIXED),
    ("before", FIXED),
    ("after", REGRESSED),
)


@dataclass(frozen=True)
class FactReceipt:
    accession: str
    value: int
    carrier: str


def snapshot_key(raw_facts):
    entries = sorted(
        json.dumps(r, sort_keys=True, separators=(",", ":")) for r in raw_facts
    )
    return sha256("\n".join(entries).encode()).hexdigest()


def bind_snapshot(row):
    """Attach the source snapshot identity while its raw facts are available."""
    return {
        **row,
        "snapshot_sha256": snapshot_key(row["raw_facts"]),
        "scope_end": max(fact["period_end"] for fact in row["raw_facts"]),
    }


def read_scoped(row):
    if snapshot_key(row["raw_facts"]) != row["snapshot_sha256"]:
        raise ValueError("The raw filing input does not match its snapshot identity")
    end, _, _, filtered, complete = filing_details(row)
    if end != row["scope_end"]:
        raise ValueError("The raw filing input does not match its declared period")
    if len(filtered) == 1 and filtered == complete:
        return FactReceipt(
            row["accession"], next(iter(filtered)), "scoped_native_input"
        )
    return None


@cache
def panel():
    prior = json.loads(basis.OUT.read_text())["rows"]
    previous = {
        (r[side]["accession"], r["period"], r["frequency"], side): r[side]["outputs"]
        for r in prior
        for side in ("before", "after")
    }

    async def gather():
        episodes = []
        for pair in basis.select():
            records = {}
            for side, release in SEQUENCE:
                case = getattr(pair, side)
                row = await traces.capture_filing(case, release, pair.frequency)
                observed = row["response"][0]["value"] if row["response"] else None
                key = case.accession, pair.period, pair.frequency, side
                if previous[key][release]["value"] != observed:
                    raise ValueError("The traced filing changed its native counterpart")
                records[side, release] = bind_snapshot(row)
            episodes.append(records)
        return episodes

    return asyncio.run(gather())


def compare(records, policy):
    responses = {}
    events = []
    overall = Counter(
        correct=0,
        wrong_amount=0,
        wrong_accession=0,
        withheld=0,
        cached=0,
        trace_reads=0,
        reference_reads=0,
        native_wrong=0,
    )
    for side, build in SEQUENCE:
        row = records[side, build]
        requested = row["request"]["period"]
        report = row["accession"]
        end = row["scope_end"]
        native = row["response"][0]["value"] if row["response"] else None
        key = (row["ticker"], requested, end)
        if policy in ("by_build", "by_source", "by_source_no_fallback"):
            key += (report, row["snapshot_sha256"])
        if policy == "by_build":
            key += (build,)
        receipt = responses.get(key) if policy != "read_reference" else None
        before = overall.copy()
        if receipt is not None:
            overall["cached"] += 1
        elif policy != "read_reference":
            overall["trace_reads"] += 1
            receipt = read_scoped(row)
        if receipt is None and policy != "by_source_no_fallback":
            receipt = FactReceipt(report, row["reference"]["amount"], "report")
            overall["reference_reads"] += 1
        if receipt is None:
            overall["withheld"] += 1
        else:
            responses[key] = receipt
            same_amount = receipt.value == row["reference"]["amount"]
            same_source = receipt.accession == report
            overall["wrong_amount"] += int(not same_amount)
            overall["wrong_accession"] += int(not same_source)
            overall["correct"] += int(same_amount and same_source)
        overall["native_wrong"] += int(native != row["reference"]["amount"])
        events.append(
            {
                "view": side,
                "build": build,
                "accession": report,
                "value": receipt.value if receipt else None,
                "carrier": receipt.carrier if receipt else None,
                "native_value": native,
                "expected": row["reference"]["amount"],
                "increment": {
                    name: count - before[name] for name, count in overall.items()
                },
            }
        )
    return dict(overall), events


def run():
    data = panel()
    methods = (
        "read_reference",
        "by_build",
        "by_source",
        "by_source_no_fallback",
        "by_period",
    )
    rows = []
    for policy, records in product(methods, data):
        summary, events = compare(records, policy)
        rows.append(
            {
                "policy": policy,
                "ticker": records[SEQUENCE[0]]["ticker"],
                "summary": summary,
                "events": events,
            }
        )
    total = {
        policy: {
            name: sum(r["summary"][name] for r in rows if r["policy"] == policy)
            for name in rows[0]["summary"]
        }
        for policy in methods
    }
    OUT.write_text(
        json.dumps({"summary": total, "rows": rows}, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"{len(data)} true filing pairs transported through {len(SEQUENCE)} deployments",
        flush=True,
    )
    return total


if __name__ == "__main__":
    run()
