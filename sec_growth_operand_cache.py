"""Measure scoped receipt reuse and authorized recovery of missing comparators."""

import json
from collections import Counter
from itertools import product

import edgartools_release_panel as panel
import sec_growth_certificate as cert
import sec_growth_delivery as delivery
import sec_native_growth as annual
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, Scope

OUT = RESULTS / "sec_growth_operand_cache.json"


def scope_key(issuer, period):
    header = cert.ledger(issuer, period.accession).header
    return (header.issuer, header.accession, header.root, period.end)


def outcome_key(row):
    return row["issuer"], row["revision"], row["current"]["end"]


def replay(records, archive, allow_backfill, reuse_packets, reference):
    witnessed = {cert.annual_witness_key(row): row for row in archive}
    folds = {issuer: i % 3 for i, issuer in enumerate(sorted(panel.FIRMS))}
    cache = {}
    metrics = Counter(
        published=0,
        wrong=0,
        withheld=0,
        proof_reads=0,
        reused_packets=0,
        recovered_missing=0,
        newly_fetched_comparators=0,
    )
    methods = {name: i for i, name in enumerate(delivery.REVISIONS)}
    for row in sorted(
        records,
        key=lambda r: (
            methods[r["revision"]],
            r["cutoff"],
            r["issuer"],
            r["workload"] != "missing_middle",
        ),
    ):
        missing = row["workload"] == "missing_middle"
        if missing and not allow_backfill:
            metrics["withheld"] += 1
            continue
        query = {
            "issuer": row["issuer"],
            "revision": row["revision"],
            "cutoff": row["cutoff"],
            "fiscal_year": row["current"]["fiscal_year"],
            "quarter": row["current"]["quarter"],
        }
        issuer = query["issuer"]
        chosen = next(
            (
                w
                for w in archive
                if w["signed"] != w["absolute"]
                and w["issuer"] in folds
                and folds[w["issuer"]] != folds[issuer]
            ),
            None,
        )
        if chosen is None:
            metrics["withheld"] += 1
            continue
        formula = cert.certificate(chosen, row["revision"])
        periods = cert.expected_periods(query)
        proofs = []
        fetched = []
        for period in periods:
            key = scope_key(issuer, period)
            if reuse_packets and key in cache:
                packet = cache[key]
                metrics["reused_packets"] += 1
            else:
                packet = cert.ledger(issuer, period.accession).prove(
                    Scope(issuer, period.accession, period.end, 60, 120)
                )
                metrics["proof_reads"] += 1
                fetched.append(key)
            proofs.append(packet)
        value = cert.evaluate(query, formula, proofs, witnessed)
        if missing:
            # The provider omitted this operand; the independent filing registry
            # reveals the required Q2, whose contents remain proof-checked.
            metrics["recovered_missing"] += 1
            metrics["newly_fetched_comparators"] += (
                scope_key(issuer, periods[1]) in fetched
            )
        if value is None:
            metrics["withheld"] += 1
            continue
        if value != reference[outcome_key(row)]:
            raise ProofError(
                "A verified growth receipt disagrees with its held-out comparator"
            )
        metrics["published"] += 1
        if reuse_packets:
            cache.update(
                {
                    scope_key(issuer, period): packet
                    for period, packet in zip(periods, proofs, strict=True)
                }
            )
    return dict(metrics)


def run():
    panel.verify_inputs()
    rows = json.loads(delivery.OUT.read_text())["rows"]
    archive = json.loads(annual.OUT.read_text())["rows"]
    reference = {
        outcome_key(row): row["reference"]
        for row in rows
        if row["workload"] == "adjacent"
    }
    result = {}
    for allow, cache in product((False, True), repeat=2):
        method = ("backfill" if allow else "received_only") + (
            "_cache" if cache else "_cold"
        )
        result[method] = replay(rows, archive, allow, cache, reference)
    gaps = [row for row in rows if row["workload"] == "missing_middle"]
    result["gap_only_cache"] = replay(gaps, archive, True, True, reference)
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(result)} scope acquisition and cache policies", flush=True)
    return result


if __name__ == "__main__":
    run()
