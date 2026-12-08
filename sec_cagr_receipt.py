"""Authorize fiscal-window CAGR with independent proofs of the two endpoints."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from itertools import product
from pathlib import Path

import sec_growth_certificate as cert
import sec_growth_invariance as native
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import days
from scope_range_receipts import ProofError, Scope, verify_packet

OUT = RESULTS / "sec_cagr_receipt.json"
SAMPLE = RESULTS / "sec_cagr_receipt_example.json"
CONTRACT = "net-income-cagr/elapsed-fiscal-years"
SCENARIOS = ("full", "sparse", "endpoints_only", "cropped")


def resolve(query):
    issuer = query["issuer"]
    start, end = query["start_year"], query["end_year"]
    if (
        issuer not in native.panel.FIRMS
        or type(start) is not int
        or type(end) is not int
        or end <= start
    ):
        raise ProofError("Invalid fiscal CAGR scope")
    known = native.years_for(issuer)
    if str(start) not in known or str(end) not in known:
        raise ProofError("The requested fiscal endpoints are absent")
    endpoints = [known[str(yr)] for yr in (start, end)]
    if any(row["filed"] > query["cutoff"] for row in endpoints):
        raise ProofError("An endpoint was not filed by the requested cutoff")
    if (
        not 345 * (end - start)
        <= days(endpoints[0]["end"], endpoints[1]["end"])
        <= 380 * (end - start)
    ):
        raise ProofError(
            "The actual filing dates do not support the requested fiscal window"
        )
    return endpoints


def collect(issuer, endpoint, cache, use_cache):
    ledger = cert.ledger(issuer, endpoint["accn"])
    header = ledger.header
    scope = Scope(issuer, endpoint["accn"], endpoint["end"], 345, 380)
    key = (
        header.issuer,
        header.accession,
        header.root,
        scope.end,
        scope.low,
        scope.high,
    )
    reused = use_cache and key in cache
    proof = cache[key] if reused else ledger.prove(scope)
    return proof, key, reused


def supported_rate(text, old, new, elapsed):
    """Check a one-decimal percentage by integer interval arithmetic."""
    if (
        not isinstance(text, str)
        or re.fullmatch(r"-?\d{1,7}\.\d%", text) is None
        or min(old, new, elapsed) <= 0
    ):
        return False
    tenths = int(Decimal(text[:-1]) * 10)
    lower = max(0, 2000 + 2 * tenths - 1)
    upper = 2000 + 2 * tenths + 1
    if upper <= 0:
        return False
    scaled = new * 2000**elapsed
    minimum = old * lower**elapsed
    maximum = old * upper**elapsed
    # At an exact rounding tie the even final digit is selected.
    return (
        minimum <= scaled <= maximum if tenths % 2 == 0 else minimum < scaled < maximum
    )


def verify(query, proofs, contract=CONTRACT, reported=None):
    if contract != CONTRACT or len(proofs) != 2:
        raise ProofError("The receipt does not satisfy the fiscal CAGR contract")
    issuer = query["issuer"]
    derived = []
    for actual, proof in zip(resolve(query), proofs, strict=True):
        ledger = cert.ledger(issuer, actual["accn"])
        scope = Scope(issuer, actual["accn"], actual["end"], 345, 380)
        facts = verify_packet(ledger.header, scope, proof)
        amounts = {f.amount for f in facts if f.tag == cert.TAG}
        if amounts != {actual["val"]} or actual["val"] <= 0:
            raise ProofError("An annual endpoint is ambiguous or does not support CAGR")
        derived.append(actual["val"])
    elapsed = query["end_year"] - query["start_year"]
    if reported is not None:
        if not supported_rate(reported, *derived, elapsed):
            raise ProofError("Reported CAGR is outside the verified rounding interval")
        return reported
    candidate = native.span_percent(*derived, elapsed)
    if supported_rate(candidate, *derived, elapsed):
        return candidate
    approximate = Decimal(candidate[:-1])
    for delta in (Decimal("-0.1"), Decimal("0.1")):
        adjacent = f"{approximate + delta:.1f}%"
        if supported_rate(adjacent, *derived, elapsed):
            return adjacent
    raise ProofError("No adjacent display rate fits the verified interval")


def available_in_delivery(response, query, expected):
    origins = [
        (item["accession"], item["end"], item["value"])
        for item in response["endpoints"]
    ]
    scopes = [(row["accn"], row["end"], row["val"]) for row in expected]
    required = [str(query["start_year"]), str(query["end_year"])]
    return [
        response["years"][0],
        response["years"][-1],
    ] == required and origins == scopes


def replay(rows, permit_backfill, use_cache):
    stats = Counter(
        queries=0,
        published=0,
        withheld=0,
        wrong=0,
        proof_reads=0,
        reused_proofs=0,
        corrected_numbers=0,
        recovered_missing=0,
        recovered_boundary=0,
    )
    cache = {}
    sample = None
    for row in rows:
        issuer = row["issuer"]
        start, end = map(int, (row["full"]["years"][0], row["full"]["years"][-1]))
        query = {
            "issuer": issuer,
            "start_year": start,
            "end_year": end,
            "cutoff": native.years_for(issuer)[str(end)]["filed"],
        }
        expected = resolve(query)
        oracle = native.correct_cagr(row["full"])
        for name in SCENARIOS:
            stats["queries"] += 1
            response = row[name]
            present = available_in_delivery(response, query, expected)
            if not present and not permit_backfill:
                stats["withheld"] += 1
                continue
            entries = [
                collect(issuer, endpoint, cache, use_cache) for endpoint in expected
            ]
            proofs = [proof for proof, _, _ in entries]
            value = verify(query, proofs)
            if value != oracle:
                raise ProofError(
                    "The derived receipt differs from the independent fiscal interval"
                )
            stats.update(
                published=1,
                proof_reads=sum(not reused for _, _, reused in entries),
                reused_proofs=sum(reused for _, _, reused in entries),
                corrected_numbers=present and response["cagr"] not in (None, value),
                recovered_missing=present and response["cagr"] is None,
                recovered_boundary=not present,
            )
            if use_cache:
                cache.update({key: proof for proof, key, _ in entries})
            if sample is None and present and response["cagr"] not in (None, value):
                sample = {
                    "query": query,
                    "contract": CONTRACT,
                    "proofs": proofs,
                    "cagr": value,
                }
    return stats, sample


def run():
    native.panel.verify_inputs()
    rows = json.loads(native.OUT.read_text())["rows"]
    result = {}
    sample = None
    for permit, cache in product((False, True), repeat=2):
        name = ("authorized_backfill" if permit else "only_delivered") + (
            "_cache" if cache else "_cold"
        )
        result[name], chosen = replay(rows, permit, cache)
        if sample is None:
            sample = chosen
    rejected = 0
    for row in rows:
        record = row["full"]
        valid = Decimal(native.correct_cagr(record)[:-1])
        shifted = f"{valid + Decimal('0.1'):.1f}%"
        amounts = [item["value"] for item in record["endpoints"]]
        rejected += not supported_rate(shifted, *amounts, native.elapsed(record))
    result["invariant_wrong_control"] = {
        "cases": len(rows),
        "constant_across_omissions": len(rows),
        "rejected_by_exact_certificate": rejected,
    }
    if sample is None:
        raise RuntimeError("Missing an endpoint-preserving failure to certify")
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    SAMPLE.write_text(json.dumps(sample, sort_keys=True, indent=2) + "\n")
    print(f"{len(result)} span proof and endpoint backfill policies", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        native.panel.verify_inputs()
        document = json.loads(args.verify.read_text())
        value = verify(
            document["query"],
            document["proofs"],
            document["contract"],
            document["cagr"],
        )
        if value != document["cagr"]:
            raise ProofError("Reported CAGR is not supported by the endpoint proofs")
        print(value)
    else:
        run()
