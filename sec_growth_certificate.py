"""Validate an archived kernel observation and two filed operands before QoQ issuance."""

import argparse
import gzip
import json
from collections import Counter
from functools import cache
from pathlib import Path

import edgartools_release_panel as panel
import edgartools_replay as native
import sec_growth_delivery as delivery
import sec_native_growth as annual
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import days
from scope_range_receipts import Fact, Ledger, ProofError, Scope, verify_packet

OUT = RESULTS / "sec_growth_certificate.json"
SAMPLE = RESULTS / "sec_growth_qoq_example.json"
TAG = "NetIncomeLoss"


@cache
def accession_ledgers(issuer):
    # Index the full duration-fact projection for the same metric per accession.
    # The source entry point also verifies its pinned SEC Companyfacts manifest.
    with gzip.open(native.RAW / f"{issuer}.json.gz", "rt") as file:
        company = json.load(file)
    grouped = {}
    for row in company["facts"]["us-gaap"].get(TAG, {}).get("units", {}).get("USD", []):
        if row.get("start") and type(row["val"]) is int:
            grouped.setdefault(row["accn"], []).append(
                Fact(row["end"], days(row["start"], row["end"]), TAG, row["val"])
            )
    return grouped


@cache
def ledger(issuer, accession):
    return Ledger(issuer, accession, accession_ledgers(issuer)[accession])


def annual_witness_key(row):
    return (row["issuer"], row["revision"], row["current_period"], row["prior_period"])


def certificate(witness, revision):
    sign = [
        label
        for label in delivery.SIGN_METHODS
        if witness[label] == witness["tool_growth"]
    ]
    fingerprint = delivery.formula_scope(revision)
    if len(sign) != 1 or delivery.formula_scope(witness["revision"]) != fingerprint:
        raise ProofError(
            "The archived observation cannot identify the requested kernel"
        )
    return {
        "kernel": fingerprint,
        "sign": sign[0],
        "witness": list(annual_witness_key(witness)),
    }


def expected_periods(query):
    issuer = query["issuer"]
    if issuer not in panel.FIRMS or query["quarter"] not in ("Q2", "Q3"):
        raise ProofError(
            "The requested issuer or quarter is outside the pinned archive"
        )
    required = (query["fiscal_year"], query["quarter"])
    previous = (required[0], "Q" + str(int(required[1][1]) - 1))
    registered = delivery.filing_series(issuer)
    if required not in registered or previous not in registered:
        raise ProofError("The requested quarter or its comparator lacks a filed scope")
    periods = [registered[key] for key in (required, previous)]
    if not delivery.valid_previous(*(p.document() for p in periods)):
        raise ProofError("The requested periods are not adjacent")
    if any(period.filed > query["cutoff"] for period in periods):
        raise ProofError("The receipt uses a filing not yet available at the cutoff")
    return periods


def collect(query):
    return [
        ledger(query["issuer"], period.accession).prove(
            Scope(query["issuer"], period.accession, period.end, 60, 120)
        )
        for period in expected_periods(query)
    ]


def evaluate(query, witnessed_formula, proofs, witnessed):
    identity = tuple(witnessed_formula["witness"])
    if identity not in witnessed:
        raise ProofError("Unknown archived kernel observation")
    trusted_formula = certificate(witnessed[identity], query["revision"])
    if trusted_formula != witnessed_formula:
        raise ProofError("The calculation certificate disagrees with its evidence")
    issuer = query["issuer"]
    values = []
    if len(proofs) != 2:
        raise ProofError("A QoQ release requires exactly two filed operands")
    for period, proof in zip(expected_periods(query), proofs, strict=True):
        scope = Scope(issuer, period.accession, period.end, 60, 120)
        rows = verify_packet(ledger(issuer, period.accession).header, scope, proof)
        eligible = {(row.days, row.amount) for row in rows if row.tag == TAG}
        if eligible != {period.discrete}:
            raise ProofError("The filed quarter is absent or lacks a unique value")
        values.append(period.discrete[1])
    return delivery.growth(*values, sign=trusted_formula["sign"])


def run():
    panel.verify_inputs()
    data = json.loads(delivery.OUT.read_text())["rows"]
    archived = json.loads(annual.OUT.read_text())["rows"]
    witnessed = {annual_witness_key(row): row for row in archived}
    folds = {
        issuer: i % 3
        for i, issuer in enumerate(sorted({row["issuer"] for row in data}))
    }
    summary = {}
    sample = None
    for row in data:
        metrics = summary.setdefault(
            row["revision"],
            Counter(
                protected=0,
                wrong=0,
                withheld=0,
                witness_reads=0,
                restored_after_native_failure=0,
            ),
        )
        if row["workload"] == "missing_middle":
            # Deliberately restrict this incident's facts to the supplied
            # delivery. Reading the missing comparator is a separate action.
            metrics["withheld"] += 1
            continue
        split = folds[row["issuer"]]
        source = next(
            w
            for w in archived
            if folds.get(w["issuer"]) != split
            and w["signed"] != w["absolute"]
            and delivery.formula_scope(w["revision"])
            == delivery.formula_scope(row["revision"])
        )
        claimed = certificate(source, row["revision"])
        query = {
            "issuer": row["issuer"],
            "revision": row["revision"],
            "cutoff": row["cutoff"],
            "fiscal_year": row["current"]["fiscal_year"],
            "quarter": row["current"]["quarter"],
        }
        proofs = collect(query)
        value = evaluate(query, claimed, proofs, witnessed)
        metrics.update(
            protected=1,
            wrong=value != row["reference"],
            witness_reads=len(proofs),
            restored_after_native_failure=value != row["reported"],
        )
        if sample is None and row["reported"] != value:
            sample = {
                "query": query,
                "formula": claimed,
                "proofs": proofs,
                "growth": value,
            }
    if sample is None:
        raise RuntimeError("Missing original source-scope failure")
    SAMPLE.write_text(json.dumps(sample, sort_keys=True, indent=2) + "\n")
    OUT.write_text(json.dumps({"summary": summary}, sort_keys=True, indent=2) + "\n")
    print(
        f"{sum(row['protected'] for row in summary.values())} QoQ releases with separately bound operands",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    options = parser.parse_args()
    if options.verify:
        panel.verify_inputs()
        saved = json.loads(options.verify.read_text())
        witnesses = {
            annual_witness_key(row): row
            for row in json.loads(annual.OUT.read_text())["rows"]
        }
        answer = evaluate(saved["query"], saved["formula"], saved["proofs"], witnesses)
        if answer != saved["growth"]:
            raise ProofError("The submitted rate differs from the derived receipt")
        print(answer)
    else:
        run()
