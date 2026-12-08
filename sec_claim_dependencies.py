"""Authenticate the facts used by derived claims on two actual SEC filings."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

from build_data import DATA, RAW
from native_route_bench import OUT as RESULTS
from scope_range_receipts import CoverageCache, Fact, Ledger, ProofError, Scope

OUT = RESULTS / "sec_claim_dependencies.json"
RECEIPT = RESULTS / "sec_claim_receipt_example.json"
ANNUAL = (345, 380)
REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
CASH = "NetCashProvidedByUsedInOperatingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
OPERATING = "OperatingIncomeLoss"
NET = "NetIncomeLoss"
SGA = "SellingGeneralAndAdministrativeExpense"
TAX = "IncomeTaxExpenseBenefit"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
FAMILIES = {
    "cash": {"sales": REVENUE, "operating_cash": CASH, "capex": CAPEX},
    "profit": {"sales": REVENUE, "operating_profit": OPERATING, "net_income": NET},
    "tax": {"pretax_income": PRETAX, "taxes": TAX},
    "expense_comparison": {"current": SGA, "prior": SGA},
}
FORMULAS = {
    "cash": {
        "sales": "sales",
        "operating_cash": "operating_cash",
        "capex": "capex",
        "cash_margin": ["div", "operating_cash", "sales"],
        "capital_intensity": ["div", "capex", "sales"],
        "free_cash": ["sub", "operating_cash", "capex"],
        "free_cash_margin": ["div", ["sub", "operating_cash", "capex"], "sales"],
    },
    "profit": {
        "sales": "sales",
        "operating_profit": "operating_profit",
        "net_income": "net_income",
        "operating_margin": ["div", "operating_profit", "sales"],
        "net_margin": ["div", "net_income", "sales"],
    },
    "tax": {
        "pretax": "pretax_income",
        "taxes": "taxes",
        "effective_rate": ["div", "taxes", "pretax_income"],
        "earnings_after_tax": ["sub", "pretax_income", "taxes"],
    },
    "expense_comparison": {
        "current": "current",
        "previous": "prior",
        "expense_growth": ["div", ["sub", "current", "prior"], "prior"],
        "expense_difference": ["sub", "current", "prior"],
    },
}


def days(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def ratio(numerator, denominator):
    return Fraction(numerator, denominator)


def reference(name, values):
    """Independent grading arithmetic for the named finance tasks."""
    if name in values:
        return Fraction(values[name])
    if name == "pretax":
        return Fraction(values["pretax_income"])
    if name == "previous":
        return Fraction(values["prior"])
    if name == "cash_margin":
        return ratio(values["operating_cash"], values["sales"])
    if name == "capital_intensity":
        return ratio(values["capex"], values["sales"])
    if name == "free_cash":
        return Fraction(values["operating_cash"] - values["capex"])
    if name == "free_cash_margin":
        return ratio(values["operating_cash"] - values["capex"], values["sales"])
    if name == "operating_margin":
        return ratio(values["operating_profit"], values["sales"])
    if name == "net_margin":
        return ratio(values["net_income"], values["sales"])
    if name == "effective_rate":
        return ratio(values["taxes"], values["pretax_income"])
    if name == "earnings_after_tax":
        return Fraction(values["pretax_income"] - values["taxes"])
    if name == "expense_growth":
        return ratio(values["current"], values["prior"]) - 1
    if name == "expense_difference":
        return Fraction(values["current"] - values["prior"])
    raise ValueError("Unknown reference calculation")


def leaves(expression, allowed, depth=0):
    if isinstance(expression, str) and expression in allowed:
        return {expression}
    if (
        depth >= 4
        or not isinstance(expression, list)
        or len(expression) != 3
        or expression[0] not in ("sub", "div")
    ):
        raise ProofError("Invalid expression or undeclared operand")
    return leaves(expression[1], allowed, depth + 1) | leaves(
        expression[2], allowed, depth + 1
    )


def compute(expression, values):
    if isinstance(expression, str):
        return Fraction(values[expression])
    op, left, right = expression
    a, b = (compute(node, values) for node in (left, right))
    return a - b if op == "sub" else a / b


def rational(value):
    return [value.numerator, value.denominator]


@dataclass(frozen=True, order=True)
class Cell:
    tag: str
    start: str
    end: str

    def document(self):
        return [self.tag, self.start, self.end]

    def scope(self, issuer, accession):
        duration = days(self.start, self.end)
        return Scope(issuer, accession, self.end, duration, duration)


@dataclass(frozen=True)
class Replay:
    issuer: str
    family: str
    before: str
    after: str
    cells: dict
    past: dict
    present: dict

    @property
    def pattern(self):
        return tuple(key for key in self.cells if self.past[key] != self.present[key])

    @property
    def period(self):
        return next(iter(self.cells.values())).end

    @property
    def start(self):
        return next(iter(self.cells.values())).start


class Archive:
    """Hash-pin the source and keep exact start/end, tag, USD and filing vintage."""

    def __init__(self):
        self.issuers = {}
        self.filed = {}
        self.values = {}
        tags = {tag for roles in FAMILIES.values() for tag in roles.values()}
        for info in json.loads((DATA / "sources.json").read_text()):
            name = info["file"]
            if not name.endswith(".json.gz"):
                continue
            issuer = name.removesuffix(".json.gz")
            data = (RAW / name).read_bytes()
            if sha256(data).hexdigest() != info["file_sha256"]:
                raise ValueError(f"Frozen source changed for {issuer}")
            raw = json.loads(gzip.decompress(data))
            self.issuers[issuer] = raw["cik"]
            facts = raw["facts"]["us-gaap"]
            for tag in sorted(tags):
                for row in facts.get(tag, {}).get("units", {}).get("USD", ()):
                    start = row.get("start")
                    if (
                        not start
                        or row["form"] not in ("10-K", "10-K/A")
                        or row["filed"] < "2016-01-01"
                        or type(row["val"]) is not int
                        or not ANNUAL[0] <= days(start, row["end"]) <= ANNUAL[1]
                    ):
                        continue
                    key = issuer, row["accn"]
                    self.filed[key] = row["filed"]
                    self.values.setdefault(key, defaultdict(set))[
                        Cell(tag, start, row["end"])
                    ].add(row["val"])

    @cache
    def ledger(self, issuer, accession):
        rows = self.values[issuer, accession]
        return Ledger(
            issuer,
            accession,
            [
                Fact(c.end, days(c.start, c.end), c.tag, val)
                for c, values in rows.items()
                for val in values
            ],
        )

    def exact(self, issuer, accession, cells):
        rows = self.values[issuer, accession]
        result = {}
        for role, cell in cells.items():
            values = rows.get(cell, ())
            if len(values) != 1:
                return None
            result[role] = next(iter(values))
        return result

    def replay_rows(self):
        """Use consecutive observed filing vintages with a common exact fiscal interval."""
        by_period = defaultdict(set)
        for (issuer, accession), cells in self.values.items():
            for cell in cells:
                by_period[issuer, cell.start, cell.end].add(accession)
        for (issuer, start, end), accessions in sorted(by_period.items()):
            for family, tags in FAMILIES.items():
                eligible = []
                ordered = sorted(accessions, key=lambda a: (self.filed[issuer, a], a))
                for accession in ordered:
                    cells = {role: Cell(tag, start, end) for role, tag in tags.items()}
                    if family == "expense_comparison":
                        priors = [
                            cell
                            for cell in self.values[issuer, accession]
                            if cell.tag == SGA
                            and ANNUAL[0] <= days(cell.end, end) <= ANNUAL[1]
                        ]
                        if len(priors) != 1:
                            continue
                        cells["prior"] = priors[0]
                    values = self.exact(issuer, accession, cells)
                    if values is None or any(value <= 0 for value in values.values()):
                        continue
                    eligible.append((accession, cells, values))
                for (a, cells, past), (b, new_cells, present) in pairwise(eligible):
                    if cells != new_cells:
                        continue
                    if 0 < days(self.filed[issuer, a], self.filed[issuer, b]) <= 560:
                        yield Replay(issuer, family, a, b, cells, past, present)


def acquire(archive, issuer, accession, cells):
    ledger = archive.ledger(issuer, accession)
    scopes = tuple(
        sorted(
            {cell.scope(issuer, accession) for cell in cells.values()},
            key=lambda s: (s.end, s.low),
        )
    )
    cache = CoverageCache()
    if len(scopes) > 1:
        cache.add_many(ledger.header, scopes, ledger.prove_many(scopes))
    else:
        cache.add(ledger.header, scopes[0], ledger.prove(scopes[0]))
    return cache


def authenticate(archive, cache, issuer, accession, cells):
    header = archive.ledger(issuer, accession).header
    output = {}
    for role, cell in cells.items():
        facts = cache.read(header, cell.scope(issuer, accession))
        values = {fact.amount for fact in facts or () if fact.tag == cell.tag}
        if len(values) != 1:
            raise ProofError("Missing or nonunique authenticated operand")
        output[role] = next(iter(values))
    return output


def make_receipt(archive, replay, name, accession):
    expression = FORMULAS[replay.family][name]
    required = sorted(leaves(expression, replay.cells))
    inputs = {role: replay.cells[role] for role in required}
    proof = acquire(archive, replay.issuer, accession, inputs)
    values = authenticate(archive, proof, replay.issuer, accession, inputs)
    return {
        "issuer": replay.issuer,
        "accession": accession,
        "family": replay.family,
        "request": name,
        "expression": expression,
        "cells": {role: cell.document() for role, cell in inputs.items()},
        "value": rational(compute(expression, values)),
        "proof": proof.document(),
    }


def replay_index(archive):
    index = {}
    for row in archive.replay_rows():
        for accession in (row.before, row.after):
            index[row.issuer, row.family, accession, row.start, row.period] = row.cells
    return index


def verify_receipt(archive, receipt, query, index):
    issuer, family, accession, start, period, claim = query
    if (
        receipt["issuer"],
        receipt["family"],
        receipt["accession"],
        receipt["request"],
    ) != (
        issuer,
        family,
        accession,
        claim,
    ):
        raise ProofError("Derived claim does not bind to the requested filing and task")
    canonical = FORMULAS[family][claim]
    if receipt["expression"] != canonical:
        raise ProofError("Different calculation for the requested task")
    available = index[issuer, family, accession, start, period]
    needed = leaves(canonical, available)
    expected = {role: available[role] for role in needed}
    if receipt["cells"] != {role: cell.document() for role, cell in expected.items()}:
        raise ProofError("Different operand scopes for the requested task")
    header = archive.ledger(issuer, accession).header
    proof = CoverageCache.restore(receipt["proof"], {(issuer, accession): header})
    values = authenticate(archive, proof, issuer, accession, expected)
    result = rational(compute(canonical, values))
    if result != receipt["value"]:
        raise ProofError("Mismatched derived value")
    return result


def run():
    archive = Archive()
    totals = Counter()
    result_rows = []
    example = None
    for row in archive.replay_rows():
        checked = []
        for side, expected in ((row.before, row.past), (row.after, row.present)):
            proof = acquire(archive, row.issuer, side, row.cells)
            attested = authenticate(archive, proof, row.issuer, side, row.cells)
            if attested != expected:
                raise ProofError("Proof differs from the independent XBRL input scan")
            checked.append(attested)
        refs = {}
        for name, expression in FORMULAS[row.family].items():
            values = [reference(name, side) for side in (row.past, row.present)]
            if values != [compute(expression, side) for side in checked]:
                raise ProofError(
                    "Receipt calculation differs from the independent grader"
                )
            support = leaves(expression, row.cells)
            changed = values[0] != values[1]
            # All required authenticated operands match, while an unrelated input changed.
            stable_support = not support.intersection(row.pattern)
            if stable_support and changed:
                raise ProofError("Incomplete expression support")
            totals.update(
                claims=1,
                changed=changed,
                retained_with_unrelated_changes=stable_support and bool(row.pattern),
                cancellations=not changed and not stable_support,
            )
            refs[name] = {
                "dependencies": sorted(support),
                "before": rational(values[0]),
                "after": rational(values[1]),
            }
            if (
                row.issuer == "PEP"
                and row.family == "expense_comparison"
                and name == "expense_growth"
                and row.before == "0000077476-22-000010"
                and row.after == "0000077476-23-000007"
                and row.period == "2021-12-25"
            ):
                example = {
                    "query": [
                        row.issuer,
                        row.family,
                        row.after,
                        row.start,
                        row.period,
                        name,
                    ],
                    "receipt": make_receipt(archive, row, name, row.after),
                }
        totals.update(revisions=1, changed_inputs=bool(row.pattern))
        result_rows.append(
            {
                "issuer": row.issuer,
                "family": row.family,
                "period": row.period,
                "period_start": row.start,
                "before_accession": row.before,
                "after_accession": row.after,
                "changed_roles": list(row.pattern),
                "before_inputs": row.past,
                "after_inputs": row.present,
                "claims": refs,
            }
        )
    if example is None:
        raise RuntimeError("The independently checked comparative revision is missing")
    OUT.write_text(
        json.dumps(
            {"issuers": archive.issuers, "summary": dict(totals), "rows": result_rows},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    RECEIPT.write_text(json.dumps(example, sort_keys=True, indent=2) + "\n")
    print(dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-receipt", type=Path)
    options = parser.parse_args()
    if options.verify_receipt:
        archive = Archive()
        bundle = json.loads(options.verify_receipt.read_text())
        print(
            verify_receipt(
                archive, bundle["receipt"], bundle["query"], replay_index(archive)
            )
        )
    else:
        run()
