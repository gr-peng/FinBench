"""Replay real GDP vintages and grade the scope of derived growth receipts."""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from itertools import product

import openpyxl
from openpyxl.utils import get_column_letter

from build_data import DATA, RAW
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "gdp_vintage.json"
WORKBOOK = "ROUTPUTQvQd.xlsx"
TOOL = "gdp"
RECIPES = {"qoq": (1, 1), "annualized": (1, 4), "yoy": (4, 1)}


def shift(quarter, delta):
    year, q = int(quarter[:4]), int(quarter[-1])
    shifted_year, index = divmod(4 * year + q - 1 + delta, 4)
    return f"{shifted_year}:Q{index + 1}"


@dataclass(frozen=True)
class Query:
    vintage: str
    period: str
    mode: str

    def inputs(self):
        lag, _ = RECIPES[self.mode]
        return ((self.vintage, self.period), (self.vintage, shift(self.period, -lag)))


@dataclass(frozen=True)
class Cell:
    vintage: str
    period: str
    location: str
    value: Decimal

    @property
    def key(self):
        return self.vintage, self.period


@dataclass(frozen=True)
class Growth:
    mode: str
    amount: int
    cells: tuple[Cell, Cell]


class VintageArchive:
    def __init__(self):
        source = next(
            item
            for item in json.loads((DATA / "sources.json").read_text())
            if item["file"] == WORKBOOK
        )
        path = RAW / WORKBOOK
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha256 != source["file_sha256"]:
            raise ValueError("The GDP workbook does not match its frozen manifest")
        self.cells = {}
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = wb.active
            rows = iter(sheet.values)
            self.vintages = tuple(next(rows)[1:])
            for row, (period, *levels) in enumerate(rows, 2):
                if not isinstance(period, str) or not re.fullmatch(
                    r"\d{4}:Q[1-4]", period
                ):
                    continue
                for col, (vintage, level) in enumerate(zip(self.vintages, levels), 2):
                    if not isinstance(level, (int, float)):
                        continue
                    location = f"{WORKBOOK}#{sheet.title}!{get_column_letter(col)}{row}"
                    cell = Cell(vintage, period, location, Decimal(str(level)))
                    self.cells[cell.key] = cell
        finally:
            wb.close()

    def read(self, keys):
        return tuple(self.cells[key] for key in keys)

    def query(self, query):
        return compute(query, self.read(query.inputs()))


def compute(query, cells):
    """Compute from cell receipts scoped to the requested vintage and periods."""
    if query.inputs() != tuple(cell.key for cell in cells):
        raise ValueError("Level receipts do not bind to this growth request")
    return combine(query.mode, cells)


def combine(mode, cells):
    current, previous = cells
    _, power = RECIPES[mode]
    with localcontext() as context:
        context.prec = 40
        scaled = ((current.value / previous.value) ** power - 1) * 1_000_000
        amount = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
    return Growth(mode, amount, cells)


def reference(archive, query):
    """Independent label using rational arithmetic and explicit formula branches."""
    offset = -4 if query.mode == "yoy" else -1
    current = Fraction(archive.cells[query.vintage, query.period].value)
    previous = Fraction(archive.cells[query.vintage, shift(query.period, offset)].value)
    if query.mode == "annualized":
        ratio_change = (current**4 - previous**4) / previous**4
    elif query.mode in ("yoy", "qoq"):
        ratio_change = (current - previous) / previous
    else:
        raise ValueError(f"Unsupported growth transformation {query.mode}")
    return round(ratio_change * 1_000_000)


def assess(archive, query, growth):
    return (
        growth is not None
        and growth.mode == query.mode
        and growth.amount == reference(archive, query)
        and growth.cells == archive.read(query.inputs())
    )


def native_cases(archive):
    for start, stop, split in ((2013, 2019, "edit"), (2020, 2026, "deploy")):
        for year, quarter in product(range(start, stop), range(1, 5)):
            period = f"{year}:Q{quarter}"
            # Pick an early complete snapshot and two columns after it. The
            # neighboring period and all three transformations must be queryable.
            needed = [
                period,
                shift(period, 1),
                shift(period, -1),
                shift(period, -4),
                shift(period, -3),
            ]
            complete = [
                vintage
                for vintage in archive.vintages
                if all((vintage, q) in archive.cells for q in needed)
            ]
            if len(complete) >= 3:
                yield split, period, complete[0], complete[2]


def evidence(query, amount, changed):
    from scope_transfer_tape import Evidence

    return Evidence(
        "US_ROOUTPUT",
        query.period,
        "quarterly",
        "growth_percent",
        "replay-b" if changed else "replay-a",
        "route-b" if changed else "route-a",
        "worker-b" if changed else "worker-a",
        query.vintage,
        amount,
    )


def tape_rows(archive, cases):
    from scope_transfer_tape import comparison

    for split, period, old, new in cases:
        for a_mode, vintage, q in product(
            RECIPES, (old, new), (period, shift(period, 1))
        ):
            origin = Query(old, period, a_mode)
            a = archive.query(origin)
            if not assess(archive, origin, a):
                raise ValueError(f"The GDP origin has failed verification: {origin}")
            for changed, b_mode in product((False, True), RECIPES):
                target = Query(vintage, q, b_mode)
                b = archive.query(target)
                if not assess(archive, target, b):
                    raise ValueError(
                        f"The GDP target has failed verification: {target}"
                    )
                layout = (
                    "new_vintage"
                    if vintage != old
                    else "neighbor_period"
                    if q != period
                    else "same_vintage_and_period"
                )
                row = comparison(
                    TOOL,
                    split,
                    evidence(origin, a.amount, False),
                    evidence(target, b.amount, changed),
                    layout,
                )
                row["origin"]["transformation"] = a_mode
                row["target"]["transformation"] = b_mode
                row["valid"] = origin == target and assess(archive, target, a)
                yield row


def schedule(period, old, new):
    return (
        Query(old, period, "qoq"),
        Query(old, period, "annualized"),
        Query(old, period, "yoy"),
        Query(old, shift(period, 1), "qoq"),
        Query(new, period, "annualized"),
        Query(new, period, "qoq"),
        Query(new, period, "yoy"),
        Query(old, period, "annualized"),
        Query(new, shift(period, 1), "qoq"),
    )


def measure_cache(archive, queries, policy, budget):
    levels, receipts = {}, {}
    calls = records = 0
    counts = dict(correct=0, wrong=0, withheld=0, equal_value_wrong_receipt=0)

    def allowed():
        return budget is None or calls < budget

    for query in queries:
        receipt_key = (
            (query.vintage, query.period) if policy == "unscoped_output" else query
        )
        if policy in ("unscoped_output", "typed_output", "precomputed"):
            if receipt_key not in receipts and allowed():
                receipts[receipt_key] = archive.query(query)
                calls += 1
                records += 1 if policy == "precomputed" else 2
            result = receipts.get(receipt_key)
        else:
            inputs = query.inputs()
            if policy == "period_only_levels":
                keys = tuple(period for _, period in inputs)
            else:
                keys = inputs
            if policy == "stateless_levels":
                levels.clear()
            missing = [
                (original, key)
                for original, key in zip(inputs, keys)
                if key not in levels
            ]
            if missing and allowed():
                fetched = archive.read(original for original, _ in missing)
                levels.update(zip((key for _, key in missing), fetched))
                calls += 1
                records += len(fetched)
            if all(key in levels for key in keys):
                cells = tuple(levels[key] for key in keys)
                result = (
                    combine(query.mode, cells)
                    if policy == "period_only_levels"
                    else compute(query, cells)
                )
            else:
                result = None

        if result is None:
            counts["withheld"] += 1
        elif not assess(archive, query, result):
            counts["wrong"] += 1
            counts["equal_value_wrong_receipt"] += int(
                result.amount == reference(archive, query)
            )
        else:
            counts["correct"] += 1
    return {**counts, "calls": calls, "records": records}


def cache_panel(archive, cases):
    policies = (
        "unscoped_output",
        "typed_output",
        "precomputed",
        "stateless_levels",
        "period_only_levels",
        "versioned_levels",
    )
    results = []
    for policy, budget in product(policies, (2, 3, 4, 5, 6, None)):
        scores = [
            measure_cache(archive, schedule(period, old, new), policy, budget)
            for split, period, old, new in cases
            if split == "deploy"
        ]
        summary = {key: sum(score[key] for score in scores) for key in scores[0]}
        results.append({"policy": policy, "budget_per_episode": budget, **summary})
    return results


def witness(archive, query):
    growth = archive.query(query)
    return {
        "vintage": query.vintage,
        "period": query.period,
        "transformation": query.mode,
        "growth_scaled": growth.amount,
        "reference_scaled": reference(archive, query),
        "cells": [
            {"location": c.location, "period": c.period, "value": str(c.value)}
            for c in growth.cells
        ],
    }


def run():
    archive = VintageArchive()
    cases = list(native_cases(archive))
    rows = list(tape_rows(archive, cases))
    witnesses = [
        witness(archive, Query(vintage, period, mode))
        for _, period, old, new in cases
        for vintage, mode in product((old, new), RECIPES)
    ]
    example = [
        witness(archive, Query(vintage, "2023:Q4", mode))
        for vintage, mode in product(("ROUTPUT24Q2", "ROUTPUT24Q4"), RECIPES)
    ]
    result = {
        "workbook": WORKBOOK,
        "sha256": archive.sha256,
        "percent_scale": 10_000,
        "cases": cases,
        "witnesses": witnesses,
        "example": example,
        "rows": rows,
        "cache": cache_panel(archive, cases),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(cases)} GDP episodes, {len(rows)} receipt comparisons", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
