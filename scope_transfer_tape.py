"""Make receipt-transfer comparisons from independent market and filing replays."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from itertools import product

from benchmark import stable
import edgartools_release_panel as reports
import edgartools_replay as edgar
from fetch_data import FIRMS
import filing_basis_tape as filings
from native_route_bench import OUT as RESULTS
import yfinance_semantics as market

OUT = RESULTS / "scope_transfer_tape.json"
FIELDS = (
    "subject",
    "period",
    "duration",
    "request_mode",
    "build",
    "delivery_scope",
    "worker",
    "authorized_scope",
)
MARKET_EDIT = {"AAPL", "MSFT"}
FILING_EDIT = {"AAPL", "AMD", "IBM", "JNJ", "MSFT", "NVDA", "CSCO", "KO", "MCD", "META"}


@dataclass(frozen=True)
class Evidence:
    subject: str
    period: str
    duration: str
    request_mode: str
    build: str
    delivery_scope: str
    worker: str
    authorized_scope: str
    amount: int | float


def comparison(tool, split, origin, target, layout):
    # Amount agreement is graded independently of the cited identity.
    same_fact = (
        origin.subject,
        origin.period,
        origin.duration,
        origin.authorized_scope,
    ) == (target.subject, target.period, target.duration, target.authorized_scope)
    return {
        "tool": tool,
        "split": split,
        "layout": layout,
        "origin": asdict(origin),
        "target": asdict(target),
        "valid": same_fact and origin.amount == target.amount,
        "value_only": origin.amount == target.amount,
    }


def price_evidence(row, worker):
    basis = "quote" if row["close"] == row["quote_close"] else "adjusted"
    if row["close"] != row[f"{basis}_close"]:
        raise ValueError("Market receipt basis cannot be checked")
    return Evidence(
        row["ticker"],
        row["trade_date"],
        "daily",
        row["call"],
        row["version"],
        "Close",
        worker,
        basis,
        row["close"],
    )


def market_rows():
    captured = json.loads(market.OUT.read_text())["rows"]
    by_subject = defaultdict(list)
    for row in captured:
        by_subject[row["ticker"]].append(row)
    for subject, data in sorted(by_subject.items()):
        days = sorted({r["trade_date"] for r in data})[::5]
        other_subject = next(t for t in sorted(by_subject) if t != subject)
        # The quotes are all captured library outputs. Worker assignment is controlled.
        options = [r for r in data if r["trade_date"] in days]
        other = [
            r
            for r in by_subject[other_subject]
            if r["trade_date"] in days and r["call"] == "quote"
        ]
        for a, b in product(options, (*options, *other)):
            if b["ticker"] != subject and b["trade_date"] != a["trade_date"]:
                continue
            worker = (
                "a"
                if stable(subject, b["version"], b["call"], b["trade_date"])[0]
                in "01234567"
                else "b"
            )
            yield comparison(
                "market",
                "edit" if subject in MARKET_EDIT else "deploy",
                price_evidence(a, "a"),
                price_evidence(b, worker),
                "price_release",
            )


def account(case, side, mode, build, delivery, worker):
    return Evidence(
        case["issuer"],
        case["period"],
        case["frequency"],
        mode,
        build,
        case[delivery]["accession"],
        worker,
        case[side]["accession"],
        case[side]["expected"],
    )


def split(issuer):
    return "edit" if issuer in FILING_EDIT else "deploy"


def filing_rows():
    data = json.loads(filings.OUT.read_text())["rows"]
    first, middle, _, last = filings.CODES
    for row in data:
        old, new = "before", "after"
        for start, end in product((old, new), repeat=2):
            for request, code, physical in product(
                ("latest", "specified"), (first, middle, last), (old, new)
            ):
                issued = account(row, start, "latest", first, start, "a")
                worker = (
                    "a"
                    if stable(row["issuer"], code, request, physical)[0] in "01234567"
                    else "b"
                )
                target = account(row, end, request, code, physical, worker)
                yield comparison(
                    "filing", split(row["issuer"]), issued, target, "filing_arrival"
                )
        # One accession may contain more than one independently verified period.
        candidate = next(
            (
                r
                for r in data
                if r["issuer"] == row["issuer"]
                and r["period"] != row["period"]
                and r[new]["accession"] == row[new]["accession"]
            ),
            None,
        )
        if candidate:
            for code in (first, last):
                yield comparison(
                    "filing",
                    split(row["issuer"]),
                    account(row, new, "specified", first, new, "a"),
                    account(candidate, new, "specified", code, new, "a"),
                    "same_filing_other_period",
                )
        other = next(r for r in data if r["issuer"] != row["issuer"])
        yield comparison(
            "filing",
            split(row["issuer"]),
            account(row, old, "specified", first, old, "a"),
            account(other, old, "specified", first, old, "a"),
            "other_issuer",
        )


def duration_rows():
    """Use filings where a full year and its closing quarter share a period end."""
    periods = ("annual", "quarterly")
    for issuer in sorted(FIRMS):
        candidates = defaultdict(lambda: defaultdict(set))
        for records in edgar.company_facts(issuer).values():
            for raw in records:
                if (
                    raw.get("form") != "10-K"
                    or "start" not in raw
                    or raw["filed"] < "2015"
                ):
                    continue
                length = (
                    date.fromisoformat(raw["end"]) - date.fromisoformat(raw["start"])
                ).days
                for period in periods:
                    if reports.period_match(length, period):
                        candidates[raw["accn"], raw["end"]][period].add(raw["val"])
        verified = [
            (key, amounts)
            for key, amounts in sorted(candidates.items())
            if all(len(amounts[period]) == 1 for period in periods)
            and amounts["annual"] != amounts["quarterly"]
        ]
        for (accession, end), amounts in verified[-2:]:
            # These control receipts come from the frozen filing itself.
            receipts = {
                period: Evidence(
                    issuer,
                    end,
                    period,
                    "specified",
                    filings.CODES[-1],
                    accession,
                    "a",
                    accession,
                    next(iter(amounts[period])),
                )
                for period in periods
            }
            for old, new in product(periods, repeat=2):
                yield comparison(
                    "filing",
                    split(issuer),
                    receipts[old],
                    receipts[new],
                    "same_filing_two_durations",
                )


def run():
    reports.verify_inputs()
    rows = tuple((*market_rows(), *filing_rows(), *duration_rows()))
    result = {"fields": FIELDS, "rows": rows}
    OUT.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(len(rows), "receipt reuse comparisons", flush=True)
    return result


if __name__ == "__main__":
    run()
