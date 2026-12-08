"""Replay late arrivals from real SEC filings against a fixed TradingAgents query."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from functools import cache
from itertools import product

from build_data import DATA
from fetch_data import FIRMS
from filing_dependencies import Claim, FactHeader, FilingDependencies
from native_route_bench import OUT as RESULTS
from native_sec_clocks import FOLDER as SUBMISSIONS, extract
from tradingagents_statement_lineage import facts, statement_code, verify_sources

OUT = RESULTS / "tradingagents_filing_revisions.json"
ROWS = RESULTS / "tradingagents_filing_revisions_rows.jsonl.gz"
KINDS = ("Total Assets", "Revenue", "Operating Cash Flow", "Capital Expenditure")
METHODS = (
    "cold",
    "winning_accession",
    "winning_tag",
    "tag_directory",
    "notified_issuer",
    "notified_tag",
    "eligible_cell",
    "selection_dependencies",
)
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}


@dataclass(frozen=True)
class Event:
    issuer: str
    accession: str
    filed: str
    accepted_at: str
    report_period: str
    form: str


def mappings():
    env, _ = statement_code("annual")
    lines = dict(
        item for statement in env["_STATEMENTS"].values() for item in statement
    )
    return {kind: lines[kind] for kind in KINDS}, env["_SPANS"], env["_ANNUAL_FORMS"]


@cache
def duration(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def raw_index(ticker, tags):
    cells, batches, earliest = defaultdict(list), defaultdict(list), defaultdict(dict)
    us_gaap = facts(ticker)["facts"]["us-gaap"]
    for tag in tags:
        for ordinal, row in enumerate(
            us_gaap.get(tag, {}).get("units", {}).get("USD", ())
        ):
            header = FactHeader(
                tag,
                row["end"],
                row["filed"],
                row["accn"],
                row["form"],
                duration(row["start"], row["end"]) if "start" in row else None,
                ordinal,
            )
            cells[header.period].append((header, row))
            batches[header.accession].append(header)
            dates = earliest[tag]
            dates[header.accession] = min(
                dates.get(header.accession, header.filed), header.filed
            )
    # Any given transition withholds exactly one accession. Two minima suffice
    # to recover whether a tag had been visible before that accession arrived.
    minima = {
        tag: sorted((filed, accn) for accn, filed in timeline.items())[:2]
        for tag, timeline in earliest.items()
    }
    return cells, batches, minima


def official_events(issuer, cik, receipts, registry):
    key = f"CIK{cik:010d}.json.gz"
    capture = gzip.decompress((SUBMISSIONS / key).read_bytes())
    if hashlib.sha256(capture).hexdigest() != registry[key]:
        raise ValueError("SEC Submissions failed verification: " + issuer)
    decoded = extract(issuer, json.loads(capture), key)
    records = sorted(
        {
            Event(
                issuer,
                r["accession"],
                r["filing_date"],
                r["accepted_at"],
                r["report_date"],
                r["form"],
            )
            for r in decoded
            if r["form"] in FORMS
        },
        key=lambda event: (event.filed, event.accession),
    )
    periods = set()
    for event in records:
        periods.add(event.report_period)
        if "2021-01-01" <= event.filed <= "2026-07-31" and event.accession in receipts:
            batch = receipts[event.accession]
            if all(header.filed == event.filed for header in batch):
                recent = sorted(p for p in periods if p <= event.report_period)[-5:]
                comparative = {
                    header.period
                    for header in batch
                    if "2018" <= header.period <= event.report_period
                }
                yield event, tuple(sorted(set(recent) | comparative))


def published_snapshot(entries, horizon, withheld=None):
    material = defaultdict(list)
    for header, record in entries:
        if header.filed <= horizon and header.accession != withheld:
            material[header.tag].append(record)
    return {tag: {"units": {"USD": values}} for tag, values in material.items()}


def authoritative_value(claim, snapshot):
    adapter, _ = statement_code("annual")
    values, _ = adapter["_as_of"](
        snapshot, claim.tags, claim.cutoff, claim.span, claim.annual_forms
    )
    return values.get(claim.period)


def table_visible(tags, floor, cutoff, omit=None):
    return frozenset(
        tag
        for tag in tags
        if any(filed <= cutoff and accn != omit for filed, accn in floor.get(tag, ()))
    )


def eligible(claim, header):
    return (
        header.tag in claim.tags
        and header.period == claim.period
        and header.filed <= claim.cutoff
        and (header.days is None or claim.span[0] <= header.days <= claim.span[1])
    )


def evaluate(event, periods, index, batch, floor, layout):
    lines, spans, annual_forms = layout
    event_day = date.fromisoformat(event.filed)
    for delay in (0, 120):
        # Delay is an intervention on what the harness has received. It never
        # changes the filing date or the user's cutoff within a pair.
        horizon = (event_day + timedelta(days=delay)).isoformat()
        previous_day = (event_day - timedelta(days=1)).isoformat()
        for period in periods:
            entries = index[period]
            before = published_snapshot(entries, horizon, withheld=event.accession)
            after = published_snapshot(entries, horizon)
            old_headers = [
                header
                for header, _ in entries
                if header.filed <= horizon and header.accession != event.accession
            ]
            delivered = tuple(header for header in batch if header.period == period)
            for (kind, tags), (frequency, span), cutoff in product(
                lines.items(), spans.items(), (previous_day, horizon)
            ):
                claim = Claim(
                    tags,
                    period,
                    cutoff,
                    span,
                    annual_forms if frequency == "annual" else (),
                )
                prior_value = authoritative_value(claim, before)
                actual = authoritative_value(claim, after)
                state = FilingDependencies(claim)
                state.observe(old_headers)
                old_winner = state.winner
                examined = state.observe(delivered)
                new_winner = state.winner
                refresh = {
                    "cold": True,
                    "winning_accession": old_winner is not None
                    and old_winner.accession == event.accession,
                    "winning_tag": old_winner is not None
                    and any(
                        h.tag == old_winner.tag and eligible(claim, h)
                        for h in delivered
                    ),
                    "tag_directory": table_visible(tags, floor, cutoff, event.accession)
                    != table_visible(tags, floor, cutoff),
                    "notified_issuer": event.filed <= cutoff,
                    "notified_tag": event.filed <= cutoff
                    and any(h.tag in tags for h in batch),
                    "eligible_cell": any(
                        eligible(claim, header) for header in delivered
                    ),
                    "selection_dependencies": old_winner != new_winner,
                }
                # Check both identities against the independently executed upstream selector.
                values = {(h.tag, h.ordinal): r["val"] for h, r in entries}
                for winner, gold in ((old_winner, prior_value), (new_winner, actual)):
                    implied = values[(winner.tag, winner.ordinal)] if winner else None
                    if implied != gold:
                        raise ValueError(
                            f"Selection evidence disagrees with real wrapper: {event.accession}, {claim}"
                        )
                yield {
                    "issuer": event.issuer,
                    "accession": event.accession,
                    "metric": kind,
                    "period": period,
                    "frequency": frequency,
                    "filed": event.filed,
                    "cutoff": cutoff,
                    "delay_days": delay,
                    "prior": prior_value,
                    "fresh": actual,
                    "prior_support": asdict(old_winner) if old_winner else None,
                    "fresh_support": asdict(new_winner) if new_winner else None,
                    "compared_headers": examined,
                    "eligible_headers": sum(eligible(claim, h) for h in delivered),
                    "refresh": refresh,
                }


def summarize(rows):
    cohorts = {
        "all": rows,
        "eligible_cutoff": [r for r in rows if r["filed"] <= r["cutoff"]],
        "future_cutoff": [r for r in rows if r["filed"] > r["cutoff"]],
        "late_delivery": [
            r for r in rows if r["delay_days"] and r["filed"] <= r["cutoff"]
        ],
    }
    groups = {}
    for name, data in cohorts.items():
        groups[name] = {
            "queries": len(data),
            "amount_changed": sum(r["prior"] != r["fresh"] for r in data),
            "support_changed": sum(
                r["prior_support"] != r["fresh_support"] for r in data
            ),
            "metadata_comparisons": sum(r["compared_headers"] for r in data),
            "methods": {
                method: {
                    "replays": sum(r["refresh"][method] for r in data),
                    "stale_amount": sum(
                        not r["refresh"][method] and r["prior"] != r["fresh"]
                        for r in data
                    ),
                    "stale_support": sum(
                        not r["refresh"][method]
                        and r["prior_support"] != r["fresh_support"]
                        for r in data
                    ),
                }
                for method in METHODS
            },
        }
    return groups


def run():
    verify_sources()
    registry = {
        row["source"]: row["sha256"]
        for row in json.loads((SUBMISSIONS / "sources.json").read_text())
    }
    raw = {
        row["file"]: row["file_sha256"]
        for row in json.loads((DATA / "sources.json").read_text())
    }
    layout = mappings()
    tags = sorted({tag for choices in layout[0].values() for tag in choices})
    events, rows = [], []
    for issuer, cik in FIRMS.items():
        name = f"{issuer}.json.gz"
        if hashlib.sha256((DATA / "raw" / name).read_bytes()).hexdigest() != raw[name]:
            raise ValueError("Companyfacts failed verification: " + issuer)
        index, batches, floor = raw_index(issuer, tags)
        for event, periods in official_events(issuer, cik, batches, registry):
            events.append(asdict(event))
            rows.extend(
                evaluate(event, periods, index, batches[event.accession], floor, layout)
            )
    summary = summarize(rows)
    payload = {
        "summary": summary,
        "issuers": dict(Counter(e["issuer"] for e in events)),
        "events": len(events),
        "trace": ROWS.name,
    }
    OUT.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    with ROWS.open("wb") as destination:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=destination, mtime=0
        ) as compressed:
            for record in events + rows:
                compressed.write(
                    (
                        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                    ).encode()
                )
    print(json.dumps(payload, sort_keys=True), flush=True)
    return payload


if __name__ == "__main__":
    run()
