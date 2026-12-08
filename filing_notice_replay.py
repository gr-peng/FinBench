"""Check completeness of filing deltas before reusing point-in-time evidence."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, astuple
from functools import cache
from itertools import chain

from filing_dependencies import Claim, FilingDependencies
from native_route_bench import OUT as RESULTS
from tradingagents_filing_revisions import (
    ROWS as ARRIVALS,
    mappings,
    raw_index,
    verify_sources,
)

OUT = RESULTS / "filing_notice_replay.json"
ROWS = RESULTS / "filing_notice_replay_rows.jsonl.gz"
MODES = (
    "complete",
    "missing_notice",
    "missing_scope",
    "missing_two_scopes",
    "same_count",
)
RULES = (
    "trust_delivery",
    "filing_index",
    "independent_count",
    "same_source_digest",
    "issuer_digest",
    "scope_digest",
    "scope_digest_one",
    "scope_digest_hold",
    "scope_digest_prefix_one",
    "adaptive_recovery",
)


def scope(header):
    return header.tag, header.period


def partition(headers):
    groups = defaultdict(list)
    for header in headers:
        groups[scope(header)].append(header)
    return {key: tuple(group) for key, group in groups.items()}


def digest(headers):
    # Hash a multiset of immutable metadata, including multiplicity and the
    # original provider position for same-day ties. Transport ordering is immaterial.
    ordered = sorted(json.dumps(astuple(row), separators=(",", ":")) for row in headers)
    encoded = ("[" + ",".join(ordered) + "]").encode()
    return hashlib.sha256(encoded).digest()


def corrupt(batch, old, mode, important):
    keys = sorted(batch, key=lambda key: (-important[key], key))
    if mode == "complete":
        return True, batch
    if mode == "missing_notice":
        return False, {}
    if mode in ("missing_scope", "missing_two_scopes"):
        omitted = set(keys[: 1 if mode == "missing_scope" else 2])
        return True, {key: rows for key, rows in batch.items() if key not in omitted}
    for key in keys:
        if old.get(key):
            # Swap a new header for a genuine older record in the same scope.
            # This models a stale substitution, preserving the row count.
            return True, {**batch, key: (old[key][-1], *batch[key][1:])}
    return True, batch


def obligations(claim):
    return tuple((tag, claim.period) for tag in claim.tags)


def verify_delta(policy, present, received, authority, demand):
    """Return usable metadata, unresolved scopes, and number of recovery reads.

    ``authority`` simulates a separate inventory and recovery service. Its
    decision-time interface provides only counts or digests, then requested
    notice scopes. A digest supplied by the same delivery is a negative control.
    """
    if policy not in RULES:
        raise ValueError("Unrecognized reconciliation policy")
    if policy in ("trust_delivery", "same_source_digest"):
        return received, set(), 0, 0
    if policy == "filing_index" and present:
        return received, set(), 0, 0
    if policy in ("filing_index", "independent_count", "issuer_digest"):
        incoming = tuple(chain.from_iterable(received.values()))
        expected = tuple(chain.from_iterable(authority.values()))
        if policy == "independent_count" and len(incoming) == len(expected):
            return received, set(), 0, 0
        if policy == "issuer_digest" and digest(incoming) == digest(expected):
            return received, set(), 0, 0
        return authority, set(), 1, len(expected)

    mismatches = [
        key
        for key in demand
        if digest(received.get(key, ())) != digest(authority.get(key, ()))
    ]
    mismatches.sort(key=lambda key: (-demand[key], key))
    if policy == "adaptive_recovery" and mismatches:
        # Charge four header-equivalents per recovery request in this ablation.
        scoped = 4 * len(mismatches) + sum(
            len(authority.get(key, ())) for key in mismatches
        )
        full = 4 + sum(map(len, authority.values()))
        if full < scoped:
            return authority, set(), 1, full - 4
    cap = {
        "scope_digest_hold": 0,
        "scope_digest_one": 1,
        "scope_digest_prefix_one": 1,
    }.get(policy, len(mismatches))
    repaired = {key: authority.get(key, ()) for key in mismatches[:cap]}
    return (
        {**received, **repaired},
        set(mismatches[cap:]),
        len(repaired),
        sum(map(len, repaired.values())),
    )


def selected(claim, history, notice):
    state = FilingDependencies(claim)
    state.observe(history)
    for key in obligations(claim):
        state.observe(notice.get(key, ()))
    return state.winner


def read_events():
    registry, queries = {}, defaultdict(list)
    with gzip.open(ARRIVALS, "rt") as f:
        for line in f:
            row = json.loads(line)
            event = row["issuer"], row["accession"]
            if "metric" not in row:
                registry[event] = row
            elif row["delay_days"] == 0:
                queries[event].append(row)
    return registry, queries


def evaluate(event, rows, layout, index, batch):
    lines, spans, forms = layout
    filed = event["filed"]
    history = {
        period: [
            header
            for header, _ in entries
            if header.filed <= filed and header.accession != event["accession"]
        ]
        for period, entries in index.items()
    }
    all_values = {
        header: entry["val"] for entries in index.values() for header, entry in entries
    }
    claims = tuple(
        Claim(
            lines[row["metric"]],
            row["period"],
            row["cutoff"],
            spans[row["frequency"]],
            forms if row["frequency"] == "annual" else (),
        )
        for row in rows
    )
    demand = Counter(
        key for claim in claims if claim.cutoff >= filed for key in obligations(claim)
    )
    important = Counter(
        (row["fresh_support"]["tag"], row["period"])
        for row in rows
        if row["prior"] != row["fresh"]
        and row["fresh_support"]["accession"] == event["accession"]
    )
    original = partition(batch)
    old = partition(chain.from_iterable(history.values()))

    @cache
    def choose(claim, bindings):
        winner = selected(claim, history[claim.period], dict(bindings))
        return winner, asdict(winner) if winner else None

    for mode in MODES:
        present, visible = corrupt(original, old, mode, important)
        for policy in RULES:
            reconciled, pending, recovery, delivered = verify_delta(
                policy, present, visible, original, demand
            )
            scores = Counter(
                queries=len(rows),
                recovery_reads=recovery,
                recovery_headers=delivered,
                unresolved_scopes=len(pending),
            )
            values_read = set()
            errors = []
            for row, claim in zip(rows, claims, strict=True):
                required = obligations(claim)
                bindings = tuple((key, reconciled.get(key, ())) for key in required)
                winner, marker = choose(claim, bindings)
                if policy == "scope_digest_prefix_one" and winner is not None:
                    # A missing fallback tag cannot change a result supported
                    # by an earlier tag whose complete row set is verified.
                    required = required[: claim.tags.index(winner.tag) + 1]
                if claim.cutoff >= filed and not pending.isdisjoint(required):
                    scores["withheld"] += 1
                    continue
                amount = all_values[winner] if winner is not None else None
                stale = marker != row["fresh_support"]
                error = amount != row["fresh"]
                scores["stale_support"] += stale
                scores["wrong_amount"] += error
                if marker != row["prior_support"] and winner is not None:
                    values_read.add(winner)
                if error:
                    errors.append(
                        [
                            row["metric"],
                            row["period"],
                            row["frequency"],
                            row["cutoff"],
                            amount,
                            row["fresh"],
                        ]
                    )
            yield {
                "issuer": event["issuer"],
                "accession": event["accession"],
                "fault": mode,
                "policy": policy,
                "payload_changed": visible != original,
                "count_changed": sum(map(len, visible.values())) != len(batch),
                "verified_value_reads": len(values_read),
                "withheld": scores["withheld"],
                "wrong_amount": scores["wrong_amount"],
                "stale_support": scores["stale_support"],
                **scores,
                "examples": errors[:2],
            }


def run():
    verify_sources()
    layout = mappings()
    tags = sorted({tag for choices in layout[0].values() for tag in choices})
    events, queries = read_events()
    results = []
    for ticker in sorted({issuer for issuer, _ in events}):
        index, batches, _ = raw_index(ticker, tags)
        for key, event in events.items():
            if key[0] == ticker:
                results.extend(
                    evaluate(event, queries[key], layout, index, batches[key[1]])
                )
    groups = defaultdict(Counter)
    for row in results:
        if row["fault"] == "same_count" and not row["payload_changed"]:
            continue
        group = groups[f"{row['fault']}/{row['policy']}"]
        group["filings"] += 1
        for name in (
            "queries",
            "withheld",
            "wrong_amount",
            "stale_support",
            "recovery_reads",
            "recovery_headers",
            "verified_value_reads",
        ):
            group[name] += row[name]
    report = {
        "summary": {key: dict(value) for key, value in groups.items()},
        "trace": ROWS.name,
    }
    OUT.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    with ROWS.open("wb") as destination:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=destination, mtime=0
        ) as compressed:
            for row in results:
                compressed.write(
                    (
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                    ).encode()
                )
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return report


if __name__ == "__main__":
    run()
