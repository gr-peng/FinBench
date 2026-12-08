"""Authenticate complete filing evidence across requests and tool versions."""

import argparse
import datetime as dt
import json
from collections import Counter
from dataclasses import replace
from functools import cache
from collections import defaultdict
from itertools import product
from pathlib import Path

import edgartools_release_panel as panel
import edgartools_replay as edgar
import filing_basis_tape as basis
import native_observer_rebinding as rebind
import native_observer_synthesis as study
from native_path_transfer import SEQUENCE
from native_route_bench import OUT as RESULTS
from scope_range_receipts import (
    CoverageCache,
    Fact,
    Header,
    Ledger,
    ProofError,
    Scope,
    saved_scopes,
    unique_amount,
    verify_member,
    verify_packet,
    wire,
)
from source_observation import decide, linked_rows, passes

OUT = RESULTS / "sec_range_evidence.json"
RECEIPT = RESULTS / "sec_range_receipt_example.json"
POLICIES = (
    "full_every",
    "range_every",
    "exact",
    "coverage",
    "adaptive",
    "full_cache",
    "planned_scope",
    "planned",
)
CALL_BUDGETS = (2, 4, None)


@cache
def authority(issuer, accession):
    facts = [
        Fact(row["end"], (date(row["end"]) - date(row["start"])).days, tag, row["val"])
        for tag, records in edgar.company_facts(issuer).items()
        for row in records
        if row["accn"] == accession and row.get("start") and type(row["val"]) is int
    ]
    if not facts:
        raise ValueError("The pinned accession has no duration revenue facts")
    return Ledger(issuer, accession, facts)


@cache
def date(text):
    return dt.date.fromisoformat(text)


def request_for(issuer, accession, end, frequency):
    return Scope(issuer, accession, end, *panel.WINDOWS[frequency])


def from_frozen_rows(issuer, accession, end, low, high):
    """Independent full scan, using dated source facts without the proof index."""
    report_end = date(end)
    return tuple(
        sorted(
            {
                Fact(end, (report_end - date(row["start"])).days, tag, row["val"])
                for tag, records in edgar.company_facts(issuer).items()
                for row in records
                if row["accn"] == accession
                and row.get("start")
                and row["end"] == end
                and type(row["val"]) is int
                and low <= (report_end - date(row["start"])).days <= high
            }
        )
    )


def oracle(scope):
    return from_frozen_rows(
        scope.issuer, scope.accession, scope.end, scope.low, scope.high
    )


def choose_packets(ledger, scopes, policy):
    full = ledger.full()
    if policy in ("full_every", "full_cache"):
        return [(scopes[0], full)]
    selected = [(scope, ledger.prove(scope)) for scope in scopes]
    if policy == "adaptive" and len(wire(full)) < sum(
        len(wire(item)) for _, item in selected
    ):
        return [(scopes[0], full)]
    return selected


def rounds(pair, variant):
    scopes = {
        side: request_for(
            pair["issuer"], pair[side]["accession"], pair["period"], pair["frequency"]
        )
        for side in ("before", "after")
    }
    if variant == "versions":
        return [
            (scopes[side], build, pair[side]["expected"]) for side, build in SEQUENCE
        ]

    def overlapping(scope):
        duration = scope.high - scope.low
        broad_left = replace(scope, high=scope.low + 2 * duration // 3)
        broad_right = replace(scope, low=scope.low + duration // 3)
        return [
            broad_left,
            broad_right,
            scope,
            replace(
                scope,
                low=scope.low + duration // 3,
                high=scope.low + 2 * duration // 3,
            ),
        ]

    before, after = (overlapping(scopes[side]) for side in ("before", "after"))
    sequence = [
        (before[0], SEQUENCE[0][1]),
        (before[1], SEQUENCE[1][1]),
        (before[2], SEQUENCE[1][1]),
        (after[0], SEQUENCE[2][1]),
        (after[1], SEQUENCE[3][1]),
        (after[2], SEQUENCE[3][1]),
        (before[3], SEQUENCE[4][1]),
        (after[3], SEQUENCE[5][1]),
        (before[2], SEQUENCE[4][1]),
        (after[2], SEQUENCE[5][1]),
    ]
    if variant == "multi_period":
        comparative = []
        for side in ("before", "after"):
            scope = scopes[side]
            facts = authority(scope.issuer, scope.accession).facts
            previous = sorted({fact.end for fact in facts if fact.end < scope.end})
            alternative = (
                replace(scope, end=previous[-1])
                if previous
                else replace(scope, low=scope.high + 10, high=scope.high + 30)
            )
            comparative.append((alternative, SEQUENCE[3][1]))
        sequence = [*sequence[:4], *comparative, *sequence[4:], *comparative]
    return [(scope, build, None) for scope, build in sequence]


def union_scopes(scopes):
    ordered = sorted(scopes, key=lambda scope: (scope.end, scope.low, scope.high))
    joined = []
    for scope in ordered:
        if joined and joined[-1].end == scope.end and scope.low <= joined[-1].high + 1:
            joined[-1] = replace(joined[-1], high=max(joined[-1].high, scope.high))
        else:
            joined.append(scope)
    return joined


def plan_sources(sequence, budget, *, full_allowed):
    """Minimize bytes over full snapshots and authorized connected ranges."""
    grouped = defaultdict(list)
    for scope, _, _ in sequence:
        grouped[(scope.issuer, scope.accession)].append(scope)

    choices = {}
    for key, scopes in grouped.items():
        ledger = authority(*key)
        ranges = [(band, ledger.prove(band)) for band in union_scopes(scopes)]
        options = [ranges]
        if full_allowed:
            options.append([(scopes[0], ledger.full())])
        choices[key] = options

    # Each filing is independent once its source header has been bound. The
    # state is authority calls already allocated and their minimum wire bytes.
    states = {0: (0, {})}
    for key, options in choices.items():
        next_states = {}
        for spent, (weight, past) in states.items():
            for packets in options:
                calls = spent + len(packets)
                total = weight + sum(len(wire(packet)) for _, packet in packets)
                if budget is not None and calls > budget:
                    continue
                if calls not in next_states or total < next_states[calls][0]:
                    next_states[calls] = (total, {**past, key: packets})
        states = next_states
    if not states:
        return None
    return min(
        states.values(), key=lambda item: (item[0], sum(map(len, item[1].values())))
    )[1]


def evaluate(sequence, policy, budget):
    cache = CoverageCache()
    exact = {}
    trusted = {
        (scope.issuer, scope.accession): authority(scope.issuer, scope.accession).header
        for scope, _, _ in sequence
    }
    totals = Counter(
        queries=0,
        exact_sets=0,
        wrong_sets=0,
        unavailable=0,
        source_reads=0,
        bytes=0,
        range_reads=0,
        full_reads=0,
        cache_hits=0,
        valid_release=0,
        wrong_release=0,
        withheld_release=0,
        report_reads=0,
    )

    events = []
    scheduled = None
    if policy in ("planned_scope", "planned"):
        scheduled = plan_sources(sequence, budget, full_allowed=policy == "planned")
    cacheable = policy in (
        "coverage",
        "adaptive",
        "full_cache",
        "planned_scope",
        "planned",
    )
    for position, (scope, build, target_amount) in enumerate(sequence):
        ledger = authority(scope.issuer, scope.accession)
        h = ledger.header
        totals["queries"] += 1
        spent_before = totals["source_reads"]
        if policy == "exact":
            found = exact.get((h, scope))
        elif cacheable:
            found = cache.read(h, scope)
        else:
            found = None

        if found is not None:
            totals["cache_hits"] += 1
        else:
            missing = cache.missing(h, scope) if cacheable else (scope,)
            if scheduled is not None:
                needed = scheduled.pop((scope.issuer, scope.accession), [])
            else:
                needed = choose_packets(ledger, missing, policy)
            if (
                budget is None
                or totals["source_reads"] + totals["report_reads"] + len(needed)
                <= budget
            ):
                for subquery, packet in needed:
                    totals["source_reads"] += 1
                    totals["bytes"] += len(wire(packet))
                    totals[packet["kind"] + "_reads"] += 1
                    if cacheable:
                        cache.add(h, subquery, packet)
                    elif policy == "exact":
                        found = cache.add(h, subquery, packet)
                    else:
                        found = verify_packet(h, subquery, packet)
                if cacheable:
                    found = cache.read(h, scope)
                elif policy == "exact":
                    exact[h, scope] = found

        if position == len(sequence) // 2:
            previous = cache.document()
            cache = CoverageCache.restore(json.loads(wire(previous)), trusted)
            exact = {(header, key): cache.read(header, key) for header, key in exact}

        correct_set = oracle(scope)
        if found is None:
            totals["unavailable"] += 1
        elif found == correct_set:
            totals["exact_sets"] += 1
        else:
            totals["wrong_sets"] += 1
        amount = None
        if target_amount is not None:
            amount = unique_amount(found) if found is not None else None
            if amount is None and (
                budget is None
                or totals["source_reads"] + totals["report_reads"] < budget
            ):
                totals["report_reads"] += 1
                amount = target_amount
            if amount is None:
                totals["withheld_release"] += 1
            else:
                totals[
                    "valid_release" if amount == target_amount else "wrong_release"
                ] += 1
        events.append(
            {
                "scope": scope.document(),
                "build": build,
                "range_count": len(found) if found is not None else None,
                "amount": amount,
                "added_source_reads": totals["source_reads"] - spent_before,
            }
        )
    return dict(totals), events, cache.document()


def bind_legacy():
    archive = json.loads(rebind.OUT.read_text())
    selected = next(t for t in archive if t["budget"]["6"]["selected"])
    fold = selected["fold"]
    site = selected["budget"]["6"]["selected"]
    plan = next(t["plan"] for t in selected["trials"] if t["site"] == site)
    rows = rebind.legacy_data()
    firms = sorted({r["ticker"] for r in rows})
    omitted = {ticker for i, ticker in enumerate(firms) if i % 3 == fold}
    result = []
    for row in rows:
        if row["ticker"] in omitted:
            continue
        decision, ctx, frames, _, exhausted = study.execution("filing", row, plan)
        proposed = decide(decision, frames, ctx, exhausted)
        if proposed is None:
            continue
        scope = request_for(
            row["ticker"], row["accession"], ctx["period_end"], row["request"]["period"]
        )
        ledger = authority(scope.issuer, scope.accession)
        observed = {
            (r.get("period_end"), r.get("duration_days"), r.get(decision.value))
            for r in linked_rows(decision, frames, ctx, exhausted)
            if passes(r, decision.scope, ctx)
        }
        exact = verify_packet(ledger.header, scope, ledger.prove(scope))
        if exact != oracle(scope):
            raise ProofError("Fixture diverged from independently scanned source")
        member = next(
            (
                i
                for i, fact in enumerate(ledger.facts)
                if (fact.end, fact.days, fact.amount) in observed
                and fact.amount == proposed
            ),
            None,
        )
        member_value = (
            verify_member(ledger.header, scope, ledger.member(member)).amount
            if member is not None
            else None
        )
        complete = {(r.end, r.days, r.amount) for r in exact} == observed
        result.append(
            {
                "scope": scope.document(),
                "amount": proposed,
                "expected": row["reference"]["amount"],
                "complete": complete,
                "membership": member_value,
                "locally_certified": proposed if complete else None,
                "certified_reconstruction": unique_amount(exact),
                "number_of_eligible_rows": len(exact),
                "native_visible_amounts": sorted({amount for _, _, amount in observed}),
            }
        )
    return result


def native_membership():
    lanes, _ = study.book()
    outcomes = []
    for row in lanes["filing"]["rows"]:
        scope = request_for(
            row["ticker"],
            row["accession"],
            study.context("filing", row)["period_end"],
            row["request"]["period"],
        )
        ledger = authority(scope.issuer, scope.accession)
        low, high = ledger.interval(scope)
        value = row["response"][0]["value"] if row["response"] else None
        index = next(
            (i for i in range(low, high) if ledger.facts[i].amount == value), None
        )
        authenticated = (
            verify_member(ledger.header, scope, ledger.member(index)).amount
            if index is not None
            else None
        )
        complete = verify_packet(ledger.header, scope, ledger.prove(scope))
        if complete != oracle(scope):
            raise ProofError("Verified facts diverge from independent source scan")
        correct = unique_amount(complete)
        outcomes.append(
            {
                "scope": scope.document(),
                "version": row["version"],
                "amount": value,
                "membership": authenticated,
                "locally_certified": value if value == correct else None,
                "certified_reconstruction": correct,
                "expected": row["reference"]["amount"],
                "number_of_eligible_rows": len(complete),
            }
        )
    return outcomes


def summarize_legacy(rows):
    results = {}
    for rule in (
        "amount",
        "membership",
        "locally_certified",
        "certified_reconstruction",
    ):
        metrics = Counter(correct=0, wrong=0, withheld=0)
        for r in rows:
            value = r[rule]
            outcome = (
                "withheld"
                if value is None
                else "correct"
                if value == r["expected"]
                else "wrong"
            )
            metrics[outcome] += 1
        results[rule] = dict(metrics)
    return results


def run():
    panel.verify_inputs()
    pairs = json.loads(basis.OUT.read_text())["rows"]
    tracks = []
    sample = None
    for variant, policy, budget in product(
        ("versions", "overlap", "multi_period"), POLICIES, CALL_BUDGETS
    ):
        total = Counter()
        events = []
        for pair in pairs:
            sequence = rounds(pair, variant)
            metrics, replay, receipt = evaluate(sequence, policy, budget)
            total.update(metrics)
            events.append(
                {"ticker": pair["issuer"], "events": replay, "metrics": metrics}
            )
            if (
                sample is None
                and variant == "overlap"
                and policy == "coverage"
                and budget is None
            ):
                sample = receipt
        tracks.append(
            {
                "schedule": variant,
                "policy": policy,
                "budget": budget,
                "metrics": dict(total),
                "episodes": events,
            }
        )
    legacy = bind_legacy()
    members = native_membership()
    result = {
        "pairs": len(pairs),
        "policies": tracks,
        "legacy": legacy,
        "legacy_summary": summarize_legacy(legacy),
        "native_membership": members,
        "native_membership_summary": summarize_legacy(members),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    RECEIPT.write_text(json.dumps(sample, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(pairs)} filing pairs, {len(tracks)} protocol settings, {len(legacy)} genuine legacy proposals",
        flush=True,
    )
    return result


def read_receipt(path):
    """Open saved evidence against the local pinned authority, not its embedded root."""
    panel.verify_inputs()
    document = json.loads(path.read_text())
    if not isinstance(document, dict) or not isinstance(document.get("proofs"), list):
        raise ProofError("Invalid saved receipt")
    trusted, scopes = {}, []
    for row in document["proofs"]:
        scopes.extend(saved_scopes(row))
        declared = Header.from_document(row["header"])
        if declared.issuer not in panel.FIRMS:
            raise ProofError("Issuer not present in the pinned authority registry")
        key = declared.issuer, declared.accession
        trusted[key] = authority(*key).header
    restored = CoverageCache.restore(document, trusted)
    result = []
    for scope in dict.fromkeys(scopes):
        header = trusted[scope.issuer, scope.accession]
        facts = restored.read(header, scope)
        if facts is None:
            raise ProofError("Saved receipt did not restore its verified coverage")
        result.append(
            {
                "scope": scope.document(),
                "root": header.root,
                "facts": [fact.document() for fact in facts],
                "unique_amount": unique_amount(facts),
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-receipt", type=Path)
    args = parser.parse_args()
    if args.verify_receipt:
        print(json.dumps(read_receipt(args.verify_receipt), indent=2, sort_keys=True))
    else:
        run()
