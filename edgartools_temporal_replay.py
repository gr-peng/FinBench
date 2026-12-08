"""Separate changing source reliability from changing inputs to a cash-flow rule."""

import gzip
import json
from itertools import product

from edgartools_cashflow import verify_sources
from edgartools_noisy_replay import design
from native_route_bench import OUT as RESULTS
from receipt_consensus import Report
from temporal_receipts import Claim, acquire_epoch

OUT = RESULTS / "edgartools_temporal_replay.json"
ROWS = RESULTS / "edgartools_temporal_replay_rows.jsonl.gz"
SOURCES = ("source0", "source1", "source2")
POLICIES = (
    "refresh",
    "certified_labels",
    "persistent_fault",
    "opaque_dependencies",
    "scoped_epochs",
)


def changes(episode, shift):
    original, alternate, stable = episode.truth
    # Add queries with authentic, distinct held-out filings in each later epoch.
    introduced = (
        next(item for item in episode.heldout if item.action == "retain"),
        next(item for item in episode.heldout if item.action == "missing"),
    )
    return (
        {"anchor": original, "comparison": stable},
        {
            "anchor": alternate if shift else original,
            "comparison": stable,
            "new": introduced[0],
        },
        {"anchor": original, "comparison": stable, "new": introduced[1]},
    )


def evaluate(episode, shift, faulty, policy, limit):
    history = ()
    certified = {}
    for epoch, items in enumerate(changes(episode, shift)):
        truth = {slot: item.action == "retain" for slot, item in items.items()}
        claims = tuple(
            Claim(
                slot,
                "assumed_stable" if policy == "opaque_dependencies" else item.view.key,
            )
            for slot, item in items.items()
        )

        def read(slot, source):
            return truth[slot] != (source == faulty[epoch])

        current = tuple(claim for claim in claims if claim not in certified)
        labels, history, trace, inconsistent = acquire_epoch(
            current,
            read,
            SOURCES,
            epoch,
            () if policy in ("refresh", "certified_labels") else history,
            separate_faults=policy != "persistent_fault",
            limit=None if not epoch else limit,
        )
        if policy == "certified_labels":
            certified.update(
                {claim: labels[claim.slot] for claim in current if claim.slot in labels}
            )
            labels = {
                claim.slot: certified[claim] for claim in claims if claim in certified
            }
        stale = tuple(slot for slot, action in labels.items() if action != truth[slot])
        yield {
            "incident": episode.key,
            "epoch": epoch,
            "shift": shift,
            "faulty": faulty,
            "policy": policy,
            "limit": limit,
            "queries": len(trace),
            "trace": trace,
            "wrong": stale,
            "inconsistent": inconsistent,
            "complete": len(labels) == len(items) and not stale,
        }


def aggregated(rows):
    results = {}
    for limit, shift, policy in product((4, None), (False, True), POLICIES):
        matched = [
            r
            for r in rows
            if r["limit"] == limit
            and r["shift"] == shift
            and r["policy"] == policy
            and r["epoch"]
        ]
        name = f"{'rolling' if shift else 'stable'}/{limit}/{policy}"
        results[name] = {
            "checks": len(matched),
            "complete": sum(r["complete"] for r in matched),
            "wrong": sum(bool(r["wrong"]) for r in matched),
            "inconsistent": sum(r["inconsistent"] for r in matched),
            "queries": sum(r["queries"] for r in matched),
        }
    return results


def warm_histories(episodes):
    """Hold both policies to the same incomplete observations from the prior epoch."""
    for episode, shift, first, second in product(
        episodes, (False, True), SOURCES[:2], SOURCES
    ):
        old, new, _ = changes(episode, shift)
        current = tuple(Claim(slot, new[slot].view.key) for slot in old)
        old_claims = tuple(Claim(slot, item.view.key) for slot, item in old.items())
        ambiguous = tuple(
            Report(
                claim,
                (0, source),
                (old[claim.slot].action == "retain") != (source == first),
            )
            for claim, source in product(old_claims, SOURCES[:2])
        )
        prior_labels, _, _, _ = acquire_epoch(
            old_claims, None, SOURCES, 0, ambiguous, limit=0
        )
        if prior_labels:
            raise ValueError(
                "Warm history must leave both labels individually ambiguous"
            )
        truth = {claim.slot: new[claim.slot].action == "retain" for claim in current}

        def read(slot, source):
            return truth[slot] != (source == second)

        for policy in ("certified_labels", "scoped_epochs"):
            labels, _, trace, inconsistent = acquire_epoch(
                current,
                read,
                SOURCES,
                1,
                ambiguous if policy == "scoped_epochs" else (),
                limit=3,
            )
            wrong = tuple(
                slot for slot, action in labels.items() if truth[slot] != action
            )
            yield {
                "incident": episode.key,
                "epoch": 1,
                "experiment": "partial_history",
                "faulty": (first, second),
                "shift": shift,
                "limit": 3,
                "policy": policy,
                "wrong": wrong,
                "complete": labels == truth,
                "inconsistent": inconsistent,
                "initial": [
                    {
                        "slot": report.view.slot,
                        "dependency": report.view.dependency,
                        "source": report.source,
                        "action": report.action,
                    }
                    for report in ambiguous
                ],
                "queries": len(trace),
                "trace": trace,
            }


def run():
    verify_sources()
    episodes = tuple(design())
    rows = [
        row
        for episode, shift, faulty, policy, limit in product(
            episodes,
            (False, True),
            tuple(product(SOURCES, repeat=3)),
            POLICIES,
            (4, None),
        )
        for row in evaluate(episode, shift, faulty, policy, limit)
    ]
    summary = aggregated(rows)
    warm = list(warm_histories(episodes))
    for shift, policy in product((False, True), ("certified_labels", "scoped_epochs")):
        group = [
            row for row in warm if row["shift"] == shift and row["policy"] == policy
        ]
        summary[f"partial_history/{'rolling' if shift else 'stable'}/3/{policy}"] = {
            "checks": len(group),
            "complete": sum(row["complete"] for row in group),
            "wrong": sum(bool(row["wrong"]) for row in group),
            "queries": sum(row["queries"] for row in group),
        }
    OUT.write_text(
        json.dumps({"summary": summary, "trace": ROWS.name}, sort_keys=True, indent=2)
        + "\n"
    )
    lines = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in (*rows, *warm)
    )
    ROWS.write_bytes(gzip.compress(lines.encode(), mtime=0))
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    run()
