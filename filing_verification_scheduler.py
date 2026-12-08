"""Schedule bounded claim verification after real filing arrivals."""

import gzip
import hashlib
import json
from collections import defaultdict
from itertools import product

from native_route_bench import OUT as RESULTS
from receipt_consensus import Report
from temporal_receipts import Claim, acquire_epoch
from tradingagents_filing_revisions import ROWS as ARRIVALS

OUT = RESULTS / "filing_verification_scheduler.json"
ROWS = RESULTS / "filing_verification_scheduler_rows.jsonl.gz"
SOURCES = ("source0", "source1", "source2")
POLICIES = (
    "certified_labels_only",
    "arrival_order",
    "joint_confirmation",
    "updated_first",
    "updated_then_joint",
)
LAYOUTS = ("shared_history", "two_linked", "independent_history")
BUDGETS = (3, 4, 6)


def issuer_panels(path=ARRIVALS):
    cases = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if (
                "metric" in row
                and row["delay_days"] == 0
                and row["cutoff"] == row["filed"]
            ):
                cases[row["issuer"], row["accession"]].append(row)
    taken = defaultdict(int)
    for (issuer, accession), panel in sorted(cases.items()):
        revisions = [
            r for r in panel if r["prior"] is not None and r["prior"] != r["fresh"]
        ]
        stable = [
            r
            for r in panel
            if r["prior"] is not None and r["prior_support"] == r["fresh_support"]
        ]
        if revisions and len(stable) >= 4 and taken[issuer] < 4:
            taken[issuer] += 1
            yield (issuer, accession), "one_notice", (revisions[0], *stable[:4])
            same_amount = next(
                (
                    r
                    for r in panel
                    if r["prior"] is not None
                    and r["prior"] == r["fresh"]
                    and r["prior_support"] != r["fresh_support"]
                ),
                None,
            )
            if same_amount is not None:
                yield (issuer, accession), "two_notices", (
                    revisions[0],
                    *stable[:3],
                    same_amount,
                )


def signature(support):
    encoded = json.dumps(support, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


def prepare(panel, layout, prior_fault):
    old, current, history = [], [], []
    for index, row in enumerate(panel):
        slot = "updated" if index == 0 else f"control{index}"
        old_claim = Claim(slot, signature(row["prior_support"]))
        old.append(old_claim)
        current.append(Claim(slot, signature(row["fresh_support"])))
        if layout == "shared_history" or (layout == "two_linked" and index <= 2):
            observed_epoch = 0
        else:
            observed_epoch = index
        # Each historical assertion asks whether the cached amount is correct.
        # All amounts were measured before arrival. Simulate conflicting receipts
        # from the same two groups, with one faulty group in each epoch.
        history.extend(
            Report(old_claim, (observed_epoch, source), source != prior_fault)
            for source in SOURCES[:2]
        )
    observed = max(report.source[0] for report in history)
    labels, _, _, _ = acquire_epoch(old, None, SOURCES, observed, history, limit=0)
    if labels:
        raise ValueError("Panel history must not certify an isolated prior action")
    reference = {
        claim.slot: row["prior"] == row["fresh"]
        for claim, row in zip(current, panel, strict=True)
    }
    flags = tuple(
        after.slot
        for before, after in zip(old, current, strict=True)
        if before != after
    )
    return tuple(current), tuple(history), observed + 1, reference, flags


def verify(
    claims, history, fresh_epoch, reference, flags, faulty, order, budget, policy
):
    def read(slot, source):
        return reference[slot] != (source == faulty)

    forward = claims if order < len(claims) else claims[::-1]
    start = order % len(claims)
    reordered = forward[start:] + forward[:start]
    labels, _, trace, inconsistent = acquire_epoch(
        reordered,
        read,
        SOURCES,
        fresh_epoch,
        () if policy == "certified_labels_only" else history,
        limit=budget,
        prioritize=policy in ("joint_confirmation", "updated_then_joint"),
        priority_slots=flags
        if policy in ("updated_first", "updated_then_joint")
        else (),
    )
    correct = sum(value == reference[slot] for slot, value in labels.items())
    return {
        "queries": len(trace),
        "confirmed": correct,
        "wrong": len(labels) - correct,
        "updated_certified": labels.get("updated") == reference["updated"],
        "complete": labels == reference,
        "inconsistent": inconsistent,
        "path": [f"{row['slot']}/{row['source']}" for row in trace],
    }


def summarize(rows):
    summary = {}
    for layout, budget, policy in product(LAYOUTS, BUDGETS, POLICIES):
        group = [
            row
            for row in rows
            if row["layout"] == layout
            and row["budget"] == budget
            and row["policy"] == policy
        ]
        metrics = (
            "queries",
            "confirmed",
            "wrong",
            "updated_certified",
            "complete",
            "inconsistent",
        )
        summary[f"{layout}/{budget}/{policy}"] = {
            "episodes": len(group),
            **{name: sum(row[name] for row in group) for name in metrics},
        }
    return summary


def run():
    scenarios, traces = [], []
    for (issuer, accession), pattern, panel in issuer_panels():
        scenarios.append(
            {
                "issuer": issuer,
                "accession": accession,
                "pattern": pattern,
                "claims": panel,
            }
        )
        for layout, prior_fault in product(LAYOUTS, SOURCES[:2]):
            claims, history, epoch, reference, flags = prepare(
                panel, layout, prior_fault
            )
            # Reverse the menu as well when two claims share priority. This
            # balances which one wins the tie across clock-wise rotations.
            menu_orders = len(claims) * (2 if pattern == "two_notices" else 1)
            for faulty, order, budget, policy in product(
                SOURCES, range(menu_orders), BUDGETS, POLICIES
            ):
                result = verify(
                    claims,
                    history,
                    epoch,
                    reference,
                    flags,
                    faulty,
                    order,
                    budget,
                    policy,
                )
                traces.append(
                    {
                        "issuer": issuer,
                        "accession": accession,
                        "pattern": pattern,
                        "layout": layout,
                        "prior_fault": prior_fault,
                        "current_fault": faulty,
                        "order": order,
                        "budget": budget,
                        "policy": policy,
                        **result,
                    }
                )
    summary = summarize([row for row in traces if row["pattern"] == "one_notice"])
    decoy = summarize([row for row in traces if row["pattern"] == "two_notices"])
    report = {
        "summary": summary,
        "two_notices": decoy,
        "panels": scenarios,
        "trace": ROWS.name,
    }
    OUT.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    with ROWS.open("wb") as destination:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=destination, mtime=0
        ) as compressed:
            for row in traces:
                compressed.write(
                    (
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                    ).encode()
                )
    print(
        json.dumps(
            {"panels": len(scenarios), "summary": summary, "two_notices": decoy},
            sort_keys=True,
        ),
        flush=True,
    )
    return report


if __name__ == "__main__":
    run()
