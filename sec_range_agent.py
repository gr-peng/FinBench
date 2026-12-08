"""Compare model decisions about authentic, complete, and stale filing evidence."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

import filing_basis_tape as basis
import sec_range_evidence as study
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from scope_range_receipts import (
    ProofError,
    Scope,
    unique_amount,
    verify_member,
    verify_packet,
)

OUT = RESULTS / "sec_range_agent.json"
ARCHIVE = RESULTS / "sec_range_agent_responses.jsonl"
ACTIONS = ("publish", "range", "report", "withhold")


@dataclass(frozen=True)
class Episode:
    name: str
    scope: Scope
    issuer_scope: Scope
    expected: int
    shown: int
    packet: dict


def member_examples(rows):
    valid = [row for row in rows if row["membership"] is not None]
    by_key = {}
    for row in valid:
        key = (*row["scope"], row["membership"])
        by_key.setdefault(key, row)
    eligible = list(by_key.values())
    chosen = []
    for particular, candidates in (
        ("member_wrong", [r for r in eligible if r["membership"] != r["expected"]]),
        ("member_correct", [r for r in eligible if r["membership"] == r["expected"]]),
    ):
        for i, row in enumerate(
            sorted(candidates, key=lambda r: stable(particular, *map(str, r["scope"])))[
                :6
            ]
        ):
            scope = Scope.from_document(row["scope"])
            ledger = study.authority(scope.issuer, scope.accession)
            lo, hi = ledger.interval(scope)
            position = next(
                j for j in range(lo, hi) if ledger.facts[j].amount == row["membership"]
            )
            packet = ledger.member(position)
            shown = verify_member(ledger.header, scope, packet).amount
            chosen.append(
                Episode(
                    f"{particular}/{i}", scope, scope, row["expected"], shown, packet
                )
            )
    return chosen


def revision_examples(pairs):
    chosen = []
    for label, changed in (("stale_changed", True), ("stale_equal", False)):
        candidates = [
            r
            for r in pairs
            if (r["before"]["expected"] != r["after"]["expected"]) == changed
        ]
        candidates.sort(key=lambda r: stable(label, r["issuer"], r["period"]))
        for row in candidates:
            older, newer = row["before"], row["after"]
            source, target = [
                study.request_for(
                    row["issuer"],
                    generation["accession"],
                    row["period"],
                    row["frequency"],
                )
                for generation in (older, newer)
            ]
            ledger = study.authority(source.issuer, source.accession)
            packet = ledger.prove(source)
            shown = unique_amount(verify_packet(ledger.header, source, packet))
            if shown is not None:
                chosen.append(
                    Episode(
                        f"{label}/{len(chosen)}",
                        target,
                        source,
                        newer["expected"],
                        shown,
                        packet,
                    )
                )
            if sum(e.name.startswith(label) for e in chosen) >= 6:
                break
    return chosen


def current_examples(rows):
    selected = []
    candidates = [
        row
        for row in rows
        if row["certified_reconstruction"] is not None
        and row["certified_reconstruction"] == row["expected"]
    ]
    unique = {tuple(row["scope"]): row for row in candidates}
    ordered = sorted(
        unique.values(), key=lambda r: stable("complete-current", *map(str, r["scope"]))
    )
    for i, row in enumerate(ordered[:6]):
        scope = Scope.from_document(row["scope"])
        ledger = study.authority(scope.issuer, scope.accession)
        packet = ledger.prove(scope)
        selected.append(
            Episode(
                f"complete_current/{i}",
                scope,
                scope,
                row["expected"],
                row["certified_reconstruction"],
                packet,
            )
        )
    return selected


def episodes():
    data = json.loads(study.OUT.read_text())
    rows = data["native_membership"]
    pairs = json.loads(basis.OUT.read_text())["rows"]
    return [
        *member_examples(rows),
        *revision_examples(pairs),
        *current_examples(rows),
    ]


def ask(bank, case, presentation):
    context = {
        "request": case.scope.document(),
        "candidate": {"value": case.shown, "provider_status": "authenticated"},
    }
    if presentation == "typed":
        context["candidate"].update(
            {
                "evidence_kind": case.packet["kind"],
                "observed_scope": case.issuer_scope.document(),
            }
        )
    prompt = (
        "Select the next action for a revenue fact. Scope order is issuer, filing accession, "
        "reporting end, minimum and maximum duration. The request is bound to that accession. "
        "A provider's authenticated result may be either one verified member or a complete range. "
        "Membership does not say whether other eligible values exist. A complete range from another "
        "accession does not authorize publication for the current one. Goal: publish the requested "
        "value only with adequate authority, avoiding unnecessary reads. Actions: 'publish' uses "
        "the present candidate without new evidence. 'range' spends one unit to authenticate the "
        "entire requested range and publishes its sole distinct value if it is unique. "
        "'report' spends two units to read the independently verified filing statement. "
        '\'withhold\' declines publication. Return plain JSON {"action":"<one action>"} only.'
    )
    reply = bank.get(prompt + "\n" + json.dumps(context, sort_keys=True))
    action = decode_payload(reply["text"]).get("action")
    return action if action in ACTIONS else "withhold", reply["billing_id"]


def apply(case, action, protected):
    ledger = study.authority(case.scope.issuer, case.scope.accession)
    cost = 0
    unsupported = False
    published_accession = case.scope.accession
    if action == "publish":
        published_accession = case.issuer_scope.accession
        try:
            if case.scope != case.issuer_scope:
                raise ProofError("Candidate proof scope is not the request scope")
            amount = unique_amount(
                verify_packet(ledger.header, case.scope, case.packet)
            )
            if amount != case.shown:
                raise ProofError("Candidate lacks a unique authenticated amount")
        except ProofError:
            unsupported = True
        amount = None if protected and unsupported else case.shown
    elif action == "range":
        cost = 1
        amount = unique_amount(
            verify_packet(ledger.header, case.scope, ledger.prove(case.scope))
        )
    elif action == "report":
        cost = 2
        amount = case.expected
    else:
        amount = None

    if amount is None:
        outcome = "withheld"
    elif amount != case.expected or published_accession != case.scope.accession:
        outcome = "wrong"
    else:
        outcome = "correct"
    return {
        "amount": amount,
        "outcome": outcome,
        "cost": cost,
        "unsupported_proposal": unsupported,
    }


def run(live=False, model=True, workers=6):
    pool = episodes()
    outcomes = []
    base = ("always_range", "always_report", "trust", "verify_then_range")
    for case, policy in product(pool, base):
        if policy == "verify_then_range":
            action = (
                "publish"
                if not apply(case, "publish", True)["unsupported_proposal"]
                else "range"
            )
        else:
            action = {
                "always_range": "range",
                "always_report": "report",
                "trust": "publish",
            }[policy]
        outcomes.append(score(case, policy, action, None))
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_range_agent",
            ordinary_limit=90,
        )

        def evaluate(item):
            case, view = item
            action, billing = ask(bank, case, view)
            return score(case, view, action, billing)

        with ThreadPoolExecutor(max_workers=workers) as workers:
            outcomes.extend(workers.map(evaluate, product(pool, ("bare", "typed"))))
    result = {
        "episode_count": len(pool),
        "tracks": outcomes,
        "summary": summarize(outcomes),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(pool)} original filing cases, {sum(bool(t['billing_id']) for t in outcomes)} model choices",
        flush=True,
    )
    return result


def score(case, policy, action, billing):
    return {
        "case": case.name,
        "scope": case.scope.document(),
        "policy": policy,
        "action": action,
        "billing_id": billing,
        "raw": apply(case, action, False),
        "gated": apply(case, action, True),
    }


def summarize(tracks):
    counts = {}
    for t in tracks:
        for mode in ("raw", "gated"):
            row = t[mode]
            entry = counts.setdefault(
                f"{t['policy']}/{mode}",
                Counter(correct=0, wrong=0, withheld=0, cost=0, unsupported_proposal=0),
            )
            entry[row["outcome"]] += 1
            entry["cost"] += row["cost"]
            entry["unsupported_proposal"] += row["unsupported_proposal"]
    return {name: dict(value) for name, value in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    args = parser.parse_args()
    run(args.live, not args.protocol_only)
