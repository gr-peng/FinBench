"""Measure which signed historical proofs remain useful under limited storage."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive_native import execute
from financial_choice_semantic_proof_history_model import public as proof_terms
from financial_choice_semantic_proof_history_model import public_obligations
from financial_choice_semantic_proof_history_native import matches_public_scope, target
from financial_choice_semantic_proof_reference_native import cases, play
from financial_choice_semantic_proof_vault import RETENTION_POLICIES
from financial_choice_supplier import DIALECTS, provision

TAPE = ROOT / "financial_choice_semantic_proof_retention_tape_native.json"
ONLINE = ROOT / "financial_choice_semantic_proof_retention_online_native.json"
PREVIEW = ROOT / "financial_choice_semantic_proof_retention_preview_native.json"
PAIR_LIMITS = {"count": 1, "bytes": 8192, "policy": "match", "forward": False}
CAPACITIES = (2, 4, 6, 8)


def fixed_issuance(root, order, panel, *, capture=None, public_key=None):
    """Verify each earlier receipt alone against each later version of its workflow."""
    public = provision(root) if public_key is None else public_key
    proofs = {name: [] for name, _, _ in panel}
    events = []
    for release in range(8):
        dialect = order[release % len(order)]
        with Wire(root, f"retention-{release}-{dialect}", dialect, public, response_timeout=60) as wire:
            for name, family, trial in panel:
                current, roles = target(trial, release, mixed=True)
                label = f"{name}-{release}"
                terms = proof_terms(current, roles)
                receipt, expected, fresh = execute(wire, f"new-{label}", current, transport=True, dominance=True,
                                                   proof_history=PAIR_LIMITS)
                comparisons = []
                for source, old_receipt, old_roles, old_terms in proofs[name]:
                    alignment = {old_roles[role]: current_role for role, current_role in roles.items()}
                    if all(old == new for old, new in alignment.items()):
                        alignment = None
                    _, actual, proof = execute(wire, f"pair-{source}-{label}", current, transport=True, dominance=True,
                                                proof_history=PAIR_LIMITS, semantic_history=[(old_receipt, alignment)])
                    if actual != expected or proof["fee"] != fresh["fee"]:
                        raise ValueError(f"Pair {source} -> {label} changed the signed effect or bill")
                    if proof["archive_received"] != 1 or proof["proof_reuse"] == "archive_limit":
                        raise ValueError(f"Pair {source} -> {label} did not fit the audit request")
                    resources = matches_public_scope(old_receipt[0][2], old_roles, current, roles)
                    comparisons.append({"source": source, "reused": int(proof["proof_reuse"] == "reused"),
                                        "planning": proof["planning_runs"], "public_resources": resources,
                                        "public_scope": resources and public_obligations(old_terms, terms)})
                proofs[name].append((len(events), receipt, roles, terms))
                if capture is not None:
                    capture.append((current, roles, receipt))
                events.append({"workflow": name, "family": family, "release": release,
                               "settled": fresh["settled"], "fee": fresh["fee"], "planning": fresh["planning_runs"],
                               "receipt_bytes": fresh["receipt_bytes"], "comparisons": comparisons})
    return events


def exact_retention(events, capacity, *, objective):
    """Optimize access to a fixed stream of newly issued objects, with optional admission."""
    rewards = []
    for event in events:
        weights = {}
        for row in event["comparisons"]:
            if row["reused"]:
                weight = 1 if objective == "reuse" else event["planning"] - row["planning"]
                if weight > 0:
                    weights[row["source"]] = weight
        rewards.append(weights)
    live = [0] * (len(events) + 1)
    for step in range(len(events) - 1, -1, -1):
        live[step] = live[step + 1] | sum(1 << source for source in rewards[step])

    @cache
    def solve(step, held):
        if step == len(events):
            return 0
        reward = max((weight for source, weight in rewards[step].items() if held & (1 << source)), default=0)
        retained = held & live[step + 1]
        best = solve(step + 1, retained)
        incoming = (1 << step) & live[step + 1]
        if incoming:
            if retained.bit_count() < capacity:
                best = max(best, solve(step + 1, retained | incoming))
            else:
                evictable = retained
                while evictable:
                    oldest_bit = evictable & -evictable
                    best = max(best, solve(step + 1, (retained ^ oldest_bit) | incoming))
                    evictable ^= oldest_bit
        return reward + best

    result = solve(0, 0)
    solve.cache_clear()
    return result


def divergent_forks(events):
    """Replay the same history against two future versions that need different proofs."""
    by_version = [{row["source"]: row for row in event["comparisons"]} for event in events]
    forks, totals = [], Counter()
    for older, newer in combinations(range(len(events)), 2):
        if events[older]["workflow"] != events[newer]["workflow"]:
            continue
        alternatives = [[], []]
        for step in range(newer + 1, len(events)):
            comparisons = by_version[step]
            if older in comparisons and newer in comparisons:
                a, b = comparisons[older], comparisons[newer]
                if a["reused"] != b["reused"]:
                    selected = a if a["reused"] else b
                    if selected["planning"] < events[step]["planning"]:
                        alternatives[int(b["reused"])].append(step)
        for left, right in product(*alternatives):
            forks.append({"sources": [older, newer], "targets": [left, right]})
            for actual, other in ((left, right), (right, left)):
                now, wrong = by_version[actual], by_version[other]
                pair = (older, newer)
                choices = {"older": older, "newer": newer,
                           "resources": max(pair, key=lambda source: (now[source]["public_resources"], source)),
                           "scope": max(pair, key=lambda source: (now[source]["public_scope"], source)),
                           "wrong_scope": max(pair, key=lambda source: (wrong[source]["public_scope"], source))}
                for policy, source in choices.items():
                    totals[policy] += now[source]["reused"]
    return {"forks": forks, "branches": 2 * len(forks), "reused": totals}


def preview_replay(events, capacity, horizon, *, coverage):
    """Expose announced compatibility before admission, while using the signed result only on execution."""
    held = []
    summaries = Counter()
    public_scopes = [{row["source"] for row in event["comparisons"] if row["public_scope"]} for event in events]
    for step, event in enumerate(events):
        available = [row for row in event["comparisons"] if row["source"] in held]
        chosen = max(available, key=lambda row: (row["public_scope"], row["source"]), default=None)
        if event["release"] > 0:
            summaries.update(cases=1, settled=event["settled"], fee=event["fee"],
                             reused=chosen["reused"] if chosen else 0,
                             planning=chosen["planning"] if chosen else event["planning"])
        held.append(step)
        if len(held) <= capacity:
            continue
        announced = public_scopes[step + 1:step + 1 + horizon]

        def retain_value(evicted):
            retained = set(held) - {evicted}
            counts = (len(retained & compatible) for compatible in announced)
            return sum(bool(count) if coverage else count for count in counts)

        held.remove(max(held, key=lambda source: (retain_value(source), -source)))
    return summaries


def preview_report():
    evidence = json.loads(TAPE.read_text(encoding="utf-8"))
    events = evidence["events"]
    return {str(capacity): {str(horizon): {
        "coverage": preview_replay(events, capacity, horizon, coverage=True),
        "count": preview_replay(events, capacity, horizon, coverage=False),
    } for horizon in (0, 1, 4, 8)} for capacity in CAPACITIES}


def tape():
    dialects, panel = tuple(DIALECTS), cases()[:4]
    with TemporaryDirectory(prefix="proof-retention-tape-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fixed_issuance, Path(scratch) / order[0], order, panel) for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Fixed issuance depended on the initial tool interface")
    return {"events": first, "forks": divergent_forks(first), "oracle": {str(capacity): {
        "reuse": exact_retention(first, capacity, objective="reuse"),
        "planning_saved": exact_retention(first, capacity, objective="planning"),
    } for capacity in CAPACITIES}}


def online_policy(capacity, policy, panel, versions):
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="proof-retention-policy-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(play, Path(scratch) / order[0], order, panel, ("fresh", "reference"),
                            vault_entries=capacity, vault_policy=policy, release_order=versions)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Online retention depended on the initial tool interface")
    return first


def online():
    source = cases()
    groups = {"mixed": (source[:4], tuple(range(8))),
              "filing_rollback": (source[-4:], (0, 1, 4, 1, 2, 6, 4, 2))}
    report = {}
    for name, (panel, versions) in groups.items():
        report[name] = {"workflows": [label for label, _, _ in panel], "release_order": versions, "capacities": {}}
        baseline = None
        for size in (4, 8):
            runs = {}
            for policy in RETENTION_POLICIES:
                result = online_policy(size, policy, panel, versions)
                if baseline is None:
                    baseline = result["summary"]["all"]["fresh"]
                    report[name]["fresh"] = baseline
                elif result["summary"]["all"]["fresh"] != baseline:
                    raise ValueError("Retention changed the independent control")
                runs[policy] = {"summary": result["summary"]["all"]["reference"],
                                "versions": {name: row for name, row in result["versions"].items()
                                             if name.endswith("-reference")}}
            report[name]["capacities"][str(size)] = runs
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.online:
        report = online()
        save_or_check(ONLINE, report, args.record)
        print(json.dumps({group: {size: {policy: row["summary"] for policy, row in runs.items()}
                                 for size, runs in data["capacities"].items()} for group, data in report.items()}))
    elif args.preview:
        report = preview_report()
        save_or_check(PREVIEW, report, args.record)
        print(json.dumps({size: {horizon: {policy: (row["reused"], row["planning"]) for policy, row in policies.items()}
                                 for horizon, policies in horizons.items()} for size, horizons in report.items()}))
    else:
        report = tape()
        save_or_check(TAPE, report, args.record)
        print(json.dumps({"oracle": report["oracle"], "forks": report["forks"]}))
