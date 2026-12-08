"""Replay rollbacks using bounded archives across independently signed deployments."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive import ProofScope, _anonymous_items
from financial_choice_semantic_proof_archive_native import episode, execute, filing_catalogue
from financial_choice_semantic_proof_dominance_native import RELEASES, apply_release
from financial_choice_semantic_proof_routing import versions
from financial_choice_semantic_proof_transport_native import relabel
from financial_choice_supplier import DIALECTS, freeze, provision
from finch_release_revalidation import encoding

OUT = ROOT / "financial_choice_semantic_proof_history_native.json"
MIXED_OUT = OUT.with_name(f"{OUT.stem}_mixed.json")
MIXED_RELEASES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (1, 1, 1), (0, 1, 0), (0, 0, 0), (0, 0, 1))
SETTINGS = {
    "fresh": (1, 8192, "match", False),
    "previous": (1, 8192, "scan", False),
    "four_scan": (4, 8192, "scan", False),
    "four_match": (4, 8192, "match", False),
    "four_forward": (4, 8192, "match", True),
    "byte_budget": (4, 2600, "match", True),
    "all": (8, 16384, "match", False),
}
SCOPE_SETTINGS = (4, 2600, "match", True)


def panel():
    for family, version, trial in versions():
        if version == "original" and trial.name.endswith(("-1-original", "-5-original")):
            yield f"{family}-{trial.name.split('-')[-2]}", "synthetic", trial
    filings, _ = filing_catalogue()
    for i, (version, trial) in enumerate((entry for entry in filings.values() if entry[0] == "original")):
        if i % 3 == 1:
            yield f"filing-{i:02d}", "filings", trial


def identity(trial):
    quote = episode(trial, "invoice")[0].bundle.quote
    return {role: role for role in quote.required}


def target(trial, n, mixed=False):
    current = apply_release(trial, (MIXED_RELEASES if mixed else RELEASES)[n])
    if n in (2, 4, 5, 6):
        return relabel(current, f"semantic-archive:{trial.name}:{n}")
    return current, identity(current)


def public_compatibility(entry, current, roles):
    """Rank by advertised resources before sending graphs to the signed verifier."""
    receipt, prior_roles = entry
    return matches_public_scope(receipt[0][2], prior_roles, current, roles)


def matches_public_scope(scope, prior_roles, current, roles):
    archived = ProofScope(*freeze(scope))
    labels = {role: prior_roles[original] for original, role in roles.items()}
    queries = _anonymous_items((tuple((candidate, tuple(sorted(bits))) for candidate, bits in sorted(probe["answers"].items())),
                                probe["fee"]) for probe in current.probes.values())
    goods = _anonymous_items(((kind, tuple(sorted(labels[role] for role in fields))), fee)
                             for _, kind, fields, fee in current.offers)
    scope = ProofScope("", (current.cash,) * 3, min(current.horizon, len(current.probes)), queries, goods)
    return scope.resources_restrict(archived, weaker_replies=True)


def payload(retained, roles, limits):
    submitted = []
    for receipt, older in retained:
        if len(submitted) == limits["count"]:
            break
        alignment = {older[name]: role for name, role in roles.items()}
        entry = (receipt, alignment if any(old != new for old, new in alignment.items()) else None)
        if len(encoding([*submitted, entry])) <= limits["bytes"]:
            submitted.append(entry)
    return submitted


def remember(retained, receipt, current_roles, limit):
    for offset, (old, roles) in enumerate(retained):
        if old == receipt:
            retained.pop(offset)
            current_roles = roles
            break
    retained.insert(0, (receipt, current_roles))
    del retained[limit:]


def replay(root, dialects, cases, modes, repeats=0, mixed=False):
    public = provision(root)
    totals, records, times, selection_times = defaultdict(Counter), {}, defaultdict(list), defaultdict(list)
    for run in range(max(repeats, 1)):
        archive = defaultdict(list)
        for n in range(len(RELEASES)):
            dialect = dialects[n % len(dialects)]
            with Wire(root, f"release-{n}-{dialect}", dialect, public, response_timeout=45) as wire:
                for j, (name, family, quote) in enumerate(cases):
                    current, roles = target(quote, n, mixed)
                    if not n:
                        first, _, _ = execute(wire, f"r{run}-{name}-initial", current, transport=True, dominance=True)
                        for method in modes:
                            archive[name, method].append((first, roles))
                        continue
                    outcomes = {}
                    shift = (run + j + n) % len(modes)
                    for method in (*modes[shift:], *modes[:shift]):
                        count, size, policy, forward = SCOPE_SETTINGS if method == "scope_budget" else SETTINGS[method]
                        limits = {"count": count, "bytes": size, "policy": policy, "forward": forward}
                        retained = archive[name, method]
                        selection_start = perf_counter_ns() if repeats else None
                        candidates = retained
                        if method == "scope_budget":
                            candidates = sorted(retained, key=lambda item: not public_compatibility(item, current, roles))
                        entries = payload(candidates, roles, limits) if method != "fresh" else None
                        if repeats:
                            selection_times[method].append(perf_counter_ns() - selection_start)
                        receipt, outcomes[method], result = execute(
                            wire, f"r{run}-{name}-{n}-{method.replace('_', '-')}", current, transport=True, dominance=True,
                            proof_history=limits, semantic_history=entries, elapsed=times[method] if repeats else None,
                        )
                        remember(retained, receipt, roles, count)
                        metrics = {"cases": 1, "reused": int(result["proof_reuse"] == "reused"),
                                   "forwarded": int(result["proof_issued"] == "forwarded"),
                                   "planning_runs": result["planning_runs"], "settled": result["settled"], "fee": result["fee"],
                                   "verified": result.get("archive_checked", 0), "skipped": result.get("archive_value_skips", 0),
                                   "request_bytes": len(encoding(entries)) if entries is not None else 0,
                                   "entries": len(entries or ()), "receipt_bytes": result["receipt_bytes"],
                                   "within_budget": int(len(entries or ()) <= count and len(encoding(entries or ())) <= size)}
                        if not metrics["within_budget"]:
                            raise ValueError("The client exceeded the signed history limits")
                        for tag in ("all", family, f"release-{n}"):
                            totals[tag, method].update(metrics)
                        records[f"{name}-{n}-{method}"] = metrics
                    if any(outcome != outcomes["fresh"] for outcome in outcomes.values()):
                        raise ValueError(f"Historical receipts changed the signed effect or ledger of {name}-{n}")
    summary = defaultdict(dict)
    for (group, method), metrics in totals.items():
        summary[group][method] = metrics
    result = {"summary": summary, "versions": records}
    if repeats:
        result["timings"] = {method: {"cases": len(samples), "rpc_median_ms": median(samples) / 1e6,
                                      "selection_median_ms": median(selection_times[method]) / 1e6,
                                      "total_median_ms": median(a + b for a, b in zip(samples, selection_times[method], strict=True)) / 1e6,
                                      } for method, samples in times.items()}
    return result


def run(mixed=False):
    cases, dialects, modes = tuple(panel()), tuple(DIALECTS), tuple(SETTINGS)
    if mixed:
        cases = cases[::2]
        modes = ("fresh", "byte_budget", "scope_budget", "all")
    with TemporaryDirectory(prefix="signed-proof-history-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, cases, modes, mixed=mixed)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Archive selection depended on which interface issued the first receipt")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--time", type=int, metavar="REPEATS")
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    if args.time is not None:
        if args.time not in range(1, 11):
            parser.error("Timing takes 1 to 10 repeats")
        with TemporaryDirectory(prefix="proof-history-timing-") as scratch:
            cases = tuple(panel())[::4]
            modes = ("fresh", "byte_budget", "scope_budget", "all") if args.mixed else ("fresh", "four_scan", "four_match", "four_forward")
            metrics = replay(Path(scratch) / "timing", tuple(DIALECTS), cases, modes, repeats=args.time, mixed=args.mixed)
            print(json.dumps(metrics["timings"]))
    else:
        result = run(args.mixed)
        save_or_check(MIXED_OUT if args.mixed else OUT, result, args.record)
        print(json.dumps({bucket: result["summary"][bucket] for bucket in ("all", "synthetic", "filings")}))
