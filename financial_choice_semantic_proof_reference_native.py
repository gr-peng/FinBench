"""Replay signed financial histories with full receipts and durable short references."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive_native import execute
from financial_choice_semantic_proof_history_native import matches_public_scope, panel, target
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import encoding

OUT = ROOT / "financial_choice_semantic_proof_reference_native.json"
WIDE = OUT.with_name(f"{OUT.stem}_wide.json")
EVICTED = OUT.with_name(f"{OUT.stem}_eviction.json")
CAPACITY = OUT.with_name(f"{OUT.stem}_capacity.json")
MODES = {"fresh": (2600, False), "full": (2600, False), "reference": (2600, True),
         "full_tight": (1150, False), "reference_tight": (1150, True)}


@dataclass(frozen=True)
class Candidate:
    token: list
    scope: list
    aliases: dict


def choose(archive, current, aliases, limits):
    ordered = sorted(archive, key=lambda item: not matches_public_scope(item.scope, item.aliases, current, aliases))
    payload = []
    for item in ordered:
        if len(payload) == limits["count"]:
            break
        alignment = {item.aliases[role]: new for role, new in aliases.items()}
        entry = (item.token, alignment if any(old != new for old, new in alignment.items()) else None)
        if len(encoding([*payload, entry])) <= limits["bytes"]:
            payload.append(entry)
    return payload


def update(archive, receipt, result, aliases, count):
    token = result.get("reference", receipt)
    header = result.get("reference_scope") if "reference" in result else receipt[0][1:3]
    for index, item in enumerate(archive):
        if item.token == token:
            archive.pop(index)
            aliases, header = item.aliases, header or [list(item.aliases.values()), item.scope]
            break
    if header is None or set(header[0]) != set(aliases.values()):
        raise ValueError("A new or renamed reference omitted its public scope")
    archive.insert(0, Candidate(token, header[1], aliases))
    del archive[count:]


def cases(wide=False):
    if not wide:
        return tuple(panel())[::2]
    chosen = [(name, family, trial) for name, family, trial in panel() if family == "filings" and len(trial.fields) >= 8]
    result = []
    for name, family, trial in chosen[:6]:
        used = {tuple(sorted(scope)) for _, _, scope, _ in trial.offers}
        scopes = [scope for size in (2, 3) for scope in combinations(sorted(trial.fields), size) if scope not in used]
        rng = Random(f"wide-reference-v1:{name}")
        extras = tuple((f"wide-{i}", "aggregate", scope, 2 + i % 3) for i, scope in enumerate(rng.sample(scopes, 8)))
        result.append((name, family, replace(trial, offers=(*trial.offers, *extras))))
    return tuple(result)


def play(root, order, panel, modes, *, repeats=0, vault_entries=None, vault_policy="fifo", release_order=range(8)):
    public = provision(root)
    totals, details, times = defaultdict(Counter), {}, defaultdict(list)
    for run in range(max(repeats, 1)):
        archives = defaultdict(list)
        for release, version in enumerate(release_order):
            dialect = order[release % 2]
            with Wire(root, f"release-{release}-{dialect}", dialect, public, response_timeout=60,
                      vault_entries=vault_entries, vault_policy=vault_policy) as wire:
                for i, (name, family, quote) in enumerate(panel):
                    current, aliases = target(quote, version, mixed=True)
                    outcomes = {}
                    shift = (i + release + run) % len(modes)
                    for mode in (*modes[shift:], *modes[:shift]):
                        budget, reference = MODES[mode]
                        limits = {"count": 4, "bytes": budget, "policy": "match", "forward": True}
                        if reference:
                            limits["resolved_bytes"] = 16384
                        archive = archives[name, mode]
                        start = perf_counter_ns() if repeats else None
                        submitted = choose(archive, current, aliases, limits) if mode != "fresh" else None
                        selection_ns = perf_counter_ns() - start if repeats else 0
                        elapsed = [] if repeats else None
                        receipt, outcomes[mode], result = execute(
                            wire, f"r{run}-{name}-{release}-{mode.replace('_', '-')}", current,
                            transport=True, dominance=True, proof_history=limits, semantic_history=submitted, elapsed=elapsed,
                        )
                        update(archive, receipt, result, aliases, limits["count"])
                        if not release:
                            continue
                        if repeats:
                            times[mode].append(selection_ns + elapsed[0])
                        if "reference" in result:
                            response = {"semantic_reference": result["reference"]}
                            if result["reference_scope"] is not None:
                                response["semantic_reference_scope"] = result["reference_scope"]
                        else:
                            response = {"semantic_proof": receipt}
                        row = dict(cases=1, settled=result["settled"], fee=result["fee"],
                                   reused=int(result["proof_reuse"] == "reused"), planning=result["planning_runs"],
                                   request_bytes=len(encoding(submitted)) if submitted is not None else 0,
                                   response_bytes=len(encoding(response)), resolved_bytes=result.get("archive_object_bytes", 0),
                                   references_found=result.get("archive_reference_found", 0),
                                   references_missing=result.get("archive_reference_missing", 0),
                                   full_fallback=int(reference and "reference" not in result))
                        for group in ("all", family):
                            totals[group, mode].update(row)
                        details[f"{name}-{release}-{mode}"] = row
                    if any(outcome != outcomes["fresh"] for outcome in outcomes.values()):
                        raise ValueError(f"Archive references changed the signed effect or ledger for {name}-{release}")
    summary = defaultdict(dict)
    for (group, mode), totals_for_mode in totals.items():
        summary[group][mode] = totals_for_mode
    report = {"summary": summary, "versions": details}
    if repeats:
        report["timings"] = {mode: {"cases": len(samples), "median_ms": median(samples) / 1e6,
                                    "mean_ms": sum(samples) / len(samples) / 1e6} for mode, samples in times.items()}
    return report


def run(wide=False, eviction=False, vault_entries=None):
    panel = cases(wide)
    modes = tuple(MODES) if not wide and not eviction else ("fresh", "full", "reference")
    if eviction:
        panel = panel[:4]
        if vault_entries is None:
            vault_entries = 2
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-proof-reference-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(play, Path(scratch) / order[0], order, panel, modes, vault_entries=vault_entries)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Reference replay depended on which dialect initially issued the receipt")
    return first


def capacity_sweep():
    capacities = (1, 2, 3, 4, 6, 8)
    reports = {str(capacity): run(eviction=True, vault_entries=capacity)["summary"]["all"]
               for capacity in capacities}
    full = reports["1"]["full"]
    fresh = reports["1"]["fresh"]
    if any(report["full"] != full or report["fresh"] != fresh for report in reports.values()):
        raise ValueError("Vault capacity affected a control that did not use references")
    return {"fresh": fresh, "full": full, "reference": {size: report["reference"] for size, report in reports.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--time", type=int, metavar="REPEATS")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--wide", action="store_true")
    layout.add_argument("--eviction", action="store_true")
    layout.add_argument("--capacity-sweep", action="store_true")
    args = parser.parse_args()
    if args.time is not None:
        if not 1 <= args.time <= 10:
            parser.error("Timing takes 1 to 10 repeats")
        if args.capacity_sweep:
            parser.error("The capacity sweep records paired outcomes and proof traffic")
        with TemporaryDirectory(prefix="proof-reference-timing-") as scratch:
            data = cases(args.wide)
            if not args.wide:
                data = data[:4] if args.eviction else data[::2]
            report = play(Path(scratch) / "issuer", tuple(DIALECTS), data, ("fresh", "full", "reference"),
                          repeats=args.time, vault_entries=2 if args.eviction else None)
            print(json.dumps(report["timings"]))
    elif args.capacity_sweep:
        report = capacity_sweep()
        save_or_check(CAPACITY, report, args.record)
        print(json.dumps({size: {metric: row[metric] for metric in ("reused", "planning", "references_missing")}
                          for size, row in report["reference"].items()}))
    else:
        report = run(args.wide, args.eviction)
        save_or_check(WIDE if args.wide else EVICTED if args.eviction else OUT, report, args.record)
        print(json.dumps(report["summary"]["all"]))
