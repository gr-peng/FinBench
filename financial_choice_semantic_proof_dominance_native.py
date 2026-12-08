"""Audit directional proof reuse in both signed financial tool interfaces."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive_native import episode, execute, filing_catalogue
from financial_choice_semantic_proof_routing import versions
from financial_choice_semantic_proof_transport_native import relabel
from financial_choice_semantic_tree_transfer import experiment
from financial_choice_semantic_tree_native import Trial
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_semantic_proof_dominance_native.json"
NOISY_OUT = OUT.with_name(f"{OUT.stem}_noisy_replies.json")
HISTORY_OUT = OUT.with_name(f"{OUT.stem}_version_history.json")
RELEASES = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 1, 0), (1, 0, 1), (0, 0, 0))


@dataclass(frozen=True)
class Transition:
    name: str
    group: str
    source: Trial
    target: Trial
    expected: str
    alignment: dict | None = None


def strengthen(trial):
    names = trial.hypothesis
    bridges = {name: ((name, True), (names[(i + 1) % len(names)], True)) for i, name in enumerate(names)}
    return replace(trial, name=f"{trial.name}-strict", historical_x=bridges)


def tied_permissions(trial):
    row, _, _ = episode(trial, "invoice")
    quote = row.bundle.quote
    claim = quote.choices[0]
    tied = replace(claim, name="alternate")
    more_expensive = replace(tied, tiers=tuple(replace(tier, price=tier.price + 1) for tier in tied.tiers))
    public = replace(trial, name=f"{trial.name}-tie", pricing=replace(quote, choices=(claim, tied)))
    narrow = replace(trial, name=f"{trial.name}-narrow", pricing=replace(quote, choices=(claim, more_expensive)))
    return public, narrow


def transitions():
    synthetic = [trial for _, revision, trial in versions() if revision == "original"]
    filings, _ = filing_catalogue()
    existing = [("synthetic", trial) for trial in synthetic]
    existing.extend(("filings", trial) for revision, trial in filings.values() if revision == "original")
    for i, (group, trial) in enumerate(existing):
        stricter = strengthen(trial)
        if i % 2:
            aliased, mapping = relabel(stricter, f"dominance-alignment:{trial.name}")
            yield Transition(f"{i:02d}-strengthen-rename", group, trial, aliased, "one_way", mapping)
            yield Transition(f"{i:02d}-weaken-rename", group, aliased, trial, "obligation_weakened",
                             {later: earlier for earlier, later in mapping.items()})
        else:
            yield Transition(f"{i:02d}-strengthen", group, trial, stricter, "one_way")
            yield Transition(f"{i:02d}-weaken", group, stricter, trial, "obligation_weakened")
    for i, trial in enumerate(synthetic[::6]):
        tied, narrowed = tied_permissions(trial)
        yield Transition(f"{i:02d}-narrow-permission", "authorization", tied, narrowed, "one_way")
        yield Transition(f"{i:02d}-restore-permission", "authorization", narrowed, tied, "permission_expanded")


def noisy_replies(trial, candidate):
    probes = {name: {**rule, "answers": {**rule["answers"], candidate: (False, True)}}
              for name, rule in trial.probes.items()}
    return replace(trial, name=f"{trial.name}-noisy", probes=probes)


def reply_transitions():
    sources = (trial for _, revision, trial in versions() if revision == "original")
    for i, trial in enumerate(sources):
        less_informative = noisy_replies(trial, trial.hypothesis[0])
        if i % 2:
            aliased, mapping = relabel(less_informative, f"reply-alignment:{trial.name}")
            yield Transition(f"{i:02d}-widen-replies-rename", "query-answers", trial, aliased, "one_way", mapping)
            yield Transition(f"{i:02d}-restore-replies-rename", "query-answers", aliased, trial, "incompatible",
                             {later: earlier for earlier, later in mapping.items()})
        else:
            yield Transition(f"{i:02d}-widen-replies", "query-answers", trial, less_informative, "one_way")
            yield Transition(f"{i:02d}-restore-replies", "query-answers", less_informative, trial, "incompatible")


def mint(wire, transitions):
    receipts = {}
    for item in transitions:
        if item.source.name not in receipts:
            trial = item.source
            equality, _, _ = execute(wire, f"v2-{trial.name}", trial, transport=True)
            directional, _, _ = execute(wire, f"v3-{trial.name}", trial, transport=True, dominance=True)
            receipts[trial.name] = equality, directional
    return receipts


def paired(root, earlier_dialect, later_dialect, rows):
    public = provision(root)
    with Wire(root, f"prior-{earlier_dialect}", earlier_dialect, public, response_timeout=45) as source:
        receipts = mint(source, rows)

    details, totals = {}, defaultdict(Counter)
    with Wire(root, f"current-{later_dialect}", later_dialect, public, response_timeout=45) as current:
        for item in rows:
            equality, directional = receipts[item.source.name]
            _, fresh, reference = execute(current, f"b-{item.name}", item.target, equality,
                                           transport=True, alignment=item.alignment)
            _, reused, result = execute(current, f"d-{item.name}", item.target, directional,
                                          transport=True, dominance=True, alignment=item.alignment)
            if fresh != reused:
                raise ValueError(f"Proof dominance changed the signed effects or ledger for {item.name}")
            reason = result["proof_relation"] or result["proof_reuse"]
            if reason != item.expected:
                raise ValueError(f"{item.name} returned {reason} instead of {item.expected}")
            if reference["proof_reuse"] != "incompatible" or result["planning_runs"] > reference["planning_runs"]:
                raise ValueError(f"The directional arm repeated a planning call or the reference admitted {item.name}")
            metrics = dict(cases=1, compatible=int(reason == "one_way"), reused=int(result["proof_reuse"] == "reused"),
                           infeasible_reused=int(result["proof_reuse"] == "reused" and not result["settled"]),
                           equality_planning=reference["planning_runs"], directional_planning=result["planning_runs"],
                           equality_states=reference["proof_search_states"], directional_states=result["proof_search_states"],
                           settled=result["settled"], fee=result["fee"], capsule_receipt_bytes=result["receipt_bytes"])
            details[item.name] = {"relation": reason, "status": result["proof_reuse"], **metrics}
            for group in ("all", item.group, item.name.split("-", 1)[1]):
                totals[group].update(metrics)
    return {"summary": totals, "cases": details}


def run(rows):
    dialects, rows = tuple(DIALECTS), tuple(rows)
    with TemporaryDirectory(prefix="semantic-proof-dominance-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(paired, Path(scratch) / earlier, earlier, later, rows)
                for earlier, later in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Directional proof reuse depended on the signed tool dialect")
    return first


def time_native(repeats):
    rows = [item for i, item in enumerate(transitions()) if item.expected == "one_way" and i % 6 == 0]
    modes = ("equality", "directional")
    samples = {mode: [] for mode in modes}
    sizes = {mode: [] for mode in modes}
    with TemporaryDirectory(prefix="dominance-rpc-timing-") as scratch:
        root = Path(scratch) / "supply"
        public = provision(root)
        with Wire(root, "prior-timing", "invoice", public, response_timeout=45) as earlier:
            receipts = mint(earlier, rows)
        with Wire(root, "current-timing", "allocation", public, response_timeout=45) as current:
            for i in range(repeats):
                costs = {mode: [] for mode in modes}
                for n, item in enumerate(rows):
                    outcomes = {}
                    for mode in (modes if (i + n) % 2 == 0 else modes[::-1]):
                        directional = mode == "directional"
                        previous = receipts[item.source.name][int(directional)]
                        receipt, outcomes[mode], _ = execute(current, f"{i}-{mode}-{item.name}", item.target, previous,
                                                             transport=True, dominance=directional, alignment=item.alignment,
                                                             elapsed=costs[mode])
                        sizes[mode].append(len(json.dumps(receipt, separators=(",", ":")).encode()))
                    if outcomes["equality"] != outcomes["directional"]:
                        raise ValueError(f"The timed proof changed the outcome of {item.name}")
                for mode in modes:
                    samples[mode].append(sum(costs[mode]) / 1e6)
    return {"cases": len(rows), "repeats": repeats, "total_wall_ms": samples,
            "median_total_wall_ms": {mode: median(samples[mode]) for mode in modes},
            "median_receipt_bytes": {mode: median(sizes[mode]) for mode in modes}}


def apply_release(trial, version):
    obligation, answers, price = version
    if obligation:
        trial = strengthen(trial)
    if answers:
        trial = noisy_replies(trial, trial.hypothesis[0])
    if price:
        trial = replace(trial, probes={name: {**probe, "fee": probe["fee"] + 1}
                                      for name, probe in trial.probes.items()})
    return trial


def version_history():
    """Measure opportunities for retaining proofs across composed changes and rollbacks."""
    methods = ("previous", "last_two", "last_four", "archive")
    counts, rows = defaultdict(Counter), {}

    def quality(value):
        return (-1, 0) if value is None else (value[0], -value[1])

    for _, revision, trial in versions():
        if revision != "original":
            continue
        archived, optima, history = [], {}, []
        for i, version in enumerate(RELEASES):
            if version not in optima:
                current = apply_release(trial, version)
                optimal, retained, terminal, *_ = experiment(current)
                direct = terminal(retained(current.hypothesis), current.cash)
                optima[version] = (optimal[0] if optimal else None), (direct[0] if direct else None)
            optimum, direct = optima[version]
            reused = {}
            for method, retain in zip(methods, (1, 2, 4, len(RELEASES)), strict=True):
                admissible = [upper for old_version, upper in archived[-retain:]
                              if all(old <= new for old, new in zip(old_version, version, strict=True))]
                if any(quality(optimum) > quality(upper) for upper in admissible):
                    raise ValueError("A composed restriction broke the earlier upper bound")
                hit = bool(admissible) and quality(direct) >= min(map(quality, admissible))
                if hit and optimum != direct:
                    raise ValueError("The retained upper bound approved a suboptimal direct continuation")
                if i:
                    counts[method].update(transitions=1, eligible=int(bool(admissible)), reusable=int(hit))
                reused[method] = hit
            history.append({"release": version, "objective": optimum, "direct": direct, "reused": reused})
            archived.append((version, optimum))
        rows[trial.name] = history
    return {"summary": counts, "histories": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--time", type=int, metavar="REPEATS")
    mode.add_argument("--noisy-replies", action="store_true")
    mode.add_argument("--version-history", action="store_true")
    args = parser.parse_args()
    if args.time is not None:
        if args.time not in range(1, 21) or args.record:
            parser.error("Timing takes 1 to 20 repeats and emits live measurements")
        print(json.dumps(time_native(args.time)))
    else:
        if args.version_history:
            result, path = version_history(), HISTORY_OUT
        else:
            result = run(reply_transitions() if args.noisy_replies else transitions())
            path = NOISY_OUT if args.noisy_replies else OUT
        save_or_check(path, result, args.record)
        print(json.dumps(result["summary"]))
