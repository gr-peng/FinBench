"""Audit proof transport across changes in the vocabulary and the executable contract."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_proof import Tier
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive_native import episode, execute, filing_catalogue
from financial_choice_semantic_proof_routing import versions
from financial_choice_semantic_tree_transfer import experiment
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_semantic_proof_transport_native.json"
STRENGTHENED = OUT.with_name(f"{OUT.stem}_obligation_strengthening.json")


def relabel(trial, salt, *, reorder=True):
    row, _, bridges = episode(trial, "invoice")
    quote = row.bundle.quote
    generator = Random(salt)
    names = generator.sample(tuple(f"col-{i}" for i in range(len(trial.fields))), len(trial.fields))
    mapping = dict(zip(trial.fields, names, strict=True)) | {"anchor": "anchor"}
    ordered = list(trial.fields)
    if reorder:
        generator.shuffle(ordered)
    originals = (*ordered, "anchor")
    aliases = tuple(mapping[role] for role in originals)
    index = {role: i for i, role in enumerate(quote.required)}
    choices = tuple(replace(action, tiers=tuple(
        replace(tier, weights=tuple(tier.weights[index[role]] for role in originals),
                mandatory=tuple(mapping[role] for role in tier.mandatory)) for tier in action.tiers
    )) for action in quote.choices)
    pricing = replace(quote, required=aliases, choices=choices, evidence_schema="reordered-v3")
    offers = tuple((f"pak-{i}", kind, tuple(mapping[role] for role in roles), fee)
                   for i, (_, kind, roles, fee) in enumerate(trial.offers))
    probes = {f"question-{i}": value for i, value in enumerate(trial.probes.values())}
    inherited = {key: tuple((mapping[role], bit) for role, bit in bridge["x"]) for key, bridge in bridges.items()}
    return replace(trial, fields=aliases[:-1], offers=offers, probes=probes, pricing=pricing, historical_x=inherited), mapping


def shifted_prices(trial):
    row, _, _ = episode(trial, "invoice")
    quote = row.bundle.quote
    choices = tuple(replace(action, tiers=tuple(replace(tier, price=tier.price + 2) for tier in action.tiers))
                    for action in quote.choices)
    return replace(trial, pricing=replace(quote, skip=quote.skip + 2, choices=choices))


def changed_protection(trial):
    _, _, bridges = episode(trial, "invoice")
    inherited = {key: bridge["x"] for key, bridge in bridges.items()}
    name = trial.hypothesis[-1]
    role, sign = inherited[name][0]
    inherited[name] = ((role, not sign), *inherited[name][1:])
    return replace(trial, historical_x=inherited)


def changed_action_set(trial):
    row, _, _ = episode(trial, "invoice")
    quote = row.bundle.quote
    alternative = quote.choices[0]
    # This tier makes an action available even when none of the previous deciding bits match.
    anchor = quote.required.index("anchor")
    weights = tuple(int(i == anchor) for i in range(len(quote.required)))
    prominent = replace(alternative, tiers=(*alternative.tiers, Tier(0, 1, weights)))
    return replace(trial, pricing=replace(quote, choices=(prominent, *quote.choices[1:])))


def transitions():
    filings, provenance = filing_catalogue()
    synthetic = [trial for _, rev, trial in versions() if rev == "original" and trial.name.endswith(("-1-original", "-5-original"))]
    sources = [("synthetic", trial, None) for trial in synthetic]
    sources.extend(("filings", trial, provenance[trial.name.removesuffix("-original")])
                   for rev, trial in filings.values() if rev == "original")
    for index, (panel, source, provenance) in enumerate(sources):
        renamed, mapping = relabel(source, f"proof-transport-v2:{source.name}")
        for label, target, alignment, equivalent in (
            ("alias", renamed, mapping, True),
            ("economically-shifted", shifted_prices(renamed), mapping, True),
            ("changed-obligation", changed_protection(renamed), mapping, False),
            ("same-name-drift", changed_action_set(source), None, False),
        ):
            name = f"{index:02d}-{label}"
            yield name, panel, source, target, alignment, equivalent, provenance


def paired(root, source_dialect, target_dialect, proposals=None):
    public = provision(root)
    receipts = {}
    matrix = tuple(row for row in transitions() if proposals is None or row[0] in proposals)
    with Wire(root, f"origin-{source_dialect}", source_dialect, public, response_timeout=45) as earlier:
        for _, _, trial, _, _, _, _ in matrix:
            if trial.name not in receipts:
                receipts[trial.name] = execute(earlier, f"s-{trial.name}", trial, transport=True)[0]

    cases, summary = {}, defaultdict(Counter)
    with Wire(root, f"recipient-{target_dialect}", target_dialect, public, response_timeout=45) as current:
        for name, panel, trial, future, alignment, equivalent, provenance in matrix:
            previous = receipts[trial.name]
            _, baseline, reference = execute(current, f"b-{name}", future, transport=True)
            candidate = alignment if proposals is None else proposals[name]
            _, outcome, result = execute(current, f"t-{name}", future, previous, transport=True, alignment=candidate)
            if baseline != outcome:
                raise ValueError(f"An alignment changed the signed outcome or bill for {name}")
            got = result["proof_reuse"]
            if ((proposals is None and equivalent and got not in ("reused", "inconclusive"))
                    or (not equivalent and got in ("reused", "inconclusive"))):
                raise ValueError(f"Incorrect behavior transport decision for {name}: {got}")
            metrics = dict(cases=1, held_out_equivalent=int(equivalent), compatible=int(got in ("reused", "inconclusive")),
                           reused=int(got == "reused"), rejected=int(got in ("incompatible", "alignment_mismatch")),
                           baseline_planning=reference["planning_runs"], transport_planning=result["planning_runs"],
                           settled=result["settled"], fee=result["fee"])
            for key in ("all", panel, name.split("-", 1)[1]):
                summary[key].update(metrics)
            cases[name] = {"result": got, "measures": metrics, "source": provenance}
    return {"summary": summary, "cases": cases}


def run(proposals=None):
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="semantic-proof-transport-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(paired, Path(scratch) / origin, origin, target, proposals)
                for origin, target in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Proof transport depended on the signed tool dialect")
    return first


def time_native(repeats):
    """Time only the signed execute RPC, including transport checks and ledger writes."""
    selected = [row for row in transitions() if row[5] and int(row[0].split("-", 1)[0]) % 3 == 0]
    methods = "baseline", "reuse"
    samples = {method: [] for method in methods}
    with TemporaryDirectory(prefix="proof-transport-timing-") as scratch:
        root = Path(scratch) / "supply"
        public = provision(root)
        receipts = {}
        with Wire(root, "timing-source", "invoice", public, response_timeout=45) as earlier:
            for _, _, trial, _, _, _, _ in selected:
                if trial.name not in receipts:
                    receipts[trial.name] = execute(earlier, f"old-{trial.name}", trial, transport=True)[0]
        with Wire(root, "timing-current", "allocation", public, response_timeout=45) as current:
            for repeat in range(repeats):
                batch = {method: [] for method in methods}
                for i, (name, _, trial, target, alignment, _, _) in enumerate(selected):
                    pair = {}
                    for method in methods if (repeat + i) % 2 == 0 else methods[::-1]:
                        prior = receipts[trial.name] if method == "reuse" else None
                        _, pair[method], _ = execute(current, f"{repeat}-{method}-{name}", target, prior,
                                                     transport=True, alignment=alignment, elapsed=batch[method])
                    if pair["baseline"] != pair["reuse"]:
                        raise ValueError(f"The timed signed execution changed {name}")
                for method in methods:
                    samples[method].append(sum(batch[method]) / 1e6)
    return {"cases": len(selected), "repeats": repeats, "total_wall_ms": samples,
            "median_total_wall_ms": {method: median(samples[method]) for method in methods}}


def stronger_obligations():
    """Compare strict historical obligation inclusion against canonical equality offline."""
    cases, totals = {}, Counter()

    def score(value):
        return (-1, 0) if value is None else (value[0], -value[1])

    for _, revision, case in versions():
        if revision != "original":
            continue
        names = case.hypothesis
        amended = replace(case, historical_x={name: ((name, True), (names[(i + 1) % len(names)], True))
                                               for i, name in enumerate(names)})
        prior, old_targets, *_ = experiment(case)
        current, new_targets, leaf, *_ = experiment(amended)
        inclusion = [(old_targets((name,)), new_targets((name,))) for name in names]
        if any(old & ~new for old, new in inclusion) or not any(old != new for old, new in inclusion):
            raise ValueError("A changed historical obligation was not strictly stronger")
        direct = leaf(new_targets(names), amended.cash)
        previous = prior[0] if prior else None
        optimum = current[0] if current else None
        present = direct[0] if direct else None
        reuse = score(present) >= score(previous)
        if score(optimum) > score(previous) or (reuse and present != optimum):
            raise ValueError(f"The one-way obligation bound failed on {case.name}")
        cases[case.name] = {"old": previous, "new": optimum, "direct": present, "reuse": reuse,
                            "strict_candidates": sum(old != new for old, new in inclusion)}
        totals.update(cases=1, old_feasible=int(previous is not None), new_feasible=int(optimum is not None),
                      reusable=int(reuse), reused_infeasibility=int(reuse and previous is None))
    return {"summary": totals, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--time", type=int, metavar="REPEATS")
    mode.add_argument("--stronger-obligations", action="store_true")
    args = parser.parse_args()
    if args.time is not None:
        if not 1 <= args.time <= 20 or args.record:
            parser.error("Timing takes 1 to 20 repeats and produces live measurements")
        print(json.dumps(time_native(args.time)))
    else:
        result = stronger_obligations() if args.stronger_obligations else run()
        save_or_check(STRENGTHENED if args.stronger_obligations else OUT, result, args.record)
        print(json.dumps(result["summary"]))
