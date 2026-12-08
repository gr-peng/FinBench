"""Ablate partial-overlap certificates across new catalogue layouts."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_reference_experiment import audit_reference, replacement_panel
from financial_choice_retry import (
    RETRY_AUGMENTED,
    RETRY_BASE,
    RETRY_LAZY_OVERLAP,
    RETRY_OVERLAP,
    RETRY_REFERENCE_BRANCH,
    RETRY_STRUCTURE,
)
from financial_choice_retry_experiment import dialect_replay, filing_panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_overlap.json"
TRACES = ROOT / "financial_choice_overlap_traces.json"
MODES = (RETRY_BASE, RETRY_REFERENCE_BRANCH, RETRY_STRUCTURE, RETRY_OVERLAP)
LAZY_MODES = (RETRY_BASE, RETRY_REFERENCE_BRANCH, RETRY_OVERLAP, RETRY_LAZY_OVERLAP)
AUGMENTED_MODES = (RETRY_BASE, RETRY_OVERLAP, RETRY_LAZY_OVERLAP, RETRY_AUGMENTED)
LAYOUTS = ("inert", "conditional", "pivotal")


def overlap_panel():
    for source in replacement_panel():
        if source.headroom > 1:
            continue
        quote = source.bundle.quote
        anchor, alternative = quote.choices
        narrow, old_replica = source.phases[0].catalog
        shared = ("opaque", *(f"field-{i}" for i in range(7, 18)))
        for layout in LAYOUTS:
            qualified = quote
            if layout == "conditional":
                extra = ("field-0", "field-1")
                tier, = anchor.tiers
                weights = tuple(int(role in ("old", *extra)) for role in quote.required)
                conditional = replace(tier, weights=weights, mandatory=("old",))
                qualified = replace(quote, choices=(replace(anchor, tiers=(conditional,)), alternative))
            elif layout == "inert":
                extra = tuple(f"field-{i}" for i in range(5))
            else:
                extra = ("p2",)
            initial = replace(source.phases[0], catalog=(
                (narrow[0], narrow[1], shared, narrow[3]),
                (old_replica[0], old_replica[1], (*shared, *extra), old_replica[3]),
            ))
            if layout == "pivotal" and int(source.name.rsplit("-", 1)[1]) % 2:
                after = tuple(0 if role == "p2" else bit for role, bit in zip(quote.required, initial.after, strict=True))
                initial = replace(initial, after=after)
            yield replace(source, name=f"{source.name}-{layout}", group=layout,
                          bundle=replace(source.bundle, quote=qualified), phases=(initial, *source.phases[1:]))


def widened_filing_panel():
    for source in filing_panel():
        initial, *later = source.phases
        narrow, = initial.catalog
        missing = set(source.bundle.quote.required) - set(narrow[2])
        chosen = min(missing - source.rates.keys() or missing)
        additional = (*narrow[2], chosen)
        expanded = ("expanded", narrow[1], additional, narrow[3] + 1)
        initial = replace(initial, ordinary=initial.ordinary + expanded[-1], catalog=(narrow, expanded))
        yield replace(source, premium=source.premium + expanded[-1], rank="cheapest", phases=(initial, *later))


def summarize(rows):
    result = defaultdict(Counter)
    certificate = defaultdict(Counter)
    for row in rows:
        base = row["modes"][RETRY_BASE]
        group = row["group"]
        family = group.split("-")[0] if group.startswith(("filing-", "complement-")) else "replacement"
        groups = (family, group)
        for mode, run in row["modes"].items():
            if mode != RETRY_BASE:
                audit_reference(row, base, run)
            for group in groups:
                result[f"{group}/{mode}"].update(
                    cases=1, correct=run["correct"], total_fee=run["total_fee"],
                    gained=int(run["correct"] and not base["correct"]), lost=int(base["correct"] and not run["correct"]),
                    reference_fee=sum(purchase[3] for step in run["chain"] for purchase in step.get("reference_purchases", [])),
                )
                for step in run["chain"]:
                    metrics = step.get("overlap", {})
                    if metrics and metrics["status"] != "unused":
                        certificate[f"{group}/{mode}"].update({metrics["status"]: 1})
                        for field in ("worlds", "relevant", "collapsed", "released"):
                            certificate[f"{group}/{mode}"][field] += metrics[field]
                        if "replays" in metrics:
                            certificate[f"{group}/{mode}"]["replays"] += metrics["replays"]
                        if "enhanced_kept" in metrics:
                            certificate[f"{group}/{mode}"]["enhanced_kept"] += metrics["enhanced_kept"]
    return {"outcomes": {key: dict(value) for key, value in sorted(result.items())},
            "certificate": {key: dict(value) for key, value in sorted(certificate.items())}}


def run(modes=MODES):
    panel = [*overlap_panel(), *widened_filing_panel()]
    with TemporaryDirectory(prefix="overlapping-market-scopes-") as directory, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(directory) / dialect, dialect,
                             [episode for episode in panel if episode.bundle.dialect == dialect], modes)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    return json.loads(json.dumps(summarize(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--lazy", action="store_true")
    variants.add_argument("--augmented", action="store_true")
    args = parser.parse_args()
    report, rows = run(AUGMENTED_MODES if args.augmented else LAZY_MODES if args.lazy else MODES)
    name = "financial_choice_overlap"
    if args.augmented:
        name += "_augmented"
    elif args.lazy:
        name += "_lazy"
    out = OUT.with_name(f"{name}.json")
    traces = TRACES.with_name(f"{name}_traces.json")
    if args.record:
        billing.save(out, report)
        billing.save(traces, rows)
    elif billing.load(out) != report or billing.load(traces) != rows:
        raise ValueError("The frozen partial overlap replay changed")
    print(json.dumps({key: row for key, row in report["outcomes"].items() if key.split("/")[0] in ("filing", "replacement")}))
