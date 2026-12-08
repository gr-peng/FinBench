"""Validate how an exact purchase reference survives a repriced retry."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_retry import (
    RETRY_ACTUAL,
    RETRY_ACTUAL_BRANCH,
    RETRY_BASE,
    RETRY_BRANCH,
    RETRY_COMMIT,
    RETRY_REFERENCE,
    RETRY_REFERENCE_BRANCH,
    RETRY_REFERENCE_STAGES,
)
from financial_choice_retry_experiment import (
    Episode,
    Phase,
    dialect_replay,
    filing_panel,
)
from financial_choice_rpc_experiment import ROOT, Bundle
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_reference.json"
TRACES = ROOT / "financial_choice_reference_traces.json"
MODES = (RETRY_BASE, RETRY_COMMIT, RETRY_ACTUAL, RETRY_REFERENCE)
BRANCH_MODES = (RETRY_BASE, RETRY_BRANCH, RETRY_ACTUAL_BRANCH, RETRY_REFERENCE_BRANCH)
REPLACEMENTS = ("full", "licensed", "licensed_with_refresh")


def replacement_panel():
    noise = tuple(f"field-{i}" for i in range(18))
    roles = ("old", "p1", "p2", "opaque", *noise)
    tail = (0,) * len(noise)
    quote = Quote("reference-catalogues", roles, 20, (
        Alternative("a", 4, (Tier(5, 1, (1, 0, 0, 0, *tail)),)),
        Alternative("b", 3, (Tier(8, 3, (0, 1, 1, 1, *tail)),)),
    ))
    before = (1,) * len(roles)
    after = (0, *before[1:])
    dialects = tuple(DIALECTS)
    prices = ((1, 3, 6), (2, 4, 5), (2, 3, 7), (3, 5, 9))
    for i, ((narrow, replica, target), headroom, scenario) in enumerate(product(prices, (0, 1, 2, 4), REPLACEMENTS)):
        start_catalog = (("narrow", "aggregate", ("opaque",), narrow), ("replica", "aggregate", ("opaque",), replica))
        full_scope = ("p1", "p2", "opaque") if scenario == "full" else ("p2", "opaque")
        distractor = target + replica - 1
        later_catalog = (("target", "aggregate", full_scope, target), ("broad", "aggregate", noise, distractor))
        initial = Phase("initial", 1 + narrow + replica, start_catalog, before, after)
        retry = Phase("retry", 1 + distractor, later_catalog, before, after, invalidate=scenario == "licensed_with_refresh")
        phases = (initial, retry, replace(retry, name="refresh", invalidate=False)) if retry.invalidate else (initial, retry)
        rates = {"old": 1, "p1": replica + 1}
        bundle = Bundle(quote, tuple(f"original:{role}" for role in roles), tuple(f"new:{role}" for role in roles),
                        rates, "reference", dialects[i % len(dialects)], ())
        yield Episode(f"replacement-{i}", bundle, scenario, rates, ("a", "b"), narrow + replica + target,
                      headroom, phases, rank="scope")


def duplicated_filing_panel():
    for episode in filing_panel():
        early = episode.phases[0]
        original, = early.catalog
        replica = ("replica", *original[1:])
        replacement = replace(early, catalog=(original, replica), ordinary=early.ordinary + replica[-1])
        yield replace(episode, premium=episode.premium + replica[-1], phases=(replacement, *episode.phases[1:]))


def audit_reference(episode, baseline, augmented):
    if baseline["correct"] and not augmented["correct"]:
        raise ValueError(f'{episode["episode"]}: exact reference lost an original effect')
    prior_reference = 0
    for ordinary, observed in zip(baseline["chain"], augmented["chain"]):
        old = [row[:-1] for row in ordinary["purchases"]]
        reference = observed.get("reference_purchases", [])
        projected = [row[:-1] for row in observed["purchases"] + reference]
        if old[:len(projected)] != projected:
            raise ValueError("The reconstructed reference has changed the original paid path")
        base_reads = [row for row in ordinary["verification_debits"] if row[1] == "base"]
        replay_reads = [row for row in observed["verification_debits"] if row[1] == "base"]
        if base_reads != replay_reads or (observed["state"] != "committed" and (
            observed["state"] != ordinary["state"] or len(projected) != len(old)
        )):
            raise ValueError("The reconstructed reference changed an ordinary unresolved attempt")
        spent = sum(row[3] for row in reference)
        if observed["posted_action"]:
            return int(prior_reference > 0)
        prior_reference += spent
    return 0


def summarize(rows):
    result = defaultdict(Counter)
    for row in rows:
        original = row["modes"][RETRY_BASE]
        for mode, run in row["modes"].items():
            with_reference = audit_reference(row, original, run) if mode in RETRY_REFERENCE_STAGES else 0
            group = "filing" if row["group"].startswith("filing-") else "replacement"
            reference = sum(p[3] for step in run["chain"] for p in step.get("reference_purchases", []))
            premium = sum(p[3] for step in run["chain"] for p in step["purchases"])
            for label in (group, row["group"]):
                result[f"{label}/{mode}"].update(
                    episodes=1, correct=run["correct"], total_fee=run["total_fee"], purchase_fee=premium,
                    reference_fee=reference, prior_reference_effects=with_reference,
                    lost=int(original["correct"] and not run["correct"]), gained=int(not original["correct"] and run["correct"]),
                )
    return {key: dict(value) for key, value in sorted(result.items())}


def run(modes=MODES):
    panel = [*replacement_panel(), *duplicated_filing_panel()]
    with TemporaryDirectory(prefix="reference-purchase-chain-") as directory, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(directory) / dialect, dialect,
                             [episode for episode in panel if episode.bundle.dialect == dialect], modes)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    return json.loads(json.dumps(summarize(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--branch", action="store_true")
    args = parser.parse_args()
    report, rows = run(BRANCH_MODES if args.branch else MODES)
    out = OUT.with_name("financial_choice_reference_branch.json") if args.branch else OUT
    traces = TRACES.with_name("financial_choice_reference_branch_traces.json") if args.branch else TRACES
    if args.record:
        billing.save(out, report)
        billing.save(traces, rows)
    elif billing.load(out) != report or billing.load(traces) != rows:
        raise ValueError("The frozen pricing-reference replay changed")
    print(json.dumps({key: row for key, row in report.items() if key.split("/")[0] in ("filing", "replacement")}))
