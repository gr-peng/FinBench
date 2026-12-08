"""Cross-retry replay of reference allowances and isolated use of savings."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_augmentation_experiment import DIAGNOSTIC
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_retry import (
    RETRY_AUGMENTED,
    RETRY_BRANCH,
    RETRY_BUDGET_SLACK,
    RETRY_BUDGET_STAGES,
    RETRY_REFERENCE_BUDGET,
)
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_rpc_experiment import ROOT, Bundle
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_reference.json"
TRACES = ROOT / "financial_choice_budget_reference_traces.json"
MODES = (RETRY_BRANCH, RETRY_AUGMENTED, RETRY_REFERENCE_BUDGET, RETRY_BUDGET_SLACK)


def bundle_for(quote, dialect):
    return Bundle(quote, tuple(f"original:{r}" for r in quote.required), tuple(f"updated:{r}" for r in quote.required),
                  {}, "reference-budget", dialect, ())


def budget_shift(name, headroom, duplicate, dialect):
    fixture = billing.load(DIAGNOSTIC)
    original = Quote.from_json(fixture["quote"])
    roles = (*original.required, "preview", "aux")
    preview = Alternative("preview", 3, (Tier(2, 1, (*(0,) * len(original.required), 1, 0)),))
    options = tuple(replace(option, name=f"z{option.name}", tiers=tuple(replace(tier, weights=(*tier.weights, 0, 0))
                                                                      for tier in option.tiers))
                    for option in original.choices)
    quote = Quote("native-budget-shift", roles, 20, (preview, *options))
    baseline = (1,) * len(roles)
    actual = (*[fixture["truth"][role] for role in original.required], 0, 1)
    initial = Phase("initial", 2 + duplicate, (("tiny", "aggregate", ("aux",), 1), ("duplicate", "aggregate", ("aux",), duplicate)),
                    baseline, actual)
    retry = Phase("retry", 2, (("snapshot", "aggregate", ("f", "aux"), 1),), baseline, actual,
                  coverage=fixture["rates"] | {"preview": 1})
    return Episode(name, bundle_for(quote, dialect), "budget-shift", {"preview": 1}, quote.actions, 2 + duplicate, headroom,
                   (initial, retry), rank="cheapest")


def released_budget(name, headroom, duplicate, bridge, dialect):
    roles = ("old", "licensed", "bridge", "memo", "aux")
    quote = Quote("native-released-budget", roles, 20, (
        Alternative("a", 4, (Tier(5, 1, (1, 0, 0, 0, 0)),)),
        Alternative("b", 3, (Tier(8, 2, (0, 1, 1, 0, 0)),)),
    ))
    baseline = (1,) * len(roles)
    actual = (0, 1, bridge, 1, 1)
    initial = Phase("initial", 2 + duplicate, (("tiny", "aggregate", ("aux",), 1), ("duplicate", "aggregate", ("aux",), duplicate)),
                    baseline, actual)
    retry = Phase("retry", 2, (("snapshot", "aggregate", ("bridge", "memo", "aux"), 1),), baseline, actual,
                  coverage={"old": 1, "licensed": 2})
    return Episode(name, bundle_for(quote, dialect), "released-budget", {"old": 1}, ("a", "b"), 2 + duplicate, headroom,
                   (initial, retry), rank="cheapest")


def virtual_read_budget(name, headroom, duplicate, x, dialect):
    roles = ("old", "x", "y", "k", "z", "aux")
    quote = Quote("virtual-read-budget", roles, 20, (
        Alternative("a", 4, (Tier(5, 1, (1, 0, 0, 0, 0, 0)),)),
        Alternative("b", 3, (Tier(8, 3, (0, 1, 1, 1, 0, 0)), Tier(8, 3, (0, 1, 1, 0, 1, 0)))),
    ))
    baseline = (1,) * len(roles)
    actual = (0, x, 1, 1, 1, 1)
    initial = Phase("initial", 2 + duplicate, (("tiny", "aggregate", ("aux",), 1), ("candidate", "aggregate", ("aux", "k"), duplicate)),
                    baseline, actual)
    retry = Phase("retry", 2, (("snapshot", "aggregate", ("y", "k", "z", "aux"), 1),), baseline, actual,
                  coverage={"old": 1, "x": 2})
    return Episode(name, bundle_for(quote, dialect), "virtual-read-budget", {"old": 1, "x": 2, "y": 3, "z": 7},
                   ("a", "b"), 2 + duplicate, headroom, (initial, retry), rank="cheapest")


def panel(with_virtual=False):
    dialects = tuple(DIALECTS)
    for i, (headroom, duplicate) in enumerate(product((5, 6, 7, 8, 9), (2, 3, 4, 5))):
        yield budget_shift(f"budget-shift-{i}", headroom, duplicate, dialects[i % len(dialects)])
    for i, (headroom, duplicate, bridge) in enumerate(product((0, 1, 2), (2, 3, 4), (0, 1))):
        yield released_budget(f"released-budget-{i}", headroom, duplicate, bridge, dialects[i % len(dialects)])
    if with_virtual:
        for i, (headroom, duplicate, x) in enumerate(product((2, 3), (3, 4), (0, 1))):
            yield virtual_read_budget(f"virtual-read-{i}", headroom, duplicate, x, dialects[i % len(dialects)])
    yield from widened_filing_panel()


def reference_charge(step):
    paid = sum(row[3] for row in step["purchases"] + step.get("reference_purchases", []))
    read = sum(fee for _, kind, fee in step["verification_debits"] if kind not in ("explore", "terminal"))
    return paid + read + step.get("reference_supplement_fee", 0)


def compare(episode, reference, actual):
    if reference["correct"] and not actual["correct"]:
        raise ValueError(f'{episode["episode"]}: an enhanced reference effect was lost')
    for old, observed in zip(reference["chain"], actual["chain"]):
        old_purchases = [r[:-1] for r in old["purchases"]]
        projected = [r[:-1] for r in observed["purchases"] + observed["reference_purchases"]]
        if projected != old_purchases[:len(projected)]:
            raise ValueError("The reference-balance controller reordered ordinary purchases")
        for kind in ("base", "supplement"):
            original_reads = [row for row in old["verification_debits"] if row[1] == kind]
            anchored_reads = [row for row in observed["verification_debits"] if row[1] == kind]
            if anchored_reads != original_reads[:len(anchored_reads)]:
                raise ValueError("The reference-balance controller reordered protected reads")
        if observed["state"] == "committed":
            break
        if old["state"] != observed["state"] or reference_charge(old) != reference_charge(observed):
            raise ValueError("The unresolved enhanced reference changed its state or spending")
        if len(old_purchases) != len(projected):
            raise ValueError("The unresolved enhanced reference omitted a purchase debit")


def summary(rows):
    outcomes = defaultdict(Counter)
    for episode in rows:
        reference = episode["modes"][RETRY_BRANCH]
        family = "filing" if episode["group"].startswith("filing-") else episode["group"]
        for mode, actual in episode["modes"].items():
            if mode in RETRY_BUDGET_STAGES:
                compare(episode, reference, actual)
            projected = sum(reference_charge(step) for step in actual["chain"])
            outcomes[f"{family}/{mode}"].update(
                cases=1, correct=actual["correct"], lost=int(reference["correct"] and not actual["correct"]),
                gained=int(not reference["correct"] and actual["correct"]), total_fee=actual["total_fee"],
                reference_total=projected,
                exploratory_fee=sum(fee for step in actual["chain"] for _, kind, fee in step["verification_debits"]
                                    if kind == "explore"),
                omitted_supplement_fee=sum(step.get("reference_supplement_fee", 0) for step in actual["chain"]),
            )
    return {key: dict(value) for key, value in sorted(outcomes.items())}


def run(with_virtual=False):
    episodes = list(panel(with_virtual))
    with TemporaryDirectory(prefix="reference-verification-budget-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [episode for episode in episodes if episode.bundle.dialect == dialect], MODES)
                for dialect in DIALECTS]
        rows = [row for job in jobs for row in job.result()]
    return json.loads(json.dumps(summary(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--with-virtual", action="store_true")
    args = parser.parse_args()
    results, rows = run(with_virtual=args.with_virtual)
    output = OUT.with_name("financial_choice_budget_reference_extended.json") if args.with_virtual else OUT
    traces = TRACES.with_name("financial_choice_budget_reference_extended_traces.json") if args.with_virtual else TRACES
    if args.record:
        billing.save(output, results)
        billing.save(traces, rows)
    elif billing.load(output) != results or billing.load(traces) != rows:
        raise ValueError("The frozen verification-budget replay changed")
    print(json.dumps(results))
