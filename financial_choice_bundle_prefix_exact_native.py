"""Verify a joint policy conditioned on an independently metered acquisition prefix."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_exact_bundles import ExactBundles
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_TAIL
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_bundle_prefix_exact_native.json"
TRACES = OUT.with_name("financial_choice_bundle_prefix_exact_native_traces.json")


def panel(width=8):
    common = tuple(f"m{i}" for i in range(width - 5))
    roles = (*common, "x", "y", "z", "u", "v")
    padding = (0,) * len(common)
    a = Alternative("a", 2, (Tier(3, 3, (*padding, 1, 1, 1, 1, 1), common),))
    b = Alternative("b", 1, (Tier(5, 2, (*padding, 0, 1, 0, 1, 1), common),))
    quote = Quote("prefix-bundle-joint", roles, 20, (a, b))
    old_rates = {role: (2 if i < 3 else 1) for i, role in enumerate(common)}
    old_rates["x"] = 5
    live = dict.fromkeys(common, 1)
    live.update(x=1, y=3)
    catalog = (("first", "aggregate", ("x", "u"), 2), ("second", "aggregate", ("y", "z", "v"), 3),
               ("cross", "aggregate", ("u", "v", "x"), 3))
    for ordinary, dialect in ((7, "invoice"), (8, "allocation")):
        bundle = bundle_for(quote, dialect)
        for i, fresh in enumerate(product((0, 1), repeat=5)):
            phase = Phase("settle", ordinary + width - 8, catalog, (1,) * width,
                          (*((1,) * len(common)), *fresh), coverage=live)
            yield Episode(f"prefix-{ordinary}-{i}", bundle, "bundle_prefix", old_rates, quote.actions,
                          5, 3, (phase,), demand="demand_fixed")


def run(width=8):
    paid_roles = width - 5
    cases = {case.name: case for case in panel(width)}
    with TemporaryDirectory(prefix="conditional-bundle-exact-") as scratch:
        rows = [row for dialect in ("invoice", "allocation") for row in dialect_replay(
            Path(scratch) / dialect, dialect, [case for case in cases.values() if case.bundle.dialect == dialect],
            (RETRY_MENU_BUNDLE_TAIL, RETRY_MENU_BUNDLE_EXACT),
        )]
    totals = {}
    for ordinary in (7, 8):
        by_budget = Counter()
        for row in rows:
            _, tag, world = row["episode"].split("-")
            if int(tag) != ordinary:
                continue
            reference = row["modes"][RETRY_MENU_BUNDLE_TAIL]
            exact = row["modes"][RETRY_MENU_BUNDLE_EXACT]
            old_base = [debit for debit in reference["chain"][-1]["verification_debits"] if debit[1] == "base"]
            final = exact["chain"][-1]
            new_base = [debit for debit in final["verification_debits"] if debit[1] == "base"]
            if reference["correct"] and not exact["correct"]:
                raise ValueError("Conditioning lost a signed reference outcome")
            prefix = set(cases[row["episode"]].bundle.quote.required[:paid_roles])
            if old_base != new_base or {r for r, _, _ in old_base} != prefix:
                raise ValueError(f"Incorrect paid prefix in {row['episode']}: {old_base!r}, {new_base!r}")
            if final.get("exact_bundle_paid_prefix_roles") != paid_roles or final.get("exact_bundle_worlds") != 32:
                raise ValueError("The exact branch did not condition on paid evidence")
            if reference["correct"]:
                by_budget["mask"] |= 1 << int(world)
            by_budget.update(cases=1, reference=reference["correct"], exact=exact["correct"],
                             gain=exact["correct"] - reference["correct"], reference_fee=reference["total_fee"],
                             exact_fee=exact["total_fee"])
        case = cases[f"prefix-{ordinary}-0"]
        phase = case.phases[0]
        state = (1,) * paid_roles + (UNKNOWN,) * 5
        planner = ExactBundles(case.bundle.quote, case.choices, state, phase.coverage, phase.catalog)
        best = planner.best((case.ceiling - paid_roles, phase.ordinary - paid_roles, case.premium),
                            by_budget.pop("mask", 0))
        if (best[0].bit_count(), best[1] + 32 * paid_roles) != (by_budget["exact"], by_budget["exact_fee"]):
            raise ValueError("Live conditional execution differed from the protected frontier")
        totals[str(ordinary)] = dict(by_budget)
    return totals, json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(8, 32, 64), default=8)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output, traces = OUT, TRACES
    if args.width != 8:
        output = OUT.with_name(f"{OUT.stem}_{args.width}.json")
        traces = OUT.with_name(f"{OUT.stem}_{args.width}_traces.json")
    result, rows = run(args.width)
    if args.record:
        billing.save(output, result)
        billing.save(traces, rows)
    elif result != billing.load(output) or rows != billing.load(traces):
        raise ValueError("Frozen conditional bundle replay changed")
    print(json.dumps(result))
