"""Stress conditional proofs in independent processes with dense archival quotes."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_demand import Search
from financial_choice_proof import UNKNOWN
from financial_choice_proof_audit import dense
from financial_choice_rpc_experiment import ROOT, Bundle, replay, summarize
from financial_choice_supplier import DIALECTS, provision
from financial_threshold_guard_experiment import DEVELOPMENT_ISSUERS
from sqlite_financial_contract_transfer import billing, panel

OUT = ROOT / "financial_choice_demand.json"
DATA = ROOT / "financial_choice_demand_panel.json"
TRACES = ROOT / "financial_choice_demand_traces.json"
EXTRA = ROOT / "financial_choice_demand_stopping.json"
EXTRA_TRACES = ROOT / "financial_choice_demand_stopping_traces.json"
MODES = ("joint", "interval", "demand_fixed", "demand", "demand_fresh", "demand_tiny")
STOPPING = ("demand_agreement", "demand_prune")
PROFILES = ("half", "budgeted", "wide")
NODE_BUDGET = 50000
SEARCH_BUDGET = 4096


def make_bundles():
    actual, _ = panel()
    heldout = [entry for entry in actual if entry.issuer not in DEVELOPMENT_ISSUERS]
    answer = []
    for width in (32, 64):
        for shared in (True, False):
            for seed in range(6):
                scenario_seed = seed + width + (1000 if shared else 0)
                rng = Random(scenario_seed)
                chosen = rng.sample(heldout, width // 2)
                protected = {f"source-{i}": rng.randint(1, 9) for i in range(width)}
                # Use the same dense tier families as the earlier capacity audit.
                quote = dense(width, seed, shared)
                quote = replace(quote, name=f"dense-{'shared' if shared else 'crossing'}-{width}-{seed}")
                original, later = (tuple(cell.payload for pair in chosen for cell in getattr(pair, field))
                                   for field in ("original", "revised"))
                answer.append(Bundle(quote, original, later, protected,
                                     "shared" if shared else "crossing", tuple(DIALECTS)[seed % 2],
                                     tuple((pair.issuer, pair.period) for pair in chosen)))
    return answer


def covered(bundle, profile):
    role_names = bundle.quote.required
    width = len(role_names)
    fractions = {"half": width // 2, "budgeted": width * 2 // 3, "wide": width * 7 // 8}
    order = list(role_names)
    seed = sum(ord(ch) for ch in bundle.quote.name)
    Random(seed).shuffle(order)
    return {name: bundle.rates[name] for name in order[:fractions[profile]]}


def scenarios(bundle):
    q = bundle.quote
    rng = Random(sum(ord(ch) for ch in q.name) + 4021)
    roles = q.required
    mandatory = {role for option in q.choices for tier in option.tiers for role in tier.mandatory}

    def world(prob):
        return tuple(int(rng.random() < prob or role in mandatory) for role in roles)

    start = world(.8)
    mature = world(.66)
    near = world(.50)
    old_stale = world(.29)
    priorities = sorted(mandatory)
    changed = tuple(int(bit and role != priorities[0]) for role, bit in zip(roles, mature, strict=True))
    return {"stable": (start, start), "veto_revision": (mature, changed), "portfolio_shift": (start, near),
            "recovery": (old_stale, mature)}


def dialect_run(root, dialect, bundles, modes, order):
    rows = []
    public = provision(root)
    with Wire(root, f"dense-{dialect}", dialect, public) as wire:
        for index, bundle in enumerate(bundles):
            for profile in PROFILES:
                known = covered(bundle, profile)
                for scenario, (before, after) in scenarios(bundle).items():
                    row = {"quote": bundle.quote.name, "width": len(bundle.quote.required),
                           "family": bundle.family, "dialect": dialect, "profile": profile,
                           "scenario": scenario, "before": before, "after": after,
                           "protected": sorted(known), "modes": {}}
                    for mode in modes:
                        case = f"{index}-{profile}-{scenario.replace('_', '-')}-{mode.replace('_', '-')}"
                        strategy = "demand" if mode == "demand_tiny" else mode
                        row["modes"][mode] = replay(
                            wire, case, bundle, profile, strategy, before, after, order, protected=known,
                            node_budget=NODE_BUDGET, search_budget=8 if mode == "demand_tiny" else SEARCH_BUDGET,
                            diagnostics=True,
                        )
                    rows.append(row)
    return rows


def run(bundles=None, modes=MODES, order="impact"):
    if bundles is None:
        bundles = make_bundles()
    with TemporaryDirectory(prefix="choice-demand-wide-") as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(dialect_run, Path(tmp) / dialect, dialect,
                            [entry for entry in bundles if entry.dialect == dialect], modes, order)
                for dialect in DIALECTS]
        outcomes = [row for pending in jobs for row in pending.result()]
    by_size = {}
    for size in (32, 64):
        by_size.update({f"{size}/{key}": stats for key, stats in
                        summarize([entry for entry in outcomes if entry["width"] == size]).items()})
    report = {"all": summarize(outcomes, detail=True), "by_width": by_size}
    return json.loads(json.dumps(report)), json.loads(json.dumps(outcomes))


def freeze():
    selected = make_bundles()
    billing.save(DATA, [{"quote": row.quote.body, "provenance": row.provenance, "family": row.family,
                        "original": row.original, "revised": row.revised, "rates": row.rates, "dialect": row.dialect,
                        "profiles": {profile: covered(row, profile) for profile in PROFILES},
                        "scenarios": scenarios(row)} for row in selected])


def visibility_bound(bundles):
    result = {}
    for width in (32, 64):
        for profile in PROFILES:
            counters = {"certifiable": 0, "not_certifiable": 0, "unresolved_search": 0}
            for bundle in bundles:
                q = bundle.quote
                if len(q.required) != width:
                    continue
                scope = covered(bundle, profile)
                for _, state in scenarios(bundle).values():
                    observed = tuple(bit if role in scope else UNKNOWN for role, bit in zip(q.required, state, strict=True))
                    cost = q.prices(state)
                    known_best = [action for action, price in cost.items() if price == min(cost.values())]
                    answers = [Search(q, action, budget=12000).decide(observed) for action in known_best]
                    if any(check.permitted is True for check in answers):
                        counters["certifiable"] += 1
                    elif all(check.adverse is not None and check.acceptable is not None for check in answers):
                        for action, check in zip(known_best, answers, strict=True):
                            adverse = tuple((check.adverse >> i) & 1 for i in range(width))
                            adverse_prices = q.prices(adverse)
                            if (any(bit != UNKNOWN and bit != actual for bit, actual in zip(observed, adverse, strict=True))
                                    or adverse_prices[action] == min(adverse_prices.values())):
                                raise ValueError("A purported scope ceiling has no matching price counterexample")
                        counters["not_certifiable"] += 1
                    else:
                        counters["unresolved_search"] += 1
            result[f"{width}/{profile}"] = counters
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--stopping", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        freeze()
    else:
        bundles = make_bundles()
        summary, traces = run(bundles, modes=STOPPING if args.stopping else MODES)
        out, events = (EXTRA, EXTRA_TRACES) if args.stopping else (OUT, TRACES)
        if args.stopping:
            summary["visibility_bound"] = visibility_bound(bundles)
        if args.record:
            billing.save(out, summary)
            billing.save(events, traces)
        elif billing.load(out) != summary or billing.load(events) != traces:
            raise ValueError("Dense demand-driven replay changed")
        print(json.dumps(summary["by_width"]))
