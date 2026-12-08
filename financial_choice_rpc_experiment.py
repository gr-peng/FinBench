"""Replay live supplier processes with overlapping quotes and staged filing revisions."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Harness, Wire
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_supplier import DIALECTS, MODES, provision
from financial_threshold_guard_model import panel
from sqlite_financial_contract_transfer import billing

ROOT = Path(__file__).resolve().parent / "native_route_results"
OUT = ROOT / "financial_choice_rpc.json"
DATA = ROOT / "financial_choice_rpc_panel.json"
TRACES = ROOT / "financial_choice_rpc_traces.json"
PROFILES = ("full", "anchor", "pivots", "preview")
SCHEDULES = ("stable", "first_discount_lost", "second_discount_lost", "anchor_lost", "restored", "both_discounts_lost")


@dataclass(frozen=True)
class Bundle:
    quote: Quote
    original: tuple
    revised: tuple
    rates: dict
    family: str
    dialect: str
    provenance: tuple


def make_bundle(item, i):
    names = item.quote.required
    n = len(names)
    start, skip = item.quote.supported * 10, item.quote.skip * 10
    span = skip - start
    finance_fee = item.quote.fee * 10
    floor_mid = start + span // 2
    anchor = Tier(start + span * 4 // 5, 1, (1, *(0,) * (n - 1)), (names[0],))

    def predicate(price, primary, n2):
        weights = tuple(3 if j == primary else 2 if j == n2 else 0 for j in range(n))
        return Tier(price, 4 if n > 4 else 3, weights, (names[primary],))

    primary = predicate(start, 1, 3)
    if i % 2 == 0:
        family = "shared_tiers"
        substitute = predicate(floor_mid, 2, 3)
        a = Alternative("fund_a", finance_fee, (anchor, primary, substitute))
        b = Alternative("fund_b", finance_fee + 2, tuple(replace(t, price=t.price + 1) for t in a.tiers))
    else:
        family = "crossing_tiers"
        a = Alternative("fund_a", finance_fee, (anchor, primary))
        substitute = predicate(start + span // 4, 2, 3)
        b = Alternative("fund_b", finance_fee + 2, (substitute, replace(anchor, price=anchor.price + 1)))
    quote = Quote(f"alternative-{item.quote.name.rsplit('/', 1)[-1]}", names, skip, (a, b))
    dialect = tuple(DIALECTS)[(i // 2) % 2]
    return Bundle(quote, item.original, item.revised, item.rates, family, dialect, item.provenance)


def panels():
    source = {"development": panel("development"), "heldout": panel()[:36]}
    return {split: [make_bundle(item, i) for i, item in enumerate(full)] for split, full in source.items()}


def rates(bundle, profile):
    names = bundle.quote.required
    if profile == "full":
        roles = names
    elif profile == "anchor":
        roles = names[:1]
    elif profile == "pivots":
        roles = names[:4]
    elif profile == "preview":
        roles = ()
    else:
        raise ValueError("Unknown tool capability profile")
    return {role: bundle.rates[role] for role in roles}


def scenarios(quote):
    full = (1,) * len(quote.required)

    def without(*indices):
        return tuple(int(i not in indices) for i in range(len(full)))

    transitions = ((full, full), (full, without(1)), (full, without(2)), (full, without(0)),
                   (without(1), full), (full, without(1, 2)))
    return dict(zip(SCHEDULES, transitions, strict=True))


def update(harness, bundle, before, after):
    changed = {role: (bundle.original if new else bundle.revised)[i]
               for i, (role, old, new) in enumerate(zip(bundle.quote.required, before, after, strict=True))
               if old != new}
    if changed:
        harness.scoped("publish", updates=changed)


def register(wire, case, bundle, price, mode, order="impact", **limits):
    wire.call(case, "register", quote=bundle.quote.body, original=bundle.original, rates=price, mode=mode, ordering=order,
              **limits)
    return Harness(wire, case, bundle.quote)


def effects(root, case):
    path = root / f"{case}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as observer:
        return dict(observer.execute("SELECT attempt, action FROM effects"))


def replay(wire, case, bundle, profile, mode, before, after, order="impact", *, protected=None, diagnostics=False,
           **limits):
    paid = rates(bundle, profile) if protected is None else protected
    h = register(wire, case, bundle, paid, mode, order, **limits)
    update(h, bundle, (1,) * len(before), before)
    job = h.prepare("before")
    if h.submit(job)["state"] != "queued" or h.result("poll", job)["state"] != "queued":
        raise ValueError("The irreversible effect was not staged")
    update(h, bundle, before, after)
    first = h.result("execute", job)
    final = first
    retried = first["state"] == "action_changed"
    if retried:
        updated = h.prepare("after-confirmed-refusal")
        h.submit(updated)
        final = h.result("execute", updated)
    ledger = effects(wire.root, case)
    actual = ledger.get(final["attempt"])
    if int(final["state"] == "committed") != len(ledger) or (actual is not None and actual != final["action"]):
        raise ValueError("Signed job response disagreed with the separate effect audit")
    baseline_prices = bundle.quote.prices(after)
    regret = 0 if actual is None else baseline_prices[actual] - min(baseline_prices.values())
    if mode != "corners" and regret:
        raise ValueError("A safe policy accepted a suboptimal issued action")
    result = {"initial": job.action, "effect": actual, "first_status": first["state"], "last_status": final["state"],
            "checked": first["checks"] + (final["checks"] if retried else 0),
            "fees": first["fee"] + (final["fee"] if retried else 0),
            "witness": first["observation"], "reads": first["reads"], "reissued": int(retried),
            "correct": int(actual is not None and regret == 0), "wrong": int(regret > 0),
            "unresolved": int(actual is None), "regret": regret}
    if diagnostics:
        stages = [first, final] if retried else [first]
        result["stages"] = [{key: entry[key] for key in ("action", "state", "checks", "reads", "observation", "fee")}
                            | {"proof": entry.get("conditional_proof", {})} for entry in stages]
        for metric in ("visits", "reused", "exhaustions", "guided_reads"):
            result[metric] = sum(stage["proof"].get(metric, 0) for stage in result["stages"])
        if any("proved_no_value" in stage["proof"] for stage in result["stages"]):
            result["proved_no_value"] = sum(stage["proof"].get("proved_no_value", 0) for stage in result["stages"])
    return result


def replay_dialect(root, dialect, bundles, modes=MODES, order="impact"):
    results = []
    public = provision(root)
    with Wire(root, f"local-{dialect}", dialect, public) as wire:
        for i, bundle in enumerate(bundles):
            for profile in PROFILES:
                for schedule, (before, after) in scenarios(bundle.quote).items():
                    row = {"quote": bundle.quote.name, "family": bundle.family, "dialect": dialect,
                           "profile": profile, "schedule": schedule, "before": before, "after": after, "modes": {}}
                    for mode in modes:
                        case = f"{i}-{profile}-{schedule.replace('_', '-')}-{mode.replace('_', '-')}"
                        row["modes"][mode] = replay(wire, case, bundle, profile, mode, before, after, order=order)
                    results.append(row)
    return results


def summarize(rows, *, detail=False):
    found = defaultdict(Counter)
    maxima = defaultdict(int)
    for row in rows:
        for policy, scores in row["modes"].items():
            groups = (row["profile"], f'{row["dialect"]}/{row["profile"]}',
                      f'{row["family"]}/{row["profile"]}') if detail else (row["profile"],)
            for group in groups:
                key = f"{group}/{policy}"
                found[key].update({field: value for field, value in scores.items() if type(value) is int})
                found[key].update(cases=1)
                maxima[key] = max(maxima[key], scores["regret"])
    return {name: dict(stats) | {"max_regret": maxima[name]} for name, stats in sorted(found.items())}


def run(bundles=None, modes=MODES, order="impact"):
    if bundles is None:
        bundles = panels()["heldout"]
    with TemporaryDirectory(prefix="financial-choice-suppliers-") as root, ThreadPoolExecutor(max_workers=2) as tasks:
        futures = [tasks.submit(replay_dialect, Path(root) / dialect, dialect,
                                [bundle for bundle in bundles if bundle.dialect == dialect], modes, order)
                   for dialect in DIALECTS]
        traces = [row for pending in futures for row in pending.result()]
    stats = summarize(traces, detail=True)
    return json.loads(json.dumps(stats)), json.loads(json.dumps(traces))


def freeze_panel():
    data = {split: [{"quote": b.quote.body, "original": b.original, "revised": b.revised, "rates": b.rates,
                     "family": b.family, "dialect": b.dialect, "provenance": b.provenance}
                    for b in bundles] for split, bundles in panels().items()}
    billing.save(DATA, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        freeze_panel()
    else:
        summary, traces = run()
        if args.record:
            billing.save(OUT, summary)
            billing.save(TRACES, traces)
        elif billing.load(OUT) != summary or billing.load(TRACES) != traces:
            raise ValueError("The independent supplier replay changed")
        print(json.dumps({k: v for k, v in summary.items() if k.count("/") == 1}))
