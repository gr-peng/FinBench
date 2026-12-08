"""Replay locked evidence procurement on the dense held-out quote panel."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_demand_experiment import (
    PROFILES,
    covered,
    make_bundles,
    scenarios,
)
from financial_choice_rpc_experiment import ROOT, effects, register, update
from financial_choice_supplier import DIALECTS, provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_market.json"
TRACES = ROOT / "financial_choice_market_traces.json"
MENUS = ROOT / "financial_choice_market_menus.json"
PROOF = ROOT / "financial_choice_market_proof.json"
PROOF_TRACES = ROOT / "financial_choice_market_proof_traces.json"
MATCHED = ROOT / "financial_choice_market_matched.json"
MATCHED_TRACES = ROOT / "financial_choice_market_matched_traces.json"
CAPS = (6, 15)
POLICIES = {
    "free": ((), "scope"),
    "single": (("single",), "witness"),
    "batch": (("batch",), "witness"),
    "aggregate": (("aggregate",), "witness"),
    "mixed_scope": (("single", "batch", "aggregate"), "scope"),
    "mixed_witness": (("single", "batch", "aggregate"), "witness"),
}
PROOF_POLICY = ("mixed_proof",)
MATCHED_POLICY = ("matched_raw",)


def menu_for(bundle, protected):
    missing = [role for role in bundle.quote.required if role not in protected]
    index = {role: i for i, role in enumerate(bundle.quote.required)}
    influence = {role: sum(tier.weights[index[role]] + int(role in tier.mandatory) * tier.floor
                           for alternative in bundle.quote.choices for tier in alternative.tiers)
                 for role in missing}
    grouped = sorted(missing, key=lambda role: (-influence[role], role))
    rates = {role: (bundle.rates[role] + 1) // 2 for role in missing}
    products = [(f"read-{i}", "single", (role,), rates[role]) for i, role in enumerate(missing)]
    for i in range(0, len(grouped), 4):
        roles = tuple(grouped[i:i + 4])
        quote = 1 + (sum(rates[role] for role in roles) * 3 + 4) // 5
        products.append((f"group-{i}", "batch", roles, quote))
        products.append((f"decision-{i}", "aggregate", roles, max(1, quote - 1)))
    if missing:
        products.append(("decision-all", "aggregate", tuple(missing), 7 + (len(missing) + 3) // 4))
    return products


def market_offer(harness, prepared):
    response = harness.scoped("market_offer", attempt=prepared.attempt)
    envelope = response["offer"]
    # The outer RPC signature is checked by Harness. Match the economic offer
    # to the exact staged attempt before the worker checks its live price lease.
    if response["attempt"] != prepared.attempt or envelope[0][3:5] != [prepared.attempt, prepared.digest]:
        raise ValueError("The premium quote and staged job disagree")
    return envelope


def purchase_ledger(db_path):
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
        return db.execute("SELECT attempt,product,kind,catalog,fee,reads,result FROM evidence_spend ORDER BY rowid").fetchall()


def sample(wire, case, bundle, protected, before, after, cap, scheme):
    menu = menu_for(bundle, protected)
    if scheme == "mixed_proof":
        allowed, rank = ("single", "batch", "aggregate"), "proof"
    elif scheme == "matched_raw":
        allowed, rank = ("batch",), "witness"
        menu = [(name, "batch", rows, fee) for name, kind, rows, fee in menu if kind == "aggregate"]
    else:
        allowed, rank = POLICIES[scheme]
    h = register(wire, case, bundle, protected, "demand_prune", procurement={
        "cap": cap, "allowed": allowed, "rank": rank,
    }, catalog=menu)
    update(h, bundle, (1,) * len(before), before)
    job = h.prepare("prior")
    if h.submit(job)["state"] != "queued" or h.result("poll", job)["state"] != "queued":
        raise ValueError("Expected an outstanding action")
    offer = market_offer(h, job)
    update(h, bundle, before, after)
    first = h.result("execute", job, market_offer=offer)
    chain = [first]
    if first["state"] == "action_changed":
        followup = h.prepare("confirmed-refusal")
        h.submit(followup)
        chain.append(h.result("execute", followup, market_offer=market_offer(h, followup)))
    end = chain[-1]
    ledger = effects(wire.root, case)
    stored = purchase_ledger(wire.root / f"{case}.db")
    seen = [(stage["attempt"], *row) for stage in chain for row in stage["purchases"]]
    if stored != seen:
        raise ValueError("Signed expenditure is inconsistent with the independent paid ledger")
    if (len(ledger) != int(end["state"] == "committed")
            or (ledger and ledger.get(end["attempt"]) != end["action"])):
        raise ValueError("The signed terminal response disagrees with the posted effect")
    action = ledger.get(end["attempt"])
    prices = bundle.quote.prices(after)
    regret = 0 if action is None else prices[action] - min(prices.values())
    fees = sum(c[4] for c in stored)
    if fees > cap or regret or any(row[2] not in allowed for row in stored):
        raise ValueError("Purchased evidence violated a price, scope or spending constraint")
    rows = sum(row[5] for row in stored)
    raw = sum(row[5] for row in stored if row[2] != "aggregate")
    signed = sum(row[5] for row in stored if row[2] == "aggregate")
    result = {"effect": action, "status": end["state"], "correct": int(action is not None), "wrong": int(regret > 0),
            "checking_fee": sum(stage["fee"] for stage in chain), "purchase_fee": fees,
            "total_fee": fees + sum(stage["fee"] for stage in chain), "checks": sum(stage["checks"] for stage in chain),
            "reissued": len(chain) - 1, "purchased_checks": rows, "raw_purchased": raw, "aggregate_checks": signed,
            "orders": len(stored), "bought": int(bool(stored)), "withheld": int(action is None), "invoices": stored}
    if rank == "proof":
        result["certified_opaque"] = sum(stage.get("conditional_proof", {}).get("market_certified_opaque", 0)
                                         for stage in chain)
    return result


def schema_run(root, dialect, data, caps, policies):
    public = provision(root)
    output = []
    with Wire(root, f"premium-{dialect}", dialect, public) as wire:
        for index, bundle in enumerate(data):
            for profile in PROFILES:
                protected = covered(bundle, profile)
                for scenario, (before, after) in scenarios(bundle).items():
                    for cap in caps:
                        run = {}
                        for choice in policies:
                            case = f"{index}-{profile}-{scenario.replace('_', '-')}-{cap}-{choice.replace('_', '-')}"
                            run[choice] = sample(wire, case, bundle, protected, before, after, cap, choice)
                        output.append({"quote": bundle.quote.name, "width": len(bundle.quote.required),
                                       "profile": profile, "family": bundle.family, "scenario": scenario, "cap": cap,
                                       "outcomes": run})
    return output


def statistics(data):
    result = defaultdict(Counter)
    for row in data:
        for method, values in row["outcomes"].items():
            for group in (f'{row["cap"]}', f'{row["cap"]}/{row["width"]}', f'{row["cap"]}/{row["profile"]}'):
                key = f"{group}/{method}"
                result[key].update({name: value for name, value in values.items() if type(value) is int})
                result[key].update(cases=1)
    for row in data:
        initial = row["outcomes"].get("free")
        if initial is None or initial["correct"]:
            continue
        for method, values in row["outcomes"].items():
            result[f'{row["cap"]}/initially-withheld/{method}'].update(
                cases=1, recovered=values["correct"], purchase_fee=values["purchase_fee"], orders=values["orders"])
    return {key: dict(c) for key, c in sorted(result.items())}


def run(caps=CAPS, policies=tuple(POLICIES)):
    source = make_bundles()
    with TemporaryDirectory(prefix="quoted-evidence-market-") as tmp, ThreadPoolExecutor(max_workers=2) as workers:
        active = [workers.submit(schema_run, Path(tmp) / dialect, dialect,
                                 [bundle for bundle in source if bundle.dialect == dialect], caps, policies)
                  for dialect in DIALECTS]
        data = [row for future in active for row in future.result()]
    return json.loads(json.dumps(statistics(data))), json.loads(json.dumps(data))


def menus():
    return {bundle.quote.name: {profile: menu_for(bundle, covered(bundle, profile)) for profile in PROFILES}
            for bundle in make_bundles()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(MENUS, menus())
    else:
        if args.proof:
            policies, out, traces = PROOF_POLICY, PROOF, PROOF_TRACES
        elif args.matched:
            policies, out, traces = MATCHED_POLICY, MATCHED, MATCHED_TRACES
        else:
            policies, out, traces = tuple(POLICIES), OUT, TRACES
        report, rows = run(policies=policies)
        if args.record:
            billing.save(out, report)
            billing.save(traces, rows)
        elif billing.load(out) != report or billing.load(traces) != rows:
            raise ValueError("The signed evidence procurement trajectories changed")
        print(json.dumps({key: row for key, row in report.items() if key.count("/") == 1}))
