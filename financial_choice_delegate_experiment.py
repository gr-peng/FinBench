"""Replay paid evidence with fixed, scoped and composable action authorization."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget import BUDGET_CONTROLLERS, DEFERRED_STAGE, HYBRID_STAGE, RELEASE_STAGES
from financial_choice_client import Wire
from financial_choice_delegate import undominated_authority
from financial_choice_demand_experiment import (
    PROFILES,
    covered,
    make_bundles,
    scenarios,
)
from financial_choice_market_experiment import (
    CAPS,
    market_offer,
    menu_for,
    purchase_ledger,
)
from financial_choice_market_experiment import TRACES as MARKET_TRACES
from financial_choice_rpc_experiment import ROOT, effects, register, update
from financial_choice_schedule import SCHEDULES
from financial_choice_supplier import DIALECTS, provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_delegate.json"
TRACES = ROOT / "financial_choice_delegate_traces.json"
SCOPE = ROOT / "financial_choice_delegate_scope.json"
SCOPE_TRACES = ROOT / "financial_choice_delegate_scope_traces.json"
RESUME = ROOT / "financial_choice_delegate_resume.json"
RESUME_TRACES = ROOT / "financial_choice_delegate_resume_traces.json"
POLICIES = ("fixed_aggregate", "free_set", "atomic_skip", "atomic_all", "fixed_summary", "atomic_summary")


def authorized_choices(harness, scheme, quote):
    if scheme.startswith("fixed_"):
        return None
    if scheme == "atomic_skip":
        prior = harness.prepare("recommendation").action
        return tuple(dict.fromkeys((prior, "skip")))
    if scheme in ("atomic_frontier", "atomic_resume", *SCHEDULES, *BUDGET_CONTROLLERS):
        return undominated_authority(quote, quote.actions)
    return quote.actions


def sample(wire, case, bundle, protected, before, after, cap, scheme, *, verification_cap=None):
    menu = menu_for(bundle, protected)
    summary = scheme.endswith("_summary")
    if summary:
        menu = [(name, "summary", subset, price) for name, kind, subset, price in menu if kind == "aggregate"]
    delegation = None
    if not scheme.startswith("fixed_"):
        stage = scheme if scheme in (*SCHEDULES, *BUDGET_CONTROLLERS) else (
            {"free_set": "free_only", "atomic_resume": "resume"}.get(scheme, "atomic")
        )
        delegation = {"actions": bundle.quote.actions, "stage": stage}
    h = register(wire, case, bundle, protected, "demand_prune",
                 procurement={"cap": cap, "allowed": ("summary" if summary else "aggregate",), "rank": "witness"},
                 catalog=menu, delegation=delegation, verification_cap=verification_cap)
    update(h, bundle, (1,) * len(before), before)
    choices = authorized_choices(h, scheme, bundle.quote)
    first = h.prepare("prior", choices=choices)
    if h.submit(first)["state"] != "queued" or h.result("poll", first)["state"] != "queued":
        raise ValueError("The conditional action was not staged")
    offer = market_offer(h, first)
    update(h, bundle, before, after)
    trial = h.result("execute", first, market_offer=offer)
    chain = [trial]
    if trial["state"] == "action_changed" and scheme in ("fixed_aggregate", "fixed_summary", "free_set"):
        second = h.prepare("confirmed-refusal", choices=choices)
        h.submit(second)
        chain.append(h.result("execute", second, market_offer=market_offer(h, second)))
    final = chain[-1]
    actual = effects(wire.root, case)
    ledger = purchase_ledger(wire.root / f"{case}.db")
    stated = [(attempt["attempt"], *entry) for attempt in chain for entry in attempt["purchases"]]
    if ledger != stated or len(actual) != int(final["state"] == "committed"):
        raise ValueError("Signed selection or paid evidence omitted an independent ledger record")
    action = actual.get(final["attempt"])
    if delegation is not None and (action != final["posted_action"] or (action is not None and action not in choices)):
        raise ValueError("The committed alternative is outside the staged selection")
    row_prices = bundle.quote.prices(after)
    loss = 0 if action is None else row_prices[action] - min(row_prices.values())
    bills = sum(row[4] for row in ledger)
    if loss or bills > cap:
        raise ValueError("An option was accepted with positive regret or above the spending cap")
    read = sum(step["fee"] for step in chain)
    groups = [receipt for step in chain for receipt in step.get("summaries", [])]
    result = {
        "initial": first.action, "choices": choices, "effect": action, "status": final["state"], "correct": int(bool(action)),
        "wrong": int(loss > 0), "regret": loss, "withheld": int(action is None), "retries": len(chain) - 1,
        "substituted_in_first": int(len(chain) == 1 and action is not None and action != first.action),
        "buy_fee": bills, "read_fee": read, "total_fee": bills + read, "posted_with_debit": int(bool(action) and bills > 0),
        "paid_no_effect": int(action is None and bills > 0), "summary_cells": sum(len(r["roles"]) for r in groups),
        "summary_groups": len(groups), "ledger": ledger, "staged_count": len(choices) if choices is not None else 1,
    }
    if scheme == "atomic_resume":
        result["resumed_reads"] = sum(step.get("conditional_proof", {}).get("resumed_reads", 0) for step in chain)
    if scheme in SCHEDULES:
        for metric in ("separate_reads", "separate_fee", "supplement_probes", "supplement_holes", "supplement_visits"):
            result[metric] = sum(step.get("conditional_proof", {}).get(metric, 0) for step in chain)
    if verification_cap is not None:
        from contextlib import closing
        from sqlite3 import connect

        path = wire.root / f"{case}.db"
        with closing(connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            debits = db.execute("SELECT attempt,role,kind,fee FROM verification_reads ORDER BY rowid").fetchall()
        actual = [(step["attempt"], *entry) for step in chain for entry in step["verification_debits"]]
        if actual != debits or sum(entry[3] for entry in debits) != read:
            raise ValueError("Signed read debits did not match the independent verification ledger")
        if bills + read > verification_cap:
            raise ValueError("The intent exceeded its registered verification budget")
        result["verification_cap"] = verification_cap
        result["verification_debits"] = debits
        metrics = ("separate_reads", "separate_fee", "supplement_budget_blocks",
                   "market_maximum_reserved", "market_certificate_paths")
        if scheme == DEFERRED_STAGE:
            metrics += ("market_deferred_completions",)
        if scheme in ("budget_branch", HYBRID_STAGE):
            metrics += ("branch_evaluations", "branch_reads", "branch_stops")
        if scheme in RELEASE_STAGES:
            metrics += ("market_released_products", "market_release_visits")
        for metric in metrics:
            result[metric] = sum(step.get("conditional_proof", {}).get(metric, 0) for step in chain)
    return result


def independent(root, dialect, bundles, caps, modes):
    results = []
    public = provision(root)
    with Wire(root, f"bounded-{dialect}", dialect, public) as wire:
        for i, bundle in enumerate(bundles):
            for profile in PROFILES:
                covered_roles = covered(bundle, profile)
                for scenario, (before, after) in scenarios(bundle).items():
                    for cap in caps:
                        control = {}
                        for mode in modes:
                            case = f"{i}-{profile}-{scenario.replace('_', '-')}-{cap}-{mode.replace('_', '-')}"
                            control[mode] = sample(wire, case, bundle, covered_roles, before, after, cap, mode)
                        results.append({"quote": bundle.quote.name, "profile": profile, "scenario": scenario,
                                        "cap": cap, "modes": control})
    return results


def key(row):
    return row["quote"], row["profile"], row["scenario"], row["cap"]


def stats(data):
    result = defaultdict(Counter)
    baseline = {key(row): row["outcomes"]["aggregate"] for row in billing.load(MARKET_TRACES)}
    for row in data:
        prior = baseline[key(row)]
        fixed = row["modes"].get("fixed_aggregate")
        if fixed is not None and (fixed["effect"], fixed["buy_fee"], fixed["total_fee"]) != (
                prior["effect"], prior["purchase_fee"], prior["total_fee"]):
            raise ValueError("The registered fixed-action baseline drifted")
        for mode, outcome in row["modes"].items():
            labels = [str(row["cap"]), f'{row["cap"]}/{row["profile"]}']
            if prior["reissued"] and prior["withheld"]:
                labels.append(f'{row["cap"]}/failed_retry')
            for label in labels:
                result[f"{label}/{mode}"].update(cases=1, **{
                    name: value for name, value in outcome.items() if type(value) is int})
    return {label: dict(total) for label, total in sorted(result.items())}


def run(caps=CAPS, modes=POLICIES):
    bundles = make_bundles()
    with TemporaryDirectory(prefix="bounded-alternative-purchase-") as path, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(independent, Path(path) / dialect, dialect,
                            [entry for entry in bundles if entry.dialect == dialect], caps, modes)
                for dialect in DIALECTS]
        rows = [row for worker in jobs for row in worker.result()]
    return json.loads(json.dumps(stats(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--scope", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        report_file, trace_file, controls = RESUME, RESUME_TRACES, ("atomic_resume",)
    elif args.scope:
        report_file, trace_file, controls = SCOPE, SCOPE_TRACES, ("atomic_frontier",)
    else:
        report_file, trace_file, controls = OUT, TRACES, POLICIES
    report, rows = run(modes=controls)
    if args.record:
        billing.save(report_file, report)
        billing.save(trace_file, rows)
    elif billing.load(report_file) != report or billing.load(trace_file) != rows:
        raise ValueError("The frozen action-delegation replay changed")
    print(json.dumps({key: value for key, value in report.items()
                      if key.count("/") == 1 or "/failed_retry/" in key}))
