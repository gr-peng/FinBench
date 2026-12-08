"""Replay supplier changes, historical abstention, and authorized restoration."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_branch_native import ARMS, TRACES as BEFORE, terminal_snapshot
from financial_choice_catalog_migration import historical_support, migrate
from financial_choice_catalog_shocks import SHOCKS, change, minimum_top_up, republish, selected_offer
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_shocks_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")
ARMS_AFTER = ("unguarded", "guarded", "republished", "top_up")


def read_policy(result):
    trace = result["chain"][-1]["bundle_symbolic"]
    contingent = trace.get("contingent", {}).get("policy")
    return contingent if contingent is not None else {"fixed": trace["plan"]}


def design(*, diagnostics=False):
    quotes = {case.name: case for case in panel(terminal_evidence=True)}
    past = {(row["episode"], row["arm"]): row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
            for row in billing.load(BEFORE) if row["episode"] in quotes and row["arm"] != "heuristic"}
    for name, original in quotes.items():
        before = [past[name, arm] for arm in ("fixed", *ARMS)]
        full = past[name, "adaptive_all"]
        snapshot = terminal_snapshot(original, full)
        planner = compile_snapshot(snapshot)
        policies = [read_policy(row) for row in before]
        prefix = [r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN]
        history = {"cap": min(snapshot.caps), "prefix": prefix, "policies": policies}
        required = historical_support(planner, snapshot.offers, policies, history["cap"], prefix)
        truth = original.phases[0].after
        historically_correct = any(row["correct"] for row in before)
        if planner.diagram.value(required, truth) != historically_correct:
            raise ValueError(f"{name} reconstructed different old outcomes than their signed receipts")
        target = selected_offer(read_policy(full), snapshot.offers)
        for shape in SHOCKS:
            menu = change(snapshot, target, shape)
            base = replace(original, name=f"{name}-{shape.replace('_', '-')}", initial_catalogue=original.phases[0].catalog)
            active = replace(base.phases[0], catalog=tuple(p.body for p in menu))
            options = {"unguarded": replace(base, phases=(active,), symbolic_branch={"exhaustive": True})}
            sealed = {**history, "diagnose": True} if diagnostics else history
            guarded = replace(base, phases=(active,), catalogue_history=sealed)
            options["guarded"] = guarded
            amended = replace(active, catalog=tuple(p.body for p in republish(snapshot.offers, menu)))
            options["republished"] = replace(guarded, phases=(amended,))
            _, exact, _ = migrate(planner, menu, snapshot.caps, snapshot.rates, required)
            delta = None
            if exact is None:
                delta, upgrade = minimum_top_up(planner, snapshot, menu, required)
                if upgrade is not None:
                    raised = replace(active, ordinary=active.ordinary + delta)
                    options["top_up"] = replace(guarded, phases=(raised,), premium=guarded.premium + delta)
            outcome = {
                "protected": planner.count(required), "old_success": historically_correct,
                "expected_feasible": exact is not None, "top_up": delta, "affected_offer": target,
            }
            if diagnostics and exact is None:
                observable = planner.support(frozenset(role for product in menu for role in product.roles))
                missing = planner.count(planner.diagram.intersect(required, planner.diagram.negate(observable)))
                outcome["diagnosis"] = {
                    "barrier": "evidence" if missing else "budget" if delta is not None else "policy_class",
                    "additional_limit": delta, "missing_worlds": missing,
                }
            yield base.name, shape, options, outcome


def run(*, diagnostics=False):
    requests = {}
    expected = {}
    arms = ("guarded",) if diagnostics else ARMS_AFTER
    for name, shape, cases, outcome in design(diagnostics=diagnostics):
        expected[name] = shape, outcome
        requests.update({(name, arm): case for arm, case in cases.items() if arm in arms})
    with TemporaryDirectory(prefix="signed-market-migration-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def in_dialect(dialect):
            rows = []
            for arm in arms:
                cases = [case for (_, label), case in requests.items() if label == arm and case.bundle.dialect == dialect]
                rows.extend(dict(row, arm=arm) for row in dialect_replay(
                    Path(scratch) / f"{dialect}-{arm}", dialect, cases,
                    (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45,
                ))
            return rows

        rows = json.loads(json.dumps([row for batch in pool.map(in_dialect, DIALECTS) for row in batch]))
    if {(r["episode"], r["arm"]) for r in rows} != requests.keys() or len(rows) != len(requests):
        raise ValueError("Signed migration panel has incomplete coverage")
    totals, detail = defaultdict(lambda: defaultdict(Counter)), defaultdict(dict)
    for row in rows:
        name, arm = row["episode"], row["arm"]
        shape, oracle = expected[name]
        outcome = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        last = outcome["chain"][-1]
        telemetry = last.get("bundle_symbolic", {})
        status = telemetry.get("migration", {}).get("status", "no_commitment")
        terms = {p[0]: p[-1] for p in requests[name, arm].phases[0].catalog}
        if any(lease != 1 or terms.get(product) != fee for product, _, lease, fee, _, _ in last["purchases"]):
            raise ValueError(f"{name} consumed evidence from a revoked or repriced catalogue")
        if arm != "unguarded":
            expected_status = "infeasible" if (arm == "guarded" and not oracle["expected_feasible"]) else "certified"
            if status != expected_status or (status == "infeasible" and (outcome["correct"] or last["purchases"])):
                raise ValueError(f"{name} disagreed with the migration oracle for {arm}")
            paid_proof = telemetry["migration"].get("protected") if status == "infeasible" else telemetry["protected"]
            if paid_proof != oracle["protected"]:
                raise ValueError(f"{name} compared against the wrong historical success set")
            if status == "certified" and oracle["old_success"] and not outcome["correct"]:
                raise ValueError(f"{name} registered a migration that lost an old signed success")
        if diagnostics and status == "infeasible":
            proposed = telemetry["migration"].get("diagnosis", {})
            if any(proposed.get(key) != value for key, value in oracle["diagnosis"].items()):
                raise ValueError(f"{name} signed a different repair diagnosis than the offline reference")
        counts = totals[shape][arm]
        counts.update(cases=1, old=oracle["old_success"], correct=outcome["correct"], fee=outcome["total_fee"],
                      old_lost=oracle["old_success"] and not outcome["correct"], blocked=status == "infeasible",
                      paid_orders=len(last["purchases"]))
        if diagnostics and status == "infeasible":
            counts[oracle["diagnosis"]["barrier"]] += 1
        detail[name][arm] = {"status": status, "correct": outcome["correct"], "fee": outcome["total_fee"], **oracle}
    return {"summary": totals, "layouts": detail}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    result, traces = run(diagnostics=args.diagnose)
    output = OUT.with_name(f"{OUT.stem}_diagnostics.json") if args.diagnose else OUT
    trace_file = output.with_name(f"{output.stem}_traces.json") if args.diagnose else TRACES
    save_or_check(output, result, args.record)
    save_or_check(trace_file, traces, args.record)
    print(json.dumps(result["summary"]))
