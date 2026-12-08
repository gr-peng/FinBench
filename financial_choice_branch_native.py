"""Execute constrained branch policies at a signed terminal procurement checkpoint."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_branch_policy import BranchOrders
from financial_choice_branch_transfer import RULES
from financial_choice_bundle_symbolic_native import audit
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_native import OUT as FIXED_NATIVE
from financial_choice_route_transfer_native import panel
from financial_choice_route_transfer_panel import Snapshot
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_branch_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")
PREFLIGHT = OUT.with_name(f"{OUT.stem}_witness_design.json")
ARMS = ("structure", "fit_from_traces", "flash_prior", "flash_from_traces")


def terminal_snapshot(case, trace):
    step = trace["chain"][-1]
    if len(trace["chain"]) != 1 or len(step.get("aggregate_tail", ())) != len(step["purchases"]):
        raise ValueError("A witness must be picked using a paid prefix without earlier aggregate orders")
    known = {role for role, _, _ in step["verification_debits"]}
    phase, quote = case.phases[-1], case.bundle.quote
    state = tuple(bit if role in known else UNKNOWN for role, bit in zip(quote.required, phase.after, strict=True))
    prefix = sum(fee for _, _, fee in step["verification_debits"])
    base = sum(fee for _, kind, fee in step["verification_debits"] if kind == "base")
    catalogue = tuple(Product(*item) for item in phase.catalog)
    caps = case.ceiling - prefix, phase.ordinary - base, case.premium
    return Snapshot(case.name, case.group, quote, case.choices, state, phase.coverage, catalogue, caps)


def outcome(planner, state, world, first, remainder):
    visible = list(state)
    expense = 0
    for order in (first, *remainder):
        if order is None or planner.selected(visible) is not None:
            break
        expense += order.fee
        for role in order.roles:
            i = planner.positions[role]
            visible[i] = world[i]
    return planner.selected(visible) is not None, expense


def witness(case, previous):
    snapshot = terminal_snapshot(case, previous)
    planner = compile_snapshot(snapshot)
    _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
    tree = BranchOrders(planner, snapshot.offers, snapshot.caps, snapshot.rates, fixed)
    choice, _ = tree.search()
    if choice is None:
        return None
    fixed_first, *remaining = fixed or (None,)
    better_fee = None
    for world in product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in snapshot.state)):
        second = choice.yes if world[planner.positions[choice.condition]] else choice.no
        old, old_fee = outcome(planner, snapshot.state, world, fixed_first, remaining)
        new, new_fee = outcome(planner, snapshot.state, world, choice.first, (second,))
        if old and not new:
            raise ValueError("An exhaustive contingent choice lost a fixed settlement")
        if new and not old:
            return {"world": world, "kind": "settlement", "fixed_fee": old_fee, "adaptive_fee": new_fee}
        if new and new_fee < old_fee and better_fee is None:
            better_fee = {"world": world, "kind": "fee", "fixed_fee": old_fee, "adaptive_fee": new_fee}
    return better_fee


def panels():
    terminals = {case.name: case for case in panel(terminal_evidence=True)}
    previous = billing.load(FIXED_NATIVE.with_name(f"{FIXED_NATIVE.stem}_terminal_traces.json"))
    old = {row["episode"]: row["modes"][RETRY_MENU_BUNDLE_MINIMUM] for row in previous if row["arm"] == "all"}
    designs = {}
    for case in tuple(terminals.values()):
        design = witness(case, old[case.name])
        if design is not None:
            adjusted = replace(case.phases[-1], after=design["world"])
            new_name = f"{case.name}-witness"
            terminals[new_name] = replace(case, name=new_name, phases=(adjusted,))
            designs[new_name] = design
    return terminals, designs


def branch_audit(case, old, actual, limit, *, contingent=True):
    telemetry = audit(case, old, actual)
    final = actual["chain"][-1]
    if len(final["purchases"]) != len(final.get("aggregate_tail", ())):
        raise ValueError(f"{case.name} purchased deferred evidence before the terminal checkpoint")
    if not contingent:
        return telemetry
    branch = telemetry.get("contingent")
    if branch is None or branch["limit"] != limit:
        raise ValueError(f"{case.name} skipped its registered contingent policy budget")
    if branch["status"] != "certified":
        if final.get("bundle_symbolic", {}).get("contingent", {}).get("policy"):
            raise ValueError("A capacity fallback executed an uncertified policy")
        return telemetry
    if not telemetry["protected"] <= branch["fixed_covered"] <= branch["adaptive_covered"] <= telemetry["worlds"]:
        raise ValueError(f"{case.name} lost coverage under contingent certification")
    if branch["policy"] is not None:
        orders = [row[0] for row in final.get("aggregate_tail", ())]
        rule = branch["policy"]
        if orders:
            phase, quote = case.phases[-1], case.bundle.quote
            allowed = {name: roles for name, _, roles, _ in phase.catalog}
            if orders[0] != rule["first"] or rule["condition"] not in allowed[orders[0]]:
                raise ValueError(f"{case.name} branched before observing its paid fact")
            value = phase.after[quote.required.index(rule["condition"])]
            expected = [rule["first"], rule["yes" if value else "no"]]
            if orders != expected[:len(orders)]:
                raise ValueError(f"{case.name} charged for the wrong contingency")
    return telemetry


def run(*, only_reference=False):
    cases, designs = panels()
    if only_reference:
        weights, rankers = {}, ()
    else:
        weights, rankers = billing.load(RULES), ARMS
    arms = {
        "heuristic": (RETRY_MENU_BUNDLE_EXACT, None),
        "fixed": (RETRY_MENU_BUNDLE_MINIMUM, None),
        "adaptive_all": (RETRY_MENU_BUNDLE_MINIMUM, {"exhaustive": True}),
        **{label: (RETRY_MENU_BUNDLE_MINIMUM, {"limit": 2, "weights": weights[label]}) for label in rankers},
    }
    with TemporaryDirectory(prefix="signed-contingent-transfer-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def in_dialect(dialect):
            rows = []
            selected = [case for case in cases.values() if case.bundle.dialect == dialect]
            for arm, (stage, branch) in arms.items():
                registered = [replace(case, symbolic_branch=branch) for case in selected]
                rows.extend(dict(row, arm=arm) for row in dialect_replay(
                    Path(scratch) / f"{dialect}-{arm}", dialect, registered, (stage,), response_timeout=45,
                ))
            return rows

        rows = json.loads(json.dumps([row for batch in pool.map(in_dialect, DIALECTS) for row in batch]))
    by_arm = {(row["episode"], row["arm"]): next(iter(row["modes"].values())) for row in rows}
    if len(rows) != len(cases) * len(arms) or len(rows) != len(by_arm):
        raise ValueError("Signed contingent panel has missing or duplicate rows")
    totals = defaultdict(lambda: defaultdict(Counter))
    for name, case in cases.items():
        old, fixed = by_arm[name, "heuristic"], by_arm[name, "fixed"]
        for arm in arms:
            current = by_arm[name, arm]
            if arm != "heuristic":
                trace = branch_audit(case, old, current, 2 if arm in rankers else None, contingent=arm != "fixed")
                if arm != "fixed":
                    baseline = fixed["chain"][-1]["bundle_symbolic"]
                    stage = trace["contingent"]
                    if fixed["correct"] and not current["correct"]:
                        raise ValueError(f"{name} lost the signed result of the incumbent fixed policy")
                    if stage["status"] == "certified" and stage["fixed_covered"] != baseline["covered"]:
                        raise ValueError(f"{name} certified against a different fixed policy")
            else:
                trace = {}
            exposure = "diagnostic_witnesses" if name in designs else "population"
            counter = totals[exposure][arm]
            branch = trace.get("contingent", {})
            counter.update(cases=1, correct=current["correct"], fee=current["total_fee"],
                           checked=branch.get("checked", 0), contingent=bool(branch.get("policy")),
                           capacity=branch.get("status") == "capacity")
        if name in designs:
            expected, actual = designs[name], by_arm[name, "adaptive_all"]
            fixed_tail = sum(row[1] for row in fixed["chain"][-1].get("aggregate_tail", ()))
            actual_tail = sum(row[1] for row in actual["chain"][-1].get("aggregate_tail", ()))
            if (fixed_tail, actual_tail) != (expected["fixed_fee"], expected["adaptive_fee"]):
                raise ValueError(f"{name} contradicted signed witness costs")
            if not actual["correct"] or (expected["kind"] == "settlement" and fixed["correct"]):
                raise ValueError(f"{name} contradicted witnessed contingent support")
    return {"summary": totals, "witnesses": designs}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-witnesses", action="store_true")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.prepare_witnesses:
        _, selection = panels()
        save_or_check(PREFLIGHT, selection, True)
        print(json.dumps(Counter(row["kind"] for row in selection.values())))
    else:
        report, traces = run(only_reference=args.reference)
        if json.loads(json.dumps(report["witnesses"])) != billing.load(PREFLIGHT):
            raise ValueError("The preregistered archive of diagnostic worlds changed")
        target = OUT.with_name(f"{OUT.stem}_reference.json") if args.reference else OUT
        trace_file = target.with_name(f"{target.stem}_traces.json")
        save_or_check(target, report, args.record)
        save_or_check(trace_file, traces, args.record)
        print(json.dumps(report["summary"]))
