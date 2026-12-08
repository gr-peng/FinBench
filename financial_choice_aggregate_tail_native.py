"""Validate late bundle purchases using only the balances the old planner left unused."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_aggregate_migration_native import audit_advance
from financial_choice_aggregate_stress_native import TRACES as INCUMBENT
from financial_choice_aggregate_stress_native import panel
from financial_choice_menu_migration_native import check_path
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_BUNDLE_TAIL
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_tail_native.json"
TRACES = OUT.with_name("financial_choice_aggregate_tail_native_traces.json")


def audit_tail(case, old, updated):
    if old["correct"] and updated != old:
        raise ValueError("The tail market altered an already signed effect")
    earlier, new_earlier = old["chain"][:-1], updated["chain"][:-1]
    if earlier != new_earlier:
        raise ValueError("A tail purchase altered an earlier attempt")
    before, after = old["chain"][-1], updated["chain"][-1]
    tail = after.get("aggregate_tail", ())
    fee_delta = sum(paid for _, paid, *_ in tail)
    fields = ("verification_debits", "aggregate_advance", "aggregate_reused", "reference_purchases")
    if any(before.get(key) != after.get(key) for key in fields):
        raise ValueError("Tail purchases changed the consumed reference path")
    if before["purchases"] != after["purchases"][:len(before["purchases"])]:
        raise ValueError("Reference or advance orders were overwritten")
    phase = case.phases[-1]
    cash = case.ceiling - old["total_fee"]
    premium = case.premium - sum(p[3] for step in old["chain"] for p in step["purchases"])
    ordinary = phase.ordinary - sum(p[3] for p in before["purchases"]) - sum(
        paid for _, kind, paid in before["verification_debits"] if kind == "base"
    )
    catalog = {name: (kind, amount) for name, kind, _, amount in phase.catalog}
    for (name, paid, *rooms), receipt in zip(tail, after["purchases"][len(before["purchases"]):], strict=True):
        if tuple(rooms) != (ordinary, premium, cash) or not 0 < paid <= min(rooms):
            raise ValueError("A tail order exceeded a signed physical balance")
        if catalog[name] != ("aggregate", paid) or receipt[0] != name or receipt[3] != paid:
            raise ValueError("The tail did not buy the invoiced product at the current catalogue terms")
        ordinary -= paid
        premium -= paid
        cash -= paid
    if updated["total_fee"] != old["total_fee"] + fee_delta:
        raise ValueError("Tail invoices did not match their total")
    return len(tail), fee_delta


def run():
    cases = {case.name: case for case in panel() if case.name.endswith("--live")}
    incumbent = {row["episode"]: row["modes"][RETRY_MENU_ADVANCE] for row in billing.load(INCUMBENT)
                 if row["episode"] in cases}
    with TemporaryDirectory(prefix="late-aggregate-native-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [case for case in cases.values() if case.bundle.dialect == dialect],
                            (RETRY_MENU_BUNDLE_TAIL,)) for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    totals = defaultdict(Counter)
    for row in rows:
        name = row["episode"]
        old = incumbent[name]
        updated = row["modes"][RETRY_MENU_BUNDLE_TAIL]
        audit_advance(cases[name], updated)
        check_path(cases[name], updated)
        orders, fee = audit_tail(cases[name], old, updated)
        counts = totals[name.split("--")[1]]
        counts.update(cases=1, reference=old["correct"], correct=updated["correct"], fee=updated["total_fee"],
                      gained=updated["correct"] and not old["correct"], tail_orders=orders, tail_fee=fee)
    return json.loads(json.dumps(dict(totals))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results, rows = run()
    if args.record:
        billing.save(OUT, results)
        billing.save(TRACES, rows)
    elif results != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen late aggregate migration changed")
    print(json.dumps(results))
