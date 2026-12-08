"""Replay symbolic terminal purchases against the preceding signed stress runs."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_aggregate_stress_native import panel
from financial_choice_bundle_exact_stress_native import TRACES as REFERENCE
from financial_choice_menu_migration_native import check_path
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_MINIMUM, RETRY_MENU_BUNDLE_SYMBOLIC
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_bundle_symbolic_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")


def tail_prefix(step):
    count = len(step.get("aggregate_tail", ()))
    return step["purchases"][:len(step["purchases"]) - count]


def audit(case, reference, actual):
    if reference["correct"] and not actual["correct"]:
        raise ValueError(f"{case.name} lost a previously signed success")
    outcome = deepcopy(actual)
    last = outcome["chain"][-1]
    telemetry = last.pop("bundle_symbolic", {"status": "inherited"})
    if telemetry["status"] != "certified":
        if outcome != reference:
            raise ValueError(f"{case.name} changed the inherited execution")
        return telemetry
    check_path(case, actual)
    if actual["chain"][:-1] != reference["chain"][:-1]:
        raise ValueError(f"{case.name} changed a prior attempt")
    before = reference["chain"][-1]
    if (tail_prefix(before) != tail_prefix(last)
            or before["verification_debits"] != last["verification_debits"]):
        raise ValueError(f"{case.name} changed paid evidence preceding the symbolic plan")
    real_orders = tuple(row[0] for row in last.get("aggregate_tail", ()))
    reference_orders = tuple(row[0] for row in before.get("aggregate_tail", ()))
    if (real_orders != tuple(telemetry["plan"][:len(real_orders)])
            or reference_orders != tuple(telemetry["reference"][:len(reference_orders)])
            or not 0 <= telemetry["protected"] <= telemetry["covered"] <= telemetry["worlds"]):
        raise ValueError(f"{case.name} disagreed with the certified plans")
    catalog = {product: (kind, fee) for product, kind, _, fee in case.phases[-1].catalog}
    paid = last["purchases"][len(tail_prefix(last)):]
    for (product, kind, _, fee, _, status), (name, tariff, *room) in zip(
        paid, last.get("aggregate_tail", ()), strict=True,
    ):
        if product != name or catalog.get(name) != (kind, tariff) or fee != tariff or not 0 < fee <= min(room):
            raise ValueError(f"{case.name} paid an unauthorized symbolic order")
        if status not in ("tail", "tail_permit"):
            raise ValueError(f"{case.name} misplaced a symbolic debit")
    return telemetry


def run(stage=RETRY_MENU_BUNDLE_SYMBOLIC):
    cases = {case.name: case for case in panel() if case.name.endswith("--live")}
    previous = {row["episode"]: row["modes"][RETRY_MENU_BUNDLE_EXACT] for row in billing.load(REFERENCE)}
    with TemporaryDirectory(prefix="symbolic-stress-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [case for case in cases.values() if case.bundle.dialect == dialect],
                            (stage,), response_timeout=45) for dialect in DIALECTS]
        rows = json.loads(json.dumps([row for job in jobs for row in job.result()]))
    if len(rows) != len(cases) or {row["episode"] for row in rows} != cases.keys():
        raise ValueError("Missing or duplicate signed stress episode")
    groups, active = defaultdict(Counter), {}
    for row in rows:
        name = row["episode"]
        old = previous[name]
        current = row["modes"][stage]
        telemetry = audit(cases[name], old, current)
        counters = groups[name.split("--")[1]]
        counters.update({telemetry["status"]: 1})
        counters.update(cases=1, reference=old["correct"], correct=current["correct"],
                        reference_fee=old["total_fee"], fee=current["total_fee"])
        if telemetry["status"] == "certified":
            active[name] = dict(telemetry, reference_correct=old["correct"], correct=current["correct"],
                                reference_fee=old["total_fee"], fee=current["total_fee"])
    return {"catalogues": dict(groups), "active": active}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--minimum", action="store_true")
    args = parser.parse_args()
    stage = RETRY_MENU_BUNDLE_MINIMUM if args.minimum else RETRY_MENU_BUNDLE_SYMBOLIC
    output = OUT.with_name(f"{OUT.stem}_minimum.json") if args.minimum else OUT
    traces = output.with_name(f"{output.stem}_traces.json") if args.minimum else TRACES
    result, rows = run(stage)
    if args.record:
        billing.save(output, result)
        billing.save(traces, rows)
    elif result != billing.load(output) or rows != billing.load(traces):
        raise ValueError("The frozen symbolic signed replay changed")
    print(json.dumps(result["catalogues"]))
