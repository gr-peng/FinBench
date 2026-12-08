"""Check the width guard and pointwise retention on the three SEC stress catalogues."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_aggregate_migration_native import audit_advance
from financial_choice_aggregate_stress_native import panel
from financial_choice_aggregate_tail_native import TRACES as REFERENCE
from financial_choice_menu_migration_native import check_path
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_TAIL
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_bundle_exact_stress_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")


def run():
    cases = {case.name: case for case in panel() if case.name.endswith("--live")}
    incumbent = {row["episode"]: row["modes"][RETRY_MENU_BUNDLE_TAIL] for row in billing.load(REFERENCE)}
    with TemporaryDirectory(prefix="exact-stress-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [case for case in cases.values() if case.bundle.dialect == dialect],
                            (RETRY_MENU_BUNDLE_EXACT,)) for dialect in DIALECTS]
        rows = json.loads(json.dumps([row for job in tasks for row in job.result()]))
    if {row["episode"] for row in rows} != cases.keys() or len(rows) != len(cases):
        raise ValueError("Missing or duplicate stress episode")
    totals = defaultdict(Counter)
    active = {}
    for row in rows:
        name = row["episode"]
        old = incumbent[name]
        exact = row["modes"][RETRY_MENU_BUNDLE_EXACT]
        last = exact["chain"][-1]
        worlds = last.get("exact_bundle_worlds", 0)
        if old["correct"] and not exact["correct"]:
            raise ValueError(f"{name} lost an incumbent effect")
        if exact["chain"][:-1] != old["chain"][:-1]:
            raise ValueError(f"{name} changed an earlier attempt")
        if worlds:
            audit_advance(cases[name], exact)
            phase = cases[name].phases[-1]
            catalog = {product: (kind, fee) for product, kind, _, fee in phase.catalog}
            if any(catalog.get(product) != (kind, fee)
                   for product, kind, _, fee, _, status in last["purchases"] if status == "exact"):
                raise ValueError(f"{name} used non-current catalogue terms")
            if last.get("exact_bundle_checkpoint") == "before_tail":
                before = old["chain"][-1]
                n_old_tail = len(before.get("aggregate_tail", ()))
                consumed = before["purchases"][:len(before["purchases"]) - n_old_tail]
                reads = before["verification_debits"]
                if last["purchases"][:len(consumed)] != consumed or last["verification_debits"][:len(reads)] != reads:
                    raise ValueError(f"{name} changed charges paid before the exact tail checkpoint")
                check_path(cases[name], old)
            else:
                check_path(cases[name], exact)
            active[name] = {key.removeprefix("exact_bundle_"): value for key, value in last.items()
                            if key.startswith("exact_bundle_")}
            active[name].update(width=len(cases[name].bundle.quote.required), correct=exact["correct"],
                                reference=old["correct"], fee=exact["total_fee"], reference_fee=old["total_fee"])
        elif exact != old:
            raise ValueError(f"{name} changed the fallback execution")
        totals[name.split("--")[1]].update(cases=1, exact=exact["correct"], reference=old["correct"],
                                           opted_in=bool(worlds), exact_fee=exact["total_fee"],
                                           reference_fee=old["total_fee"])
    return {"catalogues": dict(totals), "active": active}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, rows = run()
    if args.record:
        billing.save(OUT, result)
        billing.save(TRACES, rows)
    elif result != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen exact stress replay changed")
    print(json.dumps(result))
