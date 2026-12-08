"""Hold the signed quote fixed while thinning evidence bundles or increasing their prices."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_access_native import variants
from financial_choice_aggregate_migration_native import audit_advance, retain
from financial_choice_menu_migration_native import check_path
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_RECOVER, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_stress_native.json"
TRACES = OUT.with_name("financial_choice_aggregate_stress_native_traces.json")
SHAPES = ("unbundled", "thin-witness", "premium-surge")


def modify(catalog, shape, salt):
    terms = []
    for name, kind, roles, price in catalog:
        if name != "decision-all":
            terms.append((name, kind, roles, price))
            continue
        if shape == "unbundled":
            continue
        if shape == "thin-witness":
            rotation = salt % len(roles)
            roles = (*roles[rotation:], *roles[:rotation])[:(len(roles) + 1) // 2]
        if shape == "premium-surge":
            price *= 2
        terms.append((name, kind, roles, price))
    return tuple(terms)


def panel():
    for root in widened_filing_panel():
        upgraded = next(c for c in variants(root) if c.name.endswith("--expanded-discounted"))
        salt = int(root.name.split("-")[1])
        for shape in SHAPES:
            catalog = modify(root.phases[-1].catalog, shape, salt)
            rank = "witness" if shape == "thin-witness" else root.rank
            for arm, original in (("current", root), ("live", upgraded)):
                finish = replace(original.phases[-1], catalog=catalog)
                yield replace(original, name=f"{root.name}--{shape}--{arm}", rank=rank,
                              phases=(*original.phases[:-1], finish))


def run():
    cases = {case.name: case for case in panel()}
    with TemporaryDirectory(prefix="aggregate-catalogue-stress-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = []
        for dialect in DIALECTS:
            for arm, modes in (("current", (RETRY_TERMINAL_PLAN,)),
                               ("live", (RETRY_TERMINAL_PLAN, RETRY_MENU_RECOVER, RETRY_MENU_ADVANCE))):
                selected = [case for case in cases.values()
                            if case.bundle.dialect == dialect and case.name.endswith(f"--{arm}")]
                tasks.append(pool.submit(dialect_replay, Path(scratch) / f"{dialect}-{arm}", dialect, selected, modes))
        rows = [row for task in tasks for row in task.result()]
    paired = defaultdict(dict)
    for row in rows:
        episode, shape, arm = row["episode"].split("--")
        paired[(episode, shape)][arm] = row
    totals = defaultdict(Counter)
    for (_, shape), pair in paired.items():
        source = pair["current"]["modes"][RETRY_TERMINAL_PLAN]
        normal = pair["live"]["modes"][RETRY_MENU_RECOVER]
        for mode, outcome in pair["live"]["modes"].items():
            if mode == RETRY_MENU_ADVANCE:
                case = cases[pair["live"]["episode"]]
                check_path(case, outcome)
                audit_advance(case, outcome)
                retain(source, outcome)
            last = outcome["chain"][-1]
            counts = totals[f"{shape}/{mode}"]
            counts.update(cases=1, reference=source["correct"], correct=outcome["correct"], fee=outcome["total_fee"],
                          baseline_lost=source["correct"] and not outcome["correct"],
                          latest_lost=normal["correct"] and not outcome["correct"],
                          latest_gained=outcome["correct"] and not normal["correct"],
                          advances=bool(last.get("aggregate_advance")), preempted=bool(last.get("aggregate_preempted")),
                          reused=len(last.get("aggregate_reused", ())))
    return json.loads(json.dumps(dict(totals))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, rows = run()
    if args.record:
        billing.save(OUT, result)
        billing.save(TRACES, rows)
    elif result != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen stress replay changed")
    print(json.dumps(result))
