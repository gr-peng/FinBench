"""Paired replay of evidence schedules with an unchanged paid control path."""

import argparse
import json
from collections import Counter, defaultdict

from financial_choice_delegate_experiment import RESUME_TRACES, SCOPE_TRACES, key, run
from financial_choice_rpc_experiment import ROOT
from financial_choice_schedule import SCHEDULES
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_schedule.json"
TRACES = ROOT / "financial_choice_schedule_traces.json"


def reconcile(rows):
    fixed = {key(row): row["modes"]["atomic_frontier"] for row in billing.load(SCOPE_TRACES)}
    early = {key(row): row["modes"]["atomic_resume"] for row in billing.load(RESUME_TRACES)}
    totals = defaultdict(Counter)
    conflicts = []
    for row in rows:
        prior = fixed[key(row)]
        eager = early[key(row)]
        old_orders = [entry[1] for entry in prior["ledger"]]
        old_debits = [entry[:-1] for entry in prior["ledger"]]
        for mode, value in row["modes"].items():
            actual_orders = [entry[1] for entry in value["ledger"]]
            debits = [entry[:-1] for entry in value["ledger"]]
            if debits != old_debits[:len(debits)] or (not value["correct"] and len(debits) != len(old_debits)):
                raise ValueError("The supplemental proof changed the baseline paid-evidence prefix")
            if value["staged_count"] != prior["staged_count"] or value["choices"] != prior["choices"]:
                raise ValueError("A read schedule altered the pre-authorized roster")
            if value["buy_fee"] > prior["buy_fee"]:
                raise ValueError("The supplemental schedule incurred an extra premium purchase")
            if prior["correct"] and not value["correct"]:
                raise ValueError("The original proof reached a result that the protected schedule lost")
            if prior["correct"] and not eager["correct"]:
                conflicts.append({"location": key(row), "baseline": prior["effect"], "resume": eager["effect"],
                                  "variant": mode, "selected": value["effect"], "old_orders": old_orders,
                                  "resume_orders": [x[1] for x in eager["ledger"]], "new_orders": actual_orders})
            for label in (f'{row["cap"]}/{mode}', f'{row["cap"]}/{row["profile"]}/{mode}'):
                totals[label].update(cases=1, gained=int(value["correct"] and not prior["correct"]),
                                     retained=int(value["correct"] and prior["correct"]),
                                     lost=int(prior["correct"] and not value["correct"]),
                                     baseline_fee=prior["total_fee"], baseline_premium=prior["buy_fee"],
                                     **{name: count for name, count in value.items() if type(count) is int})
    if len(rows) != len(fixed) or len(early) != len(fixed):
        raise ValueError("The schedule panel does not match both existing controls")
    return {"results": {label: dict(count) for label, count in sorted(totals.items())},
            "previously_lost": conflicts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    _, rows = run(modes=SCHEDULES)
    summary = json.loads(json.dumps(reconcile(rows)))
    if args.record:
        billing.save(OUT, summary)
        billing.save(TRACES, rows)
    elif billing.load(OUT) != summary or billing.load(TRACES) != rows:
        raise ValueError("The paid schedules have changed from the pinned results")
    print(json.dumps({key: count for key, count in summary["results"].items() if key.count("/") == 1}))
