"""Test evidence-guided recompilation only after a symbolic capacity failure."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_access_native import variants
from financial_choice_menu_migration_native import TRACES as INCUMBENT
from financial_choice_menu_migration_native import check_path
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_MENU_EARLY, RETRY_MENU_RECOVER
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_menu_recompile_native.json"


def run():
    cases = {case.name: case for root in widened_filing_panel() for case in variants(root)
             if case.name.endswith("--expanded-discounted")}
    old = {row["episode"]: row["modes"][RETRY_MENU_EARLY] for row in billing.load(INCUMBENT)
           if row["episode"] in cases}
    with TemporaryDirectory(prefix="menu-conditioned-resume-") as scratch, ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(dialect_replay, Path(scratch) / dialect, dialect,
                                [case for case in cases.values() if case.bundle.dialect == dialect],
                                (RETRY_MENU_RECOVER,))
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    summary = Counter()
    for row in rows:
        episode = row["episode"]
        previous = old[episode]
        current = row["modes"][RETRY_MENU_RECOVER]
        check_path(cases[episode], current)
        baseline = previous["chain"][-1]
        changed = current["chain"][-1]
        seed = changed.get("menu_seed_reads", [])
        if previous["correct"] and not current["correct"]:
            raise ValueError("Recovery lost a successful existing menu migration")
        if current["chain"][:-1] != previous["chain"][:-1]:
            raise ValueError("Recovery changed a previously signed attempt")
        if not seed and {key: value for key, value in changed.items() if key != "menu_seed_reads"} != baseline:
            raise ValueError("The recovery changed the result without a new seeded observation")
        if seed and baseline.get("terminal_probe") != "capacity":
            raise ValueError("Recompilation was attempted without a capacity failure")
        if baseline["verification_debits"] != changed["verification_debits"][:len(baseline["verification_debits"])]:
            raise ValueError("The recovery touched the previously frozen bill")
        summary.update(cases=1, old=previous["correct"], correct=current["correct"],
                       gained=current["correct"] and not previous["correct"], seeded=bool(seed), seed_reads=len(seed),
                       old_capacity=baseline.get("terminal_probe") == "capacity",
                       capacity=changed.get("terminal_probe") == "capacity",
                       cost=current["total_fee"], extra_cost=current["total_fee"] - previous["total_fee"])
    return json.loads(json.dumps({"summary": dict(summary), "traces": rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif result != billing.load(OUT):
        raise ValueError("The frozen recompilation replay changed")
    print(json.dumps(result["summary"]))
