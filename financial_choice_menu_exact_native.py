"""Deploy a finite, pointwise-preserving policy on every compatible small world."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_menu_early_model import tasks
from financial_choice_menu_migration_native import check_path
from financial_choice_retry import RETRY_MENU_EARLY, RETRY_MENU_EXACT, RETRY_MENU_TAIL
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_menu_exact_native.json"
TRACES = OUT.with_name("financial_choice_menu_exact_native_traces.json")
MENUS = (RETRY_MENU_TAIL, RETRY_MENU_EARLY, RETRY_MENU_EXACT)


def panel():
    for template, (_, (quote, menu, before, room)) in enumerate(tasks()):
        dialect = tuple(DIALECTS)[template % len(DIALECTS)]
        for i, truth in enumerate(product((0, 1), repeat=len(before))):
            phase = Phase("settle", 0, (), (1,) * len(before), truth, coverage=menu.live)
            episode = Episode(f"finite-{template}-{i}--live", bundle_for(quote, dialect), "finite",
                              menu.reference, quote.actions, 0, room, (phase,))
            yield episode
            yield replace(episode, name=f"finite-{template}-{i}--current", phases=(replace(phase, coverage=menu.reference),))


def run():
    cases = {case.name: case for case in panel()}
    with TemporaryDirectory(prefix="menu-exact-native-") as scratch, ThreadPoolExecutor(max_workers=4) as workers:
        batches = []
        for runtime in DIALECTS:
            for arm, modes in (("current", (RETRY_MENU_TAIL,)), ("live", MENUS)):
                selected = [case for case in cases.values()
                            if case.bundle.dialect == runtime and case.name.endswith(f"--{arm}")]
                batches.append(workers.submit(dialect_replay, Path(scratch) / f"{runtime}-{arm}", runtime, selected, modes))
        rows = [row for task in batches for row in task.result()]
    paired = defaultdict(dict)
    for row in rows:
        name, arm = row["episode"].rsplit("--", 1)
        for mode, run in row["modes"].items():
            check_path(cases[row["episode"]], run)
            paired[name][f"{arm}/{mode}"] = run
    summary, protected = defaultdict(Counter), defaultdict(Counter)
    for name, arms in paired.items():
        template, _ = name.rsplit("-", 1)
        old = arms[f"current/{RETRY_MENU_TAIL}"]["correct"]
        for arm, run in arms.items():
            if old and not run["correct"]:
                raise ValueError("A finite live policy lost an incumbent settlement")
            summary[arm].update(cases=1, correct=run["correct"], total_fee=run["total_fee"],
                                gained=run["correct"] and not old)
        exact = arms[f"live/{RETRY_MENU_EXACT}"]["chain"][-1]
        if ("menu_exact_worlds" not in exact or exact["menu_exact_worlds"] != 32):
            raise ValueError("The finite layout did not execute the protected adaptive tree")
        protected[template].update(worlds=1, incumbent=old)
        protected[template]["declared"] = exact["menu_exact_protected"]
    if any(row["incumbent"] != row["declared"] for row in protected.values()):
        raise ValueError("The exact planner protected a different incumbent success set size")
    return json.loads(json.dumps(dict(summary))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results, rows = run()
    if args.record:
        billing.save(OUT, results)
        billing.save(TRACES, rows)
    elif results != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen finite native menu policy changed")
    print(json.dumps(results))
