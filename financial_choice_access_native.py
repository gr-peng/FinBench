"""Run the scope and tariff factorial in both transactional tool dialects."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_access_experiment import new_licenses
from financial_choice_budget_reference_experiment import compare
from financial_choice_budget_terminal_native import check
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_BRANCH, RETRY_BUDGET_SLACK, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_access_native.json"
TRACES = ROOT / "financial_choice_access_native_traces.json"
MODES = (RETRY_BRANCH, RETRY_BUDGET_SLACK)
OPTIONS = ("current", "discounted", "expanded", "expanded-discounted")


def discount(menu):
    return {role: (fee + 1) // 2 for role, fee in menu.items()}


def variants(episode):
    licenses = new_licenses(episode, set(), episode.rates)
    wide = episode.rates | dict(list(licenses.items())[:3])
    for label, coverage in zip(OPTIONS, (episode.rates, discount(episode.rates), wide, discount(wide)), strict=True):
        revised = replace(episode.phases[-1], coverage=coverage)
        yield replace(episode, name=f"{episode.name}--{label}", phases=(*episode.phases[:-1], revised))


def summary(traces, cases, modes):
    paired = defaultdict(dict)
    for row in traces:
        episode, option = row["episode"].rsplit("--", 1)
        paired[episode][option] = row
        compare(row, row["modes"][RETRY_BRANCH], row["modes"][RETRY_BUDGET_SLACK])
        if RETRY_TERMINAL_PLAN in modes:
            check(cases[row["episode"]], row["modes"][RETRY_BUDGET_SLACK], row["modes"][RETRY_TERMINAL_PLAN])
    groups = defaultdict(Counter)
    interactions = defaultdict(Counter)
    comparisons = tuple(product(modes, OPTIONS))
    for arms in paired.values():
        for mode, environment in comparisons:
            current = arms["current"]["modes"][mode]
            outcome = arms[environment]["modes"][mode]
            if current["chain"][0] != outcome["chain"][0]:
                raise ValueError("A later tariff or permission change affected an earlier signed attempt")
            for group in ("all", arms[environment]["group"]):
                groups[f"{group}/{environment}/{mode}"].update(
                    cases=1, correct=outcome["correct"], total_fee=outcome["total_fee"],
                    gained=outcome["correct"] and not current["correct"], lost=current["correct"] and not outcome["correct"],
                    settled_earlier=outcome["correct"] and len(outcome["chain"]) == 1,
                )
        for mode in modes:
            current, cheap, wide, both = (arms[arm]["modes"][mode]["correct"] for arm in OPTIONS)
            interactions[mode].update(
                cases=1, both_only=not current and not cheap and not wide and both,
                discount_only=not current and cheap and not wide,
                scope_only=not current and not cheap and wide,
                either=not current and cheap and wide,
                joint_loss=current and not both,
            )
    return {"outcomes": dict(groups), "interactions": dict(interactions)}


def run(modes=MODES):
    cases = {case.name: case for root in widened_filing_panel() for case in variants(root)}
    with TemporaryDirectory(prefix="scope-tariff-factorial-") as scratch, ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(dialect_replay, Path(scratch) / dialect, dialect,
                                [case for case in cases.values() if case.bundle.dialect == dialect], modes)
                 for dialect in DIALECTS]
        traces = [row for future in tasks for row in future.result()]
    return json.loads(json.dumps(summary(traces, cases, modes))), json.loads(json.dumps(traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--with-terminal", action="store_true")
    args = parser.parse_args()
    results, traces = run((*MODES, RETRY_TERMINAL_PLAN) if args.with_terminal else MODES)
    output = OUT.with_name("financial_choice_access_native_terminal.json") if args.with_terminal else OUT
    steps = TRACES.with_name("financial_choice_access_native_terminal_traces.json") if args.with_terminal else TRACES
    if args.record:
        billing.save(output, results)
        billing.save(steps, traces)
    elif billing.load(output) != results or billing.load(steps) != traces:
        raise ValueError("The frozen native licensing factorial changed")
    print(json.dumps({"outcomes": {key: item for key, item in results["outcomes"].items() if key.startswith("all/")},
                      "interactions": results["interactions"]}))
