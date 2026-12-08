"""Verify a terminal certificate planner against the unchanged reference controller."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import panel
from financial_choice_retry import RETRY_BUDGET_SLACK, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_terminal_native.json"
TRACES = ROOT / "financial_choice_budget_terminal_native_traces.json"
MODES = (RETRY_BUDGET_SLACK, RETRY_TERMINAL_PLAN)


def check(case, reference, terminal):
    if len(reference["chain"]) != len(terminal["chain"]):
        raise ValueError("Terminal verification changed the number of reference attempts")
    if reference["correct"] and reference != terminal:
        raise ValueError("Terminal verification changed a prior signed outcome")
    terminal_fee = 0
    for old, new in zip(reference["chain"], terminal["chain"], strict=True):
        extra = [read for read in new["verification_debits"] if read[1] == "terminal"]
        if old["verification_debits"] + extra != new["verification_debits"]:
            raise ValueError("Supplemental terminal reads changed or preceded existing reads")
        phase = next(step for step in case.phases if step.name == new["attempt"])
        rates = next((step.coverage for step in reversed(case.phases[:case.phases.index(phase) + 1])
                      if step.coverage is not None), case.rates)
        if any(rates.get(role) != charge for role, _, charge in extra):
            raise ValueError("The terminal probe used an unlicensed or incorrectly priced read")
        if any(old[key] != new[key] for key in old if key not in ("posted_action", "state", "verification_debits")):
            raise ValueError("A terminal proof altered the reference purchases or verification inputs")
        if (old["state"], old["posted_action"]) != (new["state"], new["posted_action"]) and (
                new.get("terminal_probe") != "permit" or new["state"] != "committed"):
            raise ValueError("The new terminal phase changed the result without a verifiable signed effect")
        terminal_fee += sum(fee for _, _, fee in extra)
    if terminal["total_fee"] != reference["total_fee"] + terminal_fee:
        raise ValueError("Terminal charges do not reconcile with the old paid baseline")
    return terminal_fee


def run():
    cases = {episode.name: episode for episode in panel(with_virtual=True)}
    with TemporaryDirectory(prefix="terminal-signed-certificate-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [episode for episode in cases.values() if episode.bundle.dialect == dialect], MODES)
                for dialect in DIALECTS]
        rows = [row for job in jobs for row in job.result()]
    summary = defaultdict(Counter)
    for row in rows:
        case = cases[row["episode"]]
        old, terminal = (row["modes"][mode] for mode in MODES)
        cost = check(case, old, terminal)
        trial = terminal["chain"][-1].get("terminal_probe")
        for group in ("all", "filing" if case.bundle.provenance else "controlled"):
            summary[group].update(episodes=1, reference_correct=old["correct"], terminal_correct=terminal["correct"],
                                  gained=terminal["correct"] and not old["correct"],
                                  reference_cost=old["total_fee"], terminal_cost=terminal["total_fee"],
                                  incremental_fee=cost, capacity=trial == "capacity", probed=trial is not None)
    return json.loads(json.dumps(dict(summary))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, rows = run()
    if args.record:
        billing.save(OUT, result)
        billing.save(TRACES, rows)
    elif result != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen terminal planner runtime changed")
    print(json.dumps(result))
