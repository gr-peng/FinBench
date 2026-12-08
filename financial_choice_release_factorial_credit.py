"""Isolate the value of replenishing coverage credit on the matched release tape."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    LENGTH, OUT as PRIMARY, TRANSFER, TRANSFER_TASKS, WINDOW, fixtures, hindsight, transfer_fixtures,
)
from financial_choice_release_factorial_serve import play_plan
from financial_choice_release_frontier import encode
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_credit.json"
TRANSFER_OUT = ROOT / "financial_choice_release_factorial_transfer_credit.json"
DISCLOSURE_OUT = ROOT / "financial_choice_release_factorial_transfer_disclosure_credit.json"
NATIVE_OUT = ROOT / "financial_choice_release_factorial_transfer_credit_native.json"
SIGNED_DISCLOSURE = ROOT / "financial_choice_release_factorial_transfer_reveal_native.json"
MODES = {"frozen": frozenset(), "during-sale": frozenset(WINDOW),
         "after-sale": frozenset(range(len(WINDOW), LENGTH))}
ORDER = ("no-audit", "shared")


def evaluate(cases, report, *, include_own=False):
    results, totals = [], defaultdict(Counter)
    for row in report["rows"]:
        if row["layout"] not in cases:
            continue
        live = row["hindsight"]
        limits = {mode: hindsight(cases[row["layout"]], row, row["entry_credit"], ORDER, credited_turns=turns)
                  for mode, turns in MODES.items()}
        if include_own:
            limits["own-only"] = hindsight(cases[row["layout"]], row, row["entry_credit"], ORDER, paired_credit=False)
        limits["live"] = live
        for arm in ORDER:
            frozen, ceiling = limits["frozen"][arm]["net"], live[arm]["net"]
            if any(not frozen <= bounds[arm]["net"] <= ceiling for bounds in limits.values()):
                raise ValueError("Making valid coverage feedback available worsened the exact optimum")
        record = {k: row[k] for k in ("layout", "id", "depth", "family", "reuse", "fee", "entry_credit")}
        results.append(record | {"bounds": limits})
        for mode, bounds in limits.items():
            gain = bounds["shared"]["net"] - bounds["no-audit"]["net"]
            if gain < 0:
                raise ValueError("A policy with optional purchases cannot lose to the same no-purchase oracle")
            key = f"depth-{row['depth']}/{row['family']}/{mode}"
            totals[key].update(rows=1, gain=gain, profitable=gain > 0,
                               no_purchase=bounds["no-audit"]["net"], optional_purchase=bounds["shared"]["net"])
    return {"manifest": report["manifest"], "rows": results, "summary": totals, "scopes": len(results)}


def native_witness(cases, report):
    prior = billing.load(SIGNED_DISCLOSURE)
    public = billing.load(TRANSFER_TASKS)
    if prior["manifest"] != report["manifest"]:
        raise ValueError("The signed witness belongs to a different transfer manifest")
    row = next(row for row in report["rows"] if row["id"] == prior["id"])
    task = next(entry for entry in public["tasks"] if entry["id"] == row["id"])
    case = cases[row["layout"]]
    plans = {label: hindsight(case, row, row["entry_credit"], ("shared",), credited_turns=turns, return_plan=True)["shared"]
             for label, turns in (("live", None), ("frozen", frozenset()))}

    def signed(root, dialect):
        records = {}
        for label, solution in plans.items():
            directory = root / f"{dialect}-{label}"
            public_key = provision(directory)
            with Wire(directory, f"credit-{dialect}-{label}", dialect, public_key, response_timeout=60) as wire:
                result, events = play_plan(case, row, task, public["interface"], solution["plan"], wire=wire)
            if (result["net"], result["audited"], result["prefix_breach"]) != (solution["net"], solution["audited"], 0):
                raise ValueError("Signed settlement escaped the exact coverage and fee plan")
            credits = [(event["round"], event["type"], event["coverage_credit"])
                       for event in events if event["type"] in ("turn", "settlement")]
            records[label] = {"plan": solution["plan"], "coverage": credits, "result": result}
        return records

    with TemporaryDirectory(prefix="release-credit-") as directory, ThreadPoolExecutor(max_workers=len(DIALECTS)) as pool:
        jobs = [pool.submit(signed, Path(directory), dialect) for dialect in DIALECTS]
        outcomes = [job.result() for job in jobs]
    if any(record != outcomes[0] for record in outcomes[1:]):
        raise ValueError("Signed adapters disagreed on the coverage path")
    return {"manifest": report["manifest"], "id": row["id"], "case": prior["definition"],
            "entry_credit": row["entry_credit"], "dialects": list(DIALECTS), "confirmed": outcomes[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--disclosures", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if (args.disclosures or args.native) and not args.transfer:
        parser.error("--disclosures and --native require --transfer")
    cases = transfer_fixtures() if args.transfer else fixtures()
    if args.disclosures:
        cases = {name: case for name, case in cases.items() if case.case.group.startswith("filing-")}
    source = billing.load(TRANSFER if args.transfer else PRIMARY)
    if args.native:
        witness = native_witness(cases, source)
        save_or_check(NATIVE_OUT, witness, args.record)
        print(encode(witness))
        raise SystemExit(0)
    report = evaluate(cases, source, include_own=args.transfer and not args.disclosures)
    output = DISCLOSURE_OUT if args.disclosures else TRANSFER_OUT if args.transfer else OUT
    save_or_check(output, report, args.record)
    print(encode({"scopes": report["scopes"], "summary": report["summary"]}))
