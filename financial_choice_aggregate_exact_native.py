"""Execute a protected adaptive bundle tree inside each signed supplier job."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_aggregate_frontier_native import TRACES as REFERENCES
from financial_choice_aggregate_frontier_native import panel
from financial_choice_exact_bundles import ExactBundles
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_TAIL, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_exact_native.json"
TRACES = OUT.with_name("financial_choice_aggregate_exact_native_traces.json")
MODES = (RETRY_MENU_BUNDLE_TAIL, RETRY_MENU_BUNDLE_EXACT)


def summarise(rows, references, cases):
    totals, masks, cases_by_layout = Counter(), defaultdict(Counter), {}
    for row in rows:
        stem, arm = row["episode"].split("--")
        layout, i = stem.rsplit("-", 1)
        case = cases[row["episode"]]
        cases_by_layout.setdefault(layout, case)
        prior = references[f"{stem}--current"]["modes"][RETRY_TERMINAL_PLAN]
        last = row["modes"][RETRY_MENU_BUNDLE_TAIL]
        new = row["modes"][RETRY_MENU_BUNDLE_EXACT]
        for label, result in (("original", prior), ("latest", last), ("exact", new)):
            totals[f"{label}_correct"] += result["correct"]
            totals[f"{label}_fee"] += result["total_fee"]
            if result["correct"]:
                masks[layout][label] |= 1 << int(i)
        masks[layout]["exact_fee"] += new["total_fee"]
        if (prior["correct"] or last["correct"]) and not new["correct"]:
            raise ValueError("A jointly protected live outcome was lost")
        final = new["chain"][-1]
        if final.get("exact_bundle_worlds") is not None:
            if final["reference_purchases"] or final["aggregate_advance"] or final["aggregate_reused"]:
                raise ValueError("A hypothetical purchase leaked into a signed receipt")
            expected = ([("read", role) for role, kind, _ in final["verification_debits"] if kind == "terminal"]
                        + [(kind, name) for name, kind, _, _, _, status in final["purchases"] if status == "exact"])
            if sorted(expected) != sorted(map(tuple, final["exact_bundle_moves"])):
                raise ValueError("The sequential plan did not match actual paid evidence")
            counts = tuple(final[key] for key in ("exact_bundle_original", "exact_bundle_latest", "exact_bundle_protected"))
            masks[layout].setdefault("annotated", counts)
            if masks[layout]["annotated"] != counts:
                raise ValueError("The protected set depended on the hidden outcome")
            totals["opted_in"] += 1
        else:
            totals["fallbacks"] += 1
    details = {}
    for layout, case in cases_by_layout.items():
        phase = case.phases[-1]
        planner = ExactBundles(case.bundle.quote, case.choices, (UNKNOWN,) * len(phase.after),
                               phase.coverage, phase.catalog)
        caps = (case.ceiling, phase.ordinary, case.premium)
        found = masks[layout]
        required = found["original"] | found["latest"]
        if found.get("annotated") != (found["original"].bit_count(), found["latest"].bit_count(), required.bit_count()):
            raise ValueError("Shadow replay did not reproduce both live incumbent policies")
        best = planner.best(caps, required)
        if best is None or (best[0].bit_count(), best[1]) != (found["exact"].bit_count(), found["exact_fee"]):
            raise ValueError(f"The deployed policy did not attain the independent exact frontier for {layout}")
        details[layout] = {"protected": required.bit_count(), "optimum": best[0].bit_count(), "fee": best[1]}
    totals["cases"] = len(rows)
    return {"summary": dict(totals), "layouts": details}


def run():
    references = {row["episode"]: row for row in billing.load(REFERENCES)}
    cases = {case.name: case for case in panel() if case.name.endswith("--live")}
    with TemporaryDirectory(prefix="multi-step-bundle-exact-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                             [case for case in cases.values() if case.bundle.dialect == dialect], MODES)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    return summarise(rows, references, cases), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, rows = run()
    if args.record:
        billing.save(OUT, result)
        billing.save(TRACES, rows)
    elif result != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("Frozen adaptive bundle replay changed")
    print(json.dumps(result))
