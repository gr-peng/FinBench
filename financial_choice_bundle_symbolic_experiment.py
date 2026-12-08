"""Compare certificate-preserving terminal bundle orders on frozen signed prefixes."""

import argparse
import json
from collections import Counter

from finch_symbolic_exposure import DiagramCapacity
from financial_choice_aggregate_stress_native import TRACES as PREFIXES
from financial_choice_aggregate_stress_native import panel
from financial_choice_aggregate_tail_native import TRACES as REFERENCE
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_BUNDLE_TAIL
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_bundle_symbolic_experiment.json"


def evaluate(case, prefix, incumbent, max_nodes, *, minimum=False, order=None):
    last = prefix["chain"][-1]
    if last["reference_menu"][1] != "compatible":
        return {"status": "incompatible"}
    phase, quote = case.phases[-1], case.bundle.quote
    known, rates = terminal_evidence(case, prefix)
    state = tuple(bit if role in known else UNKNOWN for role, bit in zip(quote.required, phase.after, strict=True))
    spent = sum(p[3] for step in prefix["chain"] for p in step["purchases"])
    base = sum(p[2] for p in last["verification_debits"] if p[1] == "base")
    ord_spent = base + sum(p[3] for p in last["purchases"])
    caps = case.ceiling - prefix["total_fee"], phase.ordinary - ord_spent, case.premium - spent
    bought = {p[0] for p in last["purchases"]}
    products = [Product(*p) for p in phase.catalog if p[1] == "aggregate" and p[0] not in bought]
    planner = SymbolicBundles(quote, case.choices, state, max_nodes=max_nodes, minimum=minimum, order=order)
    reference, plan, protected, covered = planner.plan(products, caps, rates)
    ordered = [p.name for p in reference]
    original = [p[0] for p in incumbent["chain"][-1].get("aggregate_tail", ())]
    if ordered[:len(original)] != original:
        raise ValueError(f"{case.name} failed to reconstruct the signed incumbent tail order")

    observed = list(state)
    selected, expense = planner.selected(observed), 0
    executed = []
    for bundle in plan:
        if selected is not None:
            break
        expense += bundle.fee
        executed.append(bundle.name)
        for role in bundle.roles:
            pos = planner.positions[role]
            observed[pos] = phase.after[pos]
        selected = planner.selected(observed)
    if incumbent["correct"] and selected is None:
        raise ValueError(f"{case.name} lost a reference settlement")
    return dict(status="evaluated", worlds=planner.worlds, protected=protected, covered=covered, incumbent=original,
                plan=[p.name for p in plan], executed=executed, reference_correct=incumbent["correct"],
                correct=int(selected is not None), reference_fee=incumbent["total_fee"] - prefix["total_fee"],
                fee=expense, nodes=len(planner.diagram.nodes) - 2)


def run(max_nodes=50000, *, minimum=False):
    cases = {case.name: case for case in panel() if case.name.endswith("--live")}
    prefixes = {row["episode"]: row["modes"][RETRY_MENU_ADVANCE] for row in billing.load(PREFIXES)
                if row["episode"] in cases}
    totals, all_cases = Counter(), {}
    for row in billing.load(REFERENCE):
        name = row["episode"]
        prefix = prefixes[name]
        if prefix["correct"]:
            continue
        try:
            evaluated = evaluate(cases[name], prefix, row["modes"][RETRY_MENU_BUNDLE_TAIL], max_nodes, minimum=minimum)
        except DiagramCapacity:
            evaluated = {"status": "capacity"}
        all_cases[name] = evaluated
        totals[evaluated["status"]] += 1
        if evaluated["status"] == "evaluated":
            totals.update(correct=evaluated["correct"], reference=evaluated["reference_correct"],
                          fee=evaluated["fee"], reference_fee=evaluated["reference_fee"],
                          larger_support=evaluated["covered"] > evaluated["protected"])
    return {"summary": dict(totals), "cases": all_cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--node-cap", type=int, choices=(50000, 250000), default=50000)
    parser.add_argument("--minimum", action="store_true")
    args = parser.parse_args()
    output = OUT if args.node_cap == 50000 else OUT.with_name(f"{OUT.stem}_{args.node_cap}.json")
    if args.minimum:
        output = output.with_name(f"{output.stem}_minimum.json")
    result = run(args.node_cap, minimum=args.minimum)
    if args.record:
        billing.save(output, result)
    elif result != billing.load(output):
        raise ValueError("The frozen symbolic terminal experiment changed")
    print(json.dumps(result["summary"]))
