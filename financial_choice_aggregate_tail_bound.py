"""Find affordable late aggregate purchases that would certify a signed effect."""

import argparse
import json
from collections import Counter
from itertools import combinations

from financial_choice_aggregate_stress_native import TRACES, panel
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_demand import Search
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_ADVANCE
from sqlite_financial_contract_transfer import billing

OUT = TRACES.with_name("financial_choice_aggregate_tail_bound.json")


def test(quote, truth, roles, actions):
    evidence = tuple(value if role in roles else UNKNOWN for role, value in zip(quote.required, truth, strict=True))
    for action in actions:
        result = Search(quote, action, budget=8192).decide(evidence)
        if result.permitted is True:
            return action
    return None


def run():
    cases = {case.name: case for case in panel()}
    diagnostics = {}
    counts = Counter()
    for row in billing.load(TRACES):
        report = row["modes"].get(RETRY_MENU_ADVANCE)
        if report is None or report["correct"]:
            continue
        case = cases[row["episode"]]
        quote = case.bundle.quote
        prior, final = report["chain"][:-1], report["chain"][-1]
        phase = case.phases[-1]
        actual = quote.prices(phase.after)
        actions = tuple(action for action in case.choices if actual[action] == min(actual.values()))
        known, rates = terminal_evidence(case, report)
        bought = {entry[0] for entry in final["purchases"]}
        candidates = [(name, set(roles), fee) for name, kind, roles, fee in phase.catalog
                      if kind == "aggregate" and name not in bought and set(roles) - known]
        cash = case.ceiling - report["total_fee"]
        premium = case.premium - sum(p[3] for step in (*prior, final) for p in step["purchases"])
        ordinary = phase.ordinary - sum(p[3] for p in final["purchases"]) - sum(
            fee for _, kind, fee in final["verification_debits"] if kind == "base"
        )
        cap = min(cash, premium, ordinary)
        affordable = [entry for entry in candidates if entry[2] <= cap]
        certs = []
        for size in (0, 1, 2):
            for bundle in combinations(affordable, size):
                total = sum(p[2] for p in bundle)
                if total > cap:
                    continue
                expanded = known.union(*(p[1] for p in bundle))
                action = test(quote, phase.after, expanded, actions)
                if action is not None:
                    certs.append((total, tuple(p[0] for p in bundle), action))
            if certs:
                break
        witness = min(certs) if certs else None
        label = "no_valid_action" if not actions else (
            f"certificate_with_{len(witness[1])}_bundles" if witness is not None else
            "no_affordable_bundle" if not affordable else "unresolved_with_two_bundles"
        )
        counts[label] += 1
        diagnostics[row["episode"]] = {"label": label, "cash": cash, "premium": premium, "ordinary": ordinary,
                                        "certificate": witness, "old_roles": len(known), "active_rates": len(rates)}
    return json.loads(json.dumps({"summary": dict(counts), "cases": diagnostics}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif result != billing.load(OUT):
        raise ValueError("The frozen late aggregate proof diagnostics changed")
    print(json.dumps(result["summary"]))
