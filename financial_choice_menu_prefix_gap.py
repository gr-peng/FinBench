"""Locate lost upgraded effects at the first divergent evidence decision."""

import argparse
import json
from collections import Counter
from dataclasses import asdict

from financial_choice_access_bound import minimum_certificate
from financial_choice_access_experiment import classify
from financial_choice_access_native import TRACES as DIRECT
from financial_choice_access_native import variants
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_menu_recompile_native import OUT as RECOMPILED
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_RECOVER, RETRY_TERMINAL_PLAN
from sqlite_financial_contract_transfer import billing

OUT = RECOMPILED.with_name("financial_choice_menu_prefix_gap.json")


def charges(step):
    return sum(row[3] for row in step["purchases"]) + sum(row[2] for row in step["verification_debits"])


def run():
    cases = {case.name: case for root in widened_filing_panel() for case in variants(root)}
    upgraded = {row["episode"]: row["modes"][RETRY_TERMINAL_PLAN]
                for row in billing.load(DIRECT.with_name("financial_choice_access_native_terminal_traces.json"))}
    cases_lost, totals = {}, Counter()
    for row in billing.load(RECOMPILED)["traces"]:
        name = row["episode"]
        direct, protected = upgraded[name], row["modes"][RETRY_MENU_RECOVER]
        if not direct["correct"] or protected["correct"]:
            continue
        episode = cases[name]
        phase = episode.phases[-1]
        quote = episode.bundle.quote
        direct_reads = [entry for entry in direct["chain"][-1]["verification_debits"] if entry[1] == "base"]
        protected_reads = [entry for entry in protected["chain"][-1]["verification_debits"] if entry[1] == "base"]
        first_change = next((i for i, pair in enumerate(zip(direct_reads, protected_reads)) if pair[0] != pair[1]),
                            min(len(direct_reads), len(protected_reads)))
        prefix = direct_reads[:first_change]
        for direct_step, protected_step in zip(direct["chain"][:-1], protected["chain"][:-1], strict=True):
            if (charges(direct_step) != charges(protected_step)
                    or direct_step["posted_action"] != protected_step["posted_action"]):
                raise ValueError("The compared paths were not paired before the menu change")
        remaining = episode.ceiling - sum(map(charges, direct["chain"][:-1])) - sum(entry[2] for entry in prefix)
        early_known = {role for role, _, _ in prefix}
        late_known, rates = terminal_evidence(episode, protected)
        terminal = episode.ceiling - protected["total_fee"]
        witnesses = {}
        def score(label, roles, budget):
            before = tuple(bit if role in roles else UNKNOWN for role, bit in zip(quote.required, phase.after, strict=True))
            best = minimum_certificate(quote, episode.choices, before, phase.after, rates, trim=True)
            status = classify(best, budget)
            totals[f"{label}/{status}"] += 1
            witnesses[label] = {"cash": budget, "bound": asdict(best), "status": status}
        score("first_fork", early_known, remaining)
        catalog = {name: roles for name, _, roles, _ in phase.catalog}
        with_products = early_known | {role for p, *_ in direct["chain"][-1]["purchases"] for role in catalog[p]}
        score("first_fork_with_live_aggregates", with_products,
              remaining - sum(p[3] for p in direct["chain"][-1]["purchases"]))
        score("protected_end", late_known, terminal)
        cases_lost[name] = {"common_raw_prefix": prefix, "direct_next": direct_reads[first_change:first_change + 1],
                            "protected_next": protected_reads[first_change:first_change + 1], "witnesses": witnesses}
    return json.loads(json.dumps({"summary": dict(totals), "missed": cases_lost}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif result != billing.load(OUT):
        raise ValueError("The frozen earliest-fork comparison changed")
    print(json.dumps({"cases": len(result["missed"]), "summary": result["summary"]}))
