"""Independently intervene on terminal read permissions and tariffs in matched snapshots."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from statistics import median_high

from financial_choice_access_bound import minimum_certificate
from financial_choice_budget_reference_experiment import panel
from financial_choice_budget_terminal_experiment import OUT as TERMINAL
from financial_choice_budget_terminal_experiment import TRACES, terminal_evidence
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_BUDGET_SLACK
from sqlite_financial_contract_transfer import billing

OUT = TERMINAL.with_name("financial_choice_access.json")


def new_licenses(episode, known, rates):
    quote = episode.bundle.quote
    missing = [(i, role) for i, role in enumerate(quote.required) if role not in rates and role not in known]
    tiers = tuple(tier for action in quote.choices for tier in action.tiers)
    def priority(entry):
        i, role = entry
        return -sum(role in tier.mandatory for tier in tiers), -sum(tier.weights[i] for tier in tiers), role
    typical_fee = median_high(tuple(rates.values())) if rates else 1
    return {role: episode.bundle.rates.get(role, typical_fee) for _, role in sorted(missing, key=priority)}


def classify(bound, balance):
    if bound.min_fee is not None and bound.min_fee <= balance:
        return "certificate_affordable"
    if bound.lower_bound is not None and bound.lower_bound > balance:
        return "certificate_over_budget"
    return bound.status


def verify_factorial(choices, room):
    for narrow, broad in (("current", "discounted"), ("current", "expanded"),
                          ("discounted", "expanded_discounted"), ("expanded", "expanded_discounted"),
                          ("expanded", "all_sources")):
        original, changed = choices[narrow], choices[broad]
        if original.min_fee is not None and changed.status in ("scope_excludes_certificate", "action_excluded"):
            raise ValueError("Greater permissions or lower prices removed a certificate")
        if original.min_fee is not None and changed.lower_bound is not None and changed.lower_bound > original.min_fee:
            raise ValueError("Greater permissions or lower prices raised the minimum possible read cost")
    affordable = {name for name, bound in choices.items() if classify(bound, room) == "certificate_affordable"}
    if "current" in affordable:
        return "incumbent_budget_suffices"
    if "discounted" in affordable and "expanded" in affordable:
        return "either_change"
    if "discounted" in affordable:
        return "discount_suffices"
    if "expanded" in affordable:
        return "scope_suffices"
    if "expanded_discounted" in affordable:
        return "both_needed_at_tested_levels"
    if "all_sources" in affordable:
        return "more_scope_needed_at_original_prices"
    return "no_affordable_certificate_found"


def run(*, trim=False):
    traces = billing.load(TRACES)
    terminal = billing.load(TERMINAL)["episodes"]
    episodes = {case.name: case for case in panel(with_virtual=True)}
    results = []
    summary = defaultdict(Counter)
    for trace in traces:
        name = trace["episode"]
        episode = episodes[name]
        result = trace["modes"][RETRY_BUDGET_SLACK]
        room = episode.ceiling - result["total_fee"]
        if result["correct"] or room <= 0:
            continue
        known, rates = terminal_evidence(episode, result)
        quote = episode.bundle.quote
        truth = episode.phases[-1].after
        before = tuple(truth[i] if role in known else UNKNOWN for i, role in enumerate(quote.required))
        licenses = new_licenses(episode, known, rates)
        added = dict(list(licenses.items())[:3])
        widened = rates | added
        tariffs = {
            "current": rates, "discounted": {role: (fee + 1) // 2 for role, fee in rates.items()},
            "expanded": widened, "expanded_discounted": {role: (fee + 1) // 2 for role, fee in widened.items()},
            "all_sources": rates | licenses,
        }
        memo = {}
        choices = {}
        for variant, menu in tariffs.items():
            key = tuple(sorted(menu.items()))
            if key not in memo:
                memo[key] = minimum_certificate(quote, episode.choices, before, truth, menu, trim=trim)
            choices[variant] = memo[key]
        effect = verify_factorial(choices, room)
        family = "SEC-inputs" if episode.group.startswith("filing-") else "controlled"
        for group in (family, "all", terminal[name]["outcome"]):
            summary[group]["episodes"] += 1
            summary[group][effect] += 1
            for variant, bound in choices.items():
                summary[f"{group}/{variant}"][classify(bound, room)] += 1
        results.append({"episode": name, "group": family, "roles": len(quote.required), "balance": room,
                        "previous_terminal_result": terminal[name]["outcome"], "added": added,
                        "bounds": {name: asdict(bound) for name, bound in choices.items()}, "effect": effect})
    return json.loads(json.dumps({"summary": dict(summary), "episodes": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--trim-witnesses", action="store_true")
    args = parser.parse_args()
    report = run(trim=args.trim_witnesses)
    output = OUT.with_name("financial_choice_access_trimmed.json") if args.trim_witnesses else OUT
    if args.record:
        billing.save(output, report)
    elif report != billing.load(output):
        raise ValueError("The frozen access and tariff experiment changed")
    print(json.dumps({name: row for name, row in report["summary"].items() if name == "exact_limit" or name.startswith("all")}))
