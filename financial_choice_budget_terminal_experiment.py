"""Bound the benefit of releasing the unused allowance at a retry chain's end."""

import argparse
import json
from collections import Counter

from financial_choice_budget_frontier import ExactReads
from financial_choice_budget_reference_experiment import OUT as REPLAY
from financial_choice_budget_reference_experiment import panel
from financial_choice_demand import Search
from financial_choice_proof import UNKNOWN, interval_permission
from financial_choice_retry import RETRY_BUDGET_SLACK
from sqlite_financial_contract_transfer import billing

OUT = REPLAY.with_name("financial_choice_budget_terminal.json")
TRACES = REPLAY.with_name("financial_choice_budget_reference_extended_traces.json")


def certified_impossible(quote, actions, observed):
    """Rule out any certificate after giving the planner all remaining licensed evidence."""
    for action in actions:
        interval = interval_permission(quote, action, observed)
        if interval is False:
            continue
        if interval is True:
            return False
        result = Search(quote, action, budget=8192).decide(observed)
        if result.permitted is not False and result.adverse is None:
            return False
    return True


def terminal_evidence(episode, result):
    last = result["chain"][-1]
    phase = episode.phases[-1]
    if last["attempt"] != phase.name:
        raise ValueError("A terminal audit must use the last signed attempt")
    known = {role for role, _, _ in last["verification_debits"]}
    catalog = {name: roles for name, _, roles, _ in phase.catalog}
    for name, *_ in last["purchases"]:
        known.update(catalog[name])
    rates = next((step.coverage for step in reversed(episode.phases) if step.coverage is not None), episode.rates)
    return known, rates


def assess(episode, result):
    balance = episode.ceiling - result["total_fee"]
    if result["correct"] or balance <= 0:
        return "already_settled" if result["correct"] else "no_balance", balance, None

    quote = episode.bundle.quote
    phase = episode.phases[-1]
    known, rates = terminal_evidence(episode, result)
    full = tuple(bit if role in known or role in rates else UNKNOWN for role, bit in zip(quote.required, phase.after))
    if certified_impossible(quote, episode.choices, full):
        return "no_certificate_even_with_all_licensed_roles", balance, None

    before = tuple(bit if role in known else UNKNOWN for role, bit in zip(quote.required, phase.after))
    available = tuple(role for role in quote.required if role in rates and role not in known)
    if before.count(UNKNOWN) > 11:
        return "exact_limit", balance, None
    oracle = ExactReads(quote, episode.choices, rates, before, available)
    if not oracle.best(balance)[0]:
        return "no_certificate_under_budget", balance, None
    action, fee = oracle.replay(phase.after, balance)
    if action is None:
        return "exact_policy_pending", balance, None
    return "exact_policy_recovered", balance, {"action": action, "fee": fee}


def run():
    episodes = {case.name: case for case in panel(with_virtual=True)}
    counts = Counter()
    details = {}
    for trace in billing.load(TRACES):
        name = trace["episode"]
        outcome, balance, recovery = assess(episodes[name], trace["modes"][RETRY_BUDGET_SLACK])
        counts[outcome] += 1
        details[name] = {"outcome": outcome, "balance": balance, "recovery": recovery}
    return {"counts": dict(counts), "episodes": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif billing.load(OUT) != result:
        raise ValueError("The frozen terminal audit changed")
    print(json.dumps(result["counts"]))
