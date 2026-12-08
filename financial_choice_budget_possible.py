"""Plan the cheapest possible signed certificate using only visible evidence."""

import argparse
import json
from collections import Counter, defaultdict

from financial_choice_budget_reference_experiment import panel
from financial_choice_budget_terminal_experiment import TRACES, terminal_evidence
from financial_choice_possible_plan import PossibleCertificate
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_BUDGET_SLACK
from financial_choice_rpc_experiment import ROOT
from financial_choice_schedule import ProtectedSchedule
from finch_symbolic_exposure import DiagramCapacity
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_possible.json"


def run(*, conditioned=False):
    cases = {episode.name: episode for episode in panel(with_virtual=True)}
    details = {}
    summary = defaultdict(Counter)
    for trace in billing.load(TRACES):
        episode = cases[trace["episode"]]
        outcome = trace["modes"][RETRY_BUDGET_SLACK]
        balance = episode.ceiling - outcome["total_fee"]
        if outcome["correct"] or balance <= 0:
            continue
        quote = episode.bundle.quote
        known, rates = terminal_evidence(episode, outcome)
        truth = dict(zip(quote.required, episode.phases[-1].after, strict=True))
        before = tuple(truth[role] if role in known else UNKNOWN for role in quote.required)
        order = tuple(role for role in quote.required if role in rates)
        base = ProtectedSchedule(quote, episode.choices, rates, order, "isolate_branch", 4096)
        posted = base.probe(before, truth.__getitem__, allowance=balance)
        legacy = {"action": posted, "fee": base.fee, "reads": list(base.observations)}
        possible = None
        try:
            planner = PossibleCertificate(quote, episode.choices, rates, fixed=before if conditioned else None)
            selected, fee, reads = planner.replay(before, truth.__getitem__, balance)
            possible = {"action": selected, "fee": fee, "reads": reads}
        except DiagramCapacity:
            pass
        actual = quote.prices(episode.phases[-1].after)
        for plan in (legacy, possible):
            if plan is None:
                continue
            approved = plan["action"]
            if plan["fee"] > balance or (approved is not None and
                                         (approved not in episode.choices or actual[approved] != min(actual.values()))):
                raise ValueError("A replay exceeded its budget or approved the wrong action")
        group = "filing" if episode.bundle.provenance else "controlled"
        for scope in ("all", group):
            summary[scope].update(episodes=1, capacity_limit=possible is None,
                                  legacy_success=posted is not None, legacy_fee=base.fee)
            if possible is not None:
                summary[scope].update(paired_legacy_success=posted is not None, paired_legacy_fee=base.fee,
                                      symbolic_success=possible["action"] is not None, symbolic_fee=possible["fee"])
        details[episode.name] = {"balance": balance, "legacy": legacy, "symbolic": possible}
    return {"summary": dict(summary), "episodes": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--conditioned", action="store_true")
    args = parser.parse_args()
    result = run(conditioned=args.conditioned)
    output = OUT.with_name("financial_choice_budget_possible_conditioned.json") if args.conditioned else OUT
    if args.record:
        billing.save(output, result)
    elif result != billing.load(output):
        raise ValueError("The frozen non-clairvoyant planner experiment changed")
    print(json.dumps(result["summary"]))
