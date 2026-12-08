"""Use Flash to propose actual retry-stage evidence licences and replay their effects."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from campus_api import FLASH, Campus, cost
from financial_choice_access_experiment import new_licenses
from financial_choice_budget_terminal_experiment import TRACES
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_BUDGET_SLACK
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_access_model.json"
INPUT = ROOT / "financial_choice_access_model_input.json"
REPLIES = ROOT / "financial_choice_access_model_replies"


def cases():
    profiles = {}
    prior = {row["episode"]: row["modes"][RETRY_BUDGET_SLACK]["chain"][0] for row in billing.load(TRACES)}
    for episode in widened_filing_panel():
        quote = episode.bundle.quote
        start = prior[episode.name]
        if start["state"] == "committed":
            continue
        key = (len(quote.required), episode.bundle.family, episode.group)
        profiles.setdefault(key, (episode, start))
    return tuple(profiles.values())


def prompt(episode, first):
    quote = episode.bundle.quote
    candidates = new_licenses(episode, set(), episode.rates)
    phase = episode.phases[-1]
    visible = {
        "action_prices": {option.name: [{
            "price": tier.price, "score_needed": tier.floor, "mandatory": tier.mandatory,
            "score_by_role": {r: w for r, w in zip(quote.required, tier.weights, strict=True) if w},
        } for tier in option.tiers] for option in quote.choices},
        "skip_price": quote.skip,
        "signed_actions": episode.choices,
        "currently_licensed_read_fees": episode.rates,
        "new_licences_you_may_request_and_use_at_these_read_fees": dict(sorted(candidates.items())),
        "aggregate_purchases_at_retry": phase.catalog,
        "first_attempt": {"state": first["state"], "reads": first["verification_debits"],
                          "purchases": first["purchases"]},
        "intent_cap": episode.ceiling,
        "ordinary_cap_at_retry": phase.ordinary,
    }
    data = json.dumps(visible, separators=(",", ":"))
    return (
        "Output only a JSON array of up to 3 distinct role names from the offered new licences. Start with [ and "
        "use no narration. Choose roles the evidence verifier should be permitted to read on its next attempt. "
        "A role's binary value is unknown and might have changed. Each tier applies only when all its mandatory "
        "roles are true and its weighted score meets the floor. The verifier can approve a signed action only "
        "when it is cheapest in all worlds compatible with the acquired evidence. Consider which new roles "
        "can resolve binding tiers or disprove cheaper options, the existing licences and available aggregates, "
        "and the read fees. No new licence is mandatory. Return [] if none can help. Data follows. " + data
    )


def proposal(content, candidates):
    try:
        names = json.loads(content)
    except (TypeError, ValueError):
        return None
    if (type(names) is not list or len(names) > 3 or any(type(role) is not str or role not in candidates for role in names)
            or len(names) != len(set(names))):
        return None
    return names


def evaluate_and_run():
    variants = []
    proposed = {}
    replies = {}
    for episode, _ in cases():
        candidates = new_licenses(episode, set(), episode.rates)
        reply = billing.load(REPLIES / f"{episode.name}.json")
        picks = proposal(reply["text"], candidates)
        replies[episode.name] = {"roles": picks, "finish_reason": reply["finish_reason"], "usage": reply["usage"],
                                 "model": reply["model"], "billing_id": reply["billing_id"]}
        arms = {"current": [], "impact": list(candidates)[:3],
                "cheapest": sorted(candidates, key=lambda r: (candidates[r], r))[:3], "flash": picks or []}
        for name, roles in arms.items():
            proposed[f"{episode.name}--{name}"] = roles
            coverage = episode.rates | {role: candidates[role] for role in roles}
            revised = replace(episode.phases[-1], coverage=coverage)
            variants.append(replace(episode, name=f"{episode.name}--{name}", phases=(*episode.phases[:-1], revised)))

    with TemporaryDirectory(prefix="live-licence-selection-") as scratch, ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(dialect_replay, Path(scratch) / dialect, dialect,
                                [case for case in variants if case.bundle.dialect == dialect], (RETRY_BUDGET_SLACK,))
                 for dialect in DIALECTS]
        traces = [row for future in tasks for row in future.result()]

    pairs = defaultdict(dict)
    decisions = {}
    for row in traces:
        case, name = row["episode"].rsplit("--", 1)
        outcome = row["modes"][RETRY_BUDGET_SLACK]
        pairs[case][name] = outcome
        decisions[row["episode"]] = {"granted": proposed[row["episode"]], "chain": outcome}
    counts = defaultdict(Counter)
    for name, arms in pairs.items():
        current = arms["current"]
        for arm, outcome in arms.items():
            if current["chain"][0] != outcome["chain"][0]:
                raise ValueError("A retry-only recommendation changed the first attempt")
            used = set(proposed[f"{name}--{arm}"]) & {role for role, _, _ in outcome["chain"][-1]["verification_debits"]}
            counts[arm].update(cases=1, correct=outcome["correct"], fee=outcome["total_fee"], grant_reads=len(used),
                               gained=outcome["correct"] and not current["correct"],
                               lost=current["correct"] and not outcome["correct"])
    spent = sum(cost(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], FLASH) for r in replies.values())
    return json.loads(json.dumps({"counts": dict(counts), "outcomes": decisions, "reply_metadata": replies,
                                  "valid_proposals": sum(r["roles"] is not None for r in replies.values()),
                                  "estimated_rmb": spent}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, {case.name: prompt(case, first) for case, first in cases()})
    elif args.live:
        batches = billing.load(INPUT)
        REPLIES.mkdir(exist_ok=True)
        client = None
        for name, text in batches.items():
            path = REPLIES / f"{name}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(text, f"licence-role-choice-{name}", limit=384))
    else:
        report = evaluate_and_run()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The frozen model-selected licence replay changed")
        print(json.dumps({key: report[key] for key in ("counts", "valid_proposals", "estimated_rmb")}))
