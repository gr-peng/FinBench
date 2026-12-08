"""Compare Flash decisions with and without computed action values on the same causal history."""

import argparse
import json
from collections import Counter

from campus_api import FLASH, Campus, cost
from financial_choice_release_availability import expanded_variants
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import (
    PREMIUM,
    PROFILES,
    UNAVAILABLE,
    Learner,
    availability,
    best,
    mean_values,
    menus,
    take,
    tape,
    weights,
)
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

INPUT = ROOT / "financial_choice_release_policy_model_panel.json"
OUT = ROOT / "financial_choice_release_policy_model.json"
THINK_OUT = ROOT / "financial_choice_release_policy_model_thinking.json"
SMALL_THINK_OUT = ROOT / "financial_choice_release_policy_model_thinking_small.json"
REPLIES = ROOT / "financial_choice_release_policy_model_replies"
ACTIONS = ("skip", "hold_a", "hold_b", "buy")
FORMS = ("history", "action_values")
TIMES = (58, 73, 127)


def cases():
    fixtures = {}
    for layout in layouts():
        fixtures.setdefault(layout.case.group, layout)
    for layout in fixtures.values():
        _, announced = menus(layout, full=False)
        signatures = {tag: (availability(layout, menu), branch is None)
                      for tag, branch, menu, _ in expanded_variants(layout, announced)}
        for profile in PROFILES:
            learner = Learner(tuple(availability(layout, menu) for menu in announced))
            for t, (segment, wallet, tag) in enumerate(tape(layout, profile, 1, 60)):
                signature, omitted = signatures[tag]
                if t in TIMES:
                    distribution = Counter()
                    for released, mass in weights(profile, segment).items():
                        distribution[signatures[released][0]] += mass
                    recent = tuple(row for row, _ in learner.recent)
                    expected = mean_values(distribution, wallet)
                    yield {"public": {"cash": wallet.cash, "fee": wallet.fee, "settlement_value": wallet.value,
                                      "announced": list(learner.announced.elements()), "history": recent},
                           "values": mean_values(Counter(recent), wallet), "expected": expected,
                           "reward": tuple(take(signature, wallet, i).utility(wallet) for i in range(4)),
                           "fallback": learner.decide("announced", wallet),
                           "shared": learner.decide("shared", wallet),
                           "profile": profile, "family": layout.case.group, "turn": t}
                learner.update(wallet, signature, omitted)


def make_prompt(rows, form):
    instructions = f"""You operate a financial workflow harness. Decide how to prepare for the next supplier release.
Each case gives available cash above the historical evidence cost, the price of a forecast query, and the value of a successful settlement. Utility is settlement value on success minus nonrefundable query fees and reservation premiums.
The three numbers in each announced or historical row are the minimum extra cash required to settle when choosing skip (make no reservation), hold_a, or hold_b, in that order. Each threshold already includes the relevant reservation premium. {UNAVAILABLE} means impossible even with more cash. Historical rows are in time order, earliest first. They were observed only after past decisions. Announced rows are candidate forecasts and can omit real outcomes.
Skip has zero premium. Hold_a and hold_b each consume {PREMIUM} ticks even if settlement fails. Buy consumes the forecast fee first, reveals the actual next row, and then takes the cheapest feasible hold or skips. Subtract the fee from available cash before comparing thresholds for buy. If buy finds no feasible outcome, you still pay its fee. Anticipate the next release using the recent history without assuming the published set is exhaustive. When evidence favors equal utility, prefer skip, then hold_a, then hold_b, then buy.
Reply with a JSON object mapping every given case id to one action from {ACTIONS}. Use no other text.
"""
    public = {key: row["public"] if form == "history" else {**row["public"], "recent_mean_utility":
                                                            dict(zip(ACTIONS, row["values"], strict=True))}
              for key, row in rows}
    if form == "action_values":
        instructions += "The recent mean utilities are computed from the same historical rows at this case's current quote.\n"
    return instructions + json.dumps(public, separators=(",", ":"))


def batches(panel, forms=FORMS):
    rows = tuple(panel.items())
    for offset in range(0, len(rows), 8):
        for form in forms:
            yield f"{form}-{offset // 8}", rows[offset:offset + 8], form


def small_batches(panel):
    rows = tuple(panel.items())
    for offset in range(0, len(rows), 8):
        yield f"thinking-small-{offset // 8}", (rows[offset + 2], rows[offset + 5]), "thinking_small"


def live(panel, *, thinking=False, small=False):
    REPLIES.mkdir(exist_ok=True)
    client = None
    requests = small_batches(panel) if small else batches(panel, ("thinking",) if thinking else FORMS)
    for label, group, form in requests:
        destination = REPLIES / f"{label}.json"
        if not destination.exists():
            if client is None:
                client = Campus(FLASH)
            prompt = make_prompt(group, "history" if thinking else form)
            limit = 3072 if small else 1600 if thinking else 256
            reply = client.complete(prompt, f"release-policy-{label}", limit=limit, thinking=thinking)
            billing.save(destination, reply)


def evaluate(panel, *, thinking=False, small=False):
    forms = (*FORMS, "thinking_small") if small else (*FORMS, "thinking") if thinking else FORMS
    metrics = {mode: Counter() for mode in (*forms, "announced", "shared", "oracle")}
    work = list(batches(panel, FORMS if small else forms))
    if small:
        extra = tuple(small_batches(panel))
        panel = {key: row for _, group, _ in extra for key, row in group}
        work.extend(extra)
    rows = {key: {} for key in panel}
    billing_ids, expense = [], 0.0
    for label, group, form in work:
        reply = billing.load(REPLIES / f"{label}.json")
        usage = reply["usage"]
        billing_ids.append(reply["billing_id"])
        expense += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
        try:
            decisions = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
        except (AttributeError, json.JSONDecodeError):
            decisions = {}
        for key, row in group:
            if key not in panel:
                continue
            choice = decisions.get(key) if isinstance(decisions, dict) else None
            rows[key][form] = ACTIONS.index(choice) if choice in ACTIONS else row["fallback"]
            metrics[form]["invalid"] += choice not in ACTIONS
    for key, row in panel.items():
        exact = best(row["expected"])
        rows[key].update(announced=row["fallback"], shared=row["shared"], oracle=exact)
        for mode, i in rows[key].items():
            metrics[mode].update(cases=1, exact_best=row["expected"][i] == row["expected"][exact], queries=i == 3,
                                 utility=row["reward"][i], expected_regret=row["expected"][exact] - row["expected"][i])
    for tally in metrics.values():
        tally["expected_regret"] = round(tally["expected_regret"], 6)
    return {"summary": metrics, "actions": rows, "api_calls": len(billing_ids), "estimated_rmb": round(expense, 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--think-live", action="store_true")
    modes.add_argument("--think-small-live", action="store_true")
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--think-record", action="store_true")
    modes.add_argument("--think-small-record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        panel = {f"c{i:02d}": row for i, row in enumerate(cases())}
        save_or_check(INPUT, panel, True)
    else:
        panel = billing.load(INPUT)
        if args.live or args.think_live or args.think_small_live:
            live(panel, thinking=args.think_live or args.think_small_live, small=args.think_small_live)
        else:
            result = evaluate(panel, thinking=args.think_record, small=args.think_small_record)
            dest = SMALL_THINK_OUT if args.think_small_record else THINK_OUT if args.think_record else OUT
            save_or_check(dest, result, args.record or args.think_record or args.think_small_record)
            print(json.dumps(result["summary"]))
