"""Elicit evidence schedules and grade them using scoped worker replays."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_delegate_experiment import RESUME, SCOPE
from financial_choice_rpc_experiment import ROOT
from financial_choice_schedule import SCHEDULES
from financial_choice_schedule_experiment import OUT as REPLAY
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_schedule_model.json"
INPUT = ROOT / "financial_choice_schedule_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {variant: ROOT / f"financial_choice_schedule_model_{variant}.json" for variant in VARIANTS}
OPTIONS = ("atomic_frontier", "atomic_resume", *SCHEDULES)


def prompts():
    instructions = (
        "Choose an evidence scheduling controller for a simulated finance harness. Its app-signed action scope, "
        "live product catalogue and per-business premium cap are fixed. First avoid positive regret and budget "
        "overruns. The policy should keep every correct settlement available to the existing paid plan on the same "
        "snapshot, then improve completion and reduce verification fees where possible. "
        "The reference atomic_frontier freezes the protected state after checking the preferred action, then selects "
        "each paid product based on current baseline observations. atomic_resume adds remaining protected "
        "observations into the buyer before choosing products. isolate_front reads more protected values before "
        "purchase and keeps them in a separate proof, using them again after any opaque product verdict. isolate_late "
        "runs the separate proof only while an opaque product's observations are still inside the effect transaction; "
        "it may read more protected roles then. isolate_cover uses that late proof only when the current purchased "
        "and remaining protected scope together can fill every unknown role. All isolate modes leave the original "
        "sequence of paid choices intact until any supplemental proof can complete the transaction. "
        "Return exactly two fields in one JSON object, low_budget for a premium cap of 6 and high_budget for a cap of 15. "
        "Each value must be one literal string chosen from " + json.dumps(OPTIONS) + ". "
        "Use no explanations in the answer."
    )
    pairs = [
        {"development_case": "coupon repeated", "cap": 15, "baseline": ["combine at 11", "permits"],
         "added_observations_before_buying": ["local at 6", "opaque", "local at 5", "opaque", "remaining 4"],
         "reason": "new pre-purchase facts reorder the budget-consuming menu"},
        {"development_case": "complementary protected role", "baseline": ["one private bit at 5", "opaque"],
         "supplement": "read a protected role while the same product value is still in the transaction",
         "effect": "permits the signed alternative", "additional_premium": 0},
    ]
    return {"manifest": instructions, "paired_examples": instructions + " Development controls: " + json.dumps(pairs)}


def validate(policy):
    if type(policy) is not dict or set(policy) != {"low_budget", "high_budget"}:
        raise ValueError("Expected an executable policy for both budgets")
    if any(value not in OPTIONS for value in policy.values()):
        raise ValueError("Unregistered evidence controller")
    return policy


def parse(reply):
    return validate(json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip()))


def score(policy):
    audited = billing.load(REPLAY)["results"]
    reference = billing.load(SCOPE)
    eager = billing.load(RESUME)
    answer = {}
    for amount, key in ((6, "low_budget"), (15, "high_budget")):
        chosen = policy[key]
        if chosen == "atomic_frontier":
            measured = reference[f"{amount}/{chosen}"] | {"lost": 0, "gained": 0}
        elif chosen == "atomic_resume":
            paired = [row for row in billing.load(REPLAY)["previously_lost"] if row["location"][-1] == amount]
            lost = len({tuple(row["location"]) for row in paired})
            measured = eager[f"{amount}/{chosen}"].copy()
            measured |= {"lost": lost, "gained": measured["correct"] - reference[f"{amount}/atomic_frontier"]["correct"] + lost}
        else:
            measured = audited[f"{amount}/{chosen}"]
        answer[str(amount)] = measured
    return answer


def compile_schedule(policy):
    """Retain proposed supplemental work but separate its inputs from the buyer."""
    return {name: "isolate_cover" if strategy == "atomic_resume" else strategy for name, strategy in policy.items()}


def specification():
    return {"submission": "financial-choice-schedule", "procedures": OPTIONS, "task": prompts()["manifest"]}


def example():
    return {"low_budget": "isolate_cover", "high_budget": "isolate_cover"}


def grade(submission):
    policy = validate(submission)
    compiled = compile_schedule(policy)
    return {"proposed": score(policy), "compiled_policy": compiled, "compiled": score(compiled)}


def evaluate():
    result = {}
    for variant, path in REPLIES.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            policy = parse(reply)
        except (AttributeError, TypeError, ValueError):
            policy = None
        result[variant] = {"policy": policy, "model": reply["model"], "results": grade(policy) if policy else None,
                           "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--prepare", action="store_true")
    stages.add_argument("--live", action="store_true")
    stages.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        commands = billing.load(INPUT)
        gateway = None
        for condition, path in REPLIES.items():
            if not path.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                billing.save(path, gateway.complete(commands[condition], f"paid-schedule-{condition}", limit=300))
    else:
        scored = evaluate()
        if args.record:
            billing.save(OUT, scored)
        elif billing.load(OUT) != scored:
            raise ValueError("The archived scheduling policy replay changed")
        print(json.dumps({label: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]}
                          for label, row in scored.items()}))
