"""Elicit unified-budget controllers against a frozen supplier replay."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_budget import BRANCH_STAGES, BUDGET_STAGES
from financial_choice_budget_experiment import OUT as REPLAY
from financial_choice_demand_experiment import PROFILES
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_model.json"
INPUT = ROOT / "financial_choice_budget_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {variant: ROOT / f"financial_choice_budget_model_{variant}.json" for variant in VARIANTS}
BUDGETS = ((6, "low_budget"), (15, "high_budget"))
BRANCH_OPTIONS = ("budget_packed", *BRANCH_STAGES)


def prompts():
    instructions = (
        "Choose a controller for verification and settlement in a simulated finance harness. The language model "
        "selects a controller. The worker alone may authorize a settlement on signed choices. All billed protected "
        "reads and evidence purchases share a hard total ceiling equal to the premium cap plus 80 percent of the "
        "cost of reading all licensed roles, rounded up. The premium cap separately limits product fees. "
        "Avoid positive price regret, any overrun, and dropping any correct baseline settlement on the same "
        "transaction snapshot. Then maximize correct settlements. Prefer lower total fees for equal coverage. "
        "budget_base follows its current one-use paid menu, with no isolated extra reads. "
        "budget_greedy can use its entire true remainder for isolated extra reads after an opaque product. "
        "budget_reserve first reserves the smaller of the affordable shadow ceiling and all remaining relevant "
        "product fees, then lets isolated extra reads use the slack. budget_packed instead reserves the most "
        "expensive affordable subset of relevant one-use products. budget_complete uses the packed rule when "
        "there is no affordable product that, jointly with licensed extra reads, can expose all unknown priced "
        "roles. When such a product exists, budget_complete picks the cheapest full plan and checks the best "
        "signed action on the complete snapshot. Return exactly two fields in JSON, low_budget for premium cap 6 "
        "and high_budget for premium cap 15. Each value must be one of " + json.dumps(BUDGET_STAGES) + "."
    )
    pairs = [
        {"development_case": "the next purchase costs six and the true remainder is six",
         "baseline": "buys the product and settles", "greedy": "a speculative read costs two and strands the purchase",
         "reserve": "keeps six available and settles"},
        {"development_case": "a portfolio product and licensed roles cover the full quote together",
         "packed": "a series of opaque local products fails to prove a signed action",
         "completion": "buys the portfolio and fills all remaining roles within both ceilings, then settles"},
    ]
    return {"manifest": instructions, "paired_examples": instructions + " Development controls: " + json.dumps(pairs)}


def branch_prompts():
    instructions = (
        "Choose evidence controllers for a simulated finance harness. The supplier first runs the same paid "
        "baseline. After an opaque purchase, all candidate controllers independently reserve enough of the "
        "remaining charged budget for the original purchase suffix. A controller can spend only the slack "
        "on additional licensed reads. A signed action can settle only if deterministically proved globally "
        "optimal, even with unobserved roles. Choose for three coverage profiles: half licenses half the "
        "priced roles, budgeted licenses two thirds, and wide licenses seven eighths. The product fee cap is 15. "
        "The total fee ceiling adds 80 percent of the profile's licensed read fee, rounded up. "
        "budget_packed attempts witness-guided supplemental reads only when all remaining unknown roles are licensed. "
        "budget_partial removes that coverage gate and uses witness-guided reads until a verdict or no affordable "
        "read. budget_branch uses a two-read lookahead across hypothetical outcomes to find any affordable path "
        "to a positive price certificate. It uses witness-guided reads as a fallback when all unknown roles are "
        "licensed. If some roles are inaccessible and its bounded search yields no positive leaf, it stops the "
        "supplement. All options preserve available baseline settlements on the fixed snapshot. Then maximize "
        "correct settlements and prefer lower fees for equal coverage. Return only a JSON object keyed by " +
        json.dumps(PROFILES) + " with literal values from " + json.dumps(BRANCH_OPTIONS) + "."
    )
    pairs = [
        {"case": "partial evidence certifies a skip action", "available": "p1", "unlicensed": "p2",
         "a valid signed action": "skip if p1 is zero, otherwise evidence remains incomplete",
         "witness_and_branch": "both can read p1", "coverage_gate": "declines the read"},
        {"case": "same protected scope, skip is outside the signed choices",
         "branch": "the available read cannot certify an authorized action on either outcome",
         "witness": "may buy a read that only proves rejection"},
    ]
    return {"manifest": instructions, "paired_examples": instructions + " Development controls: " + json.dumps(pairs)}


def validate(policy):
    if type(policy) is not dict or set(policy) != {key for _, key in BUDGETS}:
        raise ValueError("Expected one controller for each premium cap")
    if any(value not in BUDGET_STAGES for value in policy.values()):
        raise ValueError("Unregistered budget controller")
    return policy


def compile_policy(policy):
    return {key: "budget_packed" if choice == "budget_greedy" else choice for key, choice in policy.items()}


def specification():
    return {"submission": "financial-choice-budget", "procedures": BUDGET_STAGES, "task": prompts()["manifest"]}


def example():
    return {"low_budget": "budget_packed", "high_budget": "budget_complete"}


def branch_specification():
    return {"submission": "financial-choice-branch", "procedures": BRANCH_OPTIONS, "task": branch_prompts()["manifest"]}


def branch_example():
    return dict.fromkeys(PROFILES, "budget_branch")


def grade(submission):
    policy = validate(submission)
    compiled = compile_policy(policy)
    outcomes = billing.load(REPLAY)["outcomes"]

    def score(selection):
        return {str(amount): outcomes[f"{amount}/{selection[key]}"] for amount, key in BUDGETS}

    return {"proposed": score(policy), "compiled_policy": compiled, "compiled": score(compiled)}


def branch_grade(policy):
    if type(policy) is not dict or set(policy) != set(PROFILES):
        raise ValueError("Expected one controller per licensed coverage profile")
    if any(value not in BRANCH_OPTIONS for value in policy.values()):
        raise ValueError("Unregistered branch controller")
    path = REPLAY.with_name("financial_choice_budget_branch.json")
    outcomes = billing.load(path)["outcomes"]
    groups = {profile: outcomes[f"15/{profile}/{policy[profile]}"] for profile in PROFILES}
    metrics = ("cases", "correct", "wrong", "lost", "gained", "regret", "total_fee")
    return {"profiles": groups, "totals": {metric: sum(row[metric] for row in groups.values()) for metric in metrics}}


def evaluate(replies=REPLIES, grader=grade):
    result = {}
    for variant, path in replies.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            policy = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
            metrics = grader(policy)
        except (AttributeError, TypeError, ValueError):
            policy = metrics = None
        result[variant] = {
            "policy": policy, "model": reply["model"], "results": metrics,
            "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--live", action="store_true")
    group.add_argument("--record", action="store_true")
    args = parser.parse_args()
    base = "financial_choice_budget_branch_model"
    target = OUT if not args.branch else ROOT / f"{base}.json"
    input_path = INPUT if not args.branch else ROOT / f"{base}_input.json"
    replies = REPLIES if not args.branch else {variant: ROOT / f"{base}_{variant}.json" for variant in VARIANTS}
    if args.prepare:
        billing.save(input_path, branch_prompts() if args.branch else prompts())
    elif args.live:
        commands = billing.load(input_path)
        gateway = None
        for condition, path in replies.items():
            if not path.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                label = f"shared-budget-branch-{condition}" if args.branch else f"shared-budget-{condition}"
                billing.save(path, gateway.complete(commands[condition], label, limit=200))
    else:
        scored = evaluate(replies, branch_grade if args.branch else grade)
        if args.record:
            billing.save(target, scored)
        elif billing.load(target) != scored:
            raise ValueError("The archived shared-budget policy replay changed")
        print(json.dumps({label: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]}
                          for label, row in scored.items()}))
