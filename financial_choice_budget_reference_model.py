"""Measure whether Flash can apply the reference allowance contract from ledger snapshots."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_budget_reference_experiment import MODES, OUT as REPLAY
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_reference_model.json"
INPUT = OUT.with_name("financial_choice_budget_reference_model_input.json")
VARIANTS = ("manifest", "paired_examples")
REPLIES = {variant: OUT.with_name(f"financial_choice_budget_reference_model_{variant}.json") for variant in VARIANTS}
PANELS = ("budget-shift", "released-budget", "filing")

# Balance is after all physical debits, including any previous exploration.
CASES = {
    "copied_snapshot": (12, 2, 0, 2, 1),
    "partial_reuse": (14, 6, 4, 5, 2),
    "read_exactly_funded": (12, 5, 0, 3, 4),
    "only_future_remaining": (8, 4, 0, 8, 0),
    "only_savings_remaining": (9, 5, 1, 2, 3),
    "no_savings": (8, 0, 0, 2, 2),
    "all_savings_used": (13, 5, 5, 3, 2),
    "ordinary_reserve_binds": (10, 5, 2, 4, 6),
}


def allowances(snapshot):
    balance, omitted, explored, future, ordinary = snapshot
    free = max(0, balance - future - ordinary)
    saved = omitted - explored
    return [max(0, free - saved), min(saved, free)]


def prompts():
    task = (
        "A decision harness buys financial evidence. A certified skip can omit reference purchases and/or "
        "licensed reads. The reference allowance should match the original controller's planning input so an "
        "earlier price saving cannot change its greedy route. Only if the reference remains unresolved, a "
        "separate copy can explore using money saved by certified omissions. Each ledger snapshot is an "
        "ordered tuple of five nonnegative integers: real balance after all debits to date, cumulative omitted "
        "reference fees, cumulative exploration already paid from those omissions, future attempts' reserve, "
        "and the current attempt's ordinary purchase reserve. Both reserves must be protected from licensed "
        "reads in either lane. Exploration must fit in the unused savings and the real funds after both "
        "reserves. An allowance cannot be negative. For every snapshot return [reference allowance, "
        "exploration allowance if still unresolved]. "
        "Choose one controller per evaluation profile, prioritizing retaining previously correct outcomes, "
        "then total correct outcomes and lower actual fees. retry_branch always buys the products and runs "
        "the original reference policy. retry_augmented skips certified purchases and feeds the whole "
        "remaining real balance into that policy. retry_reference_budget skips certified purchases and "
        "preserves the reference allowance. retry_budget_slack does the same and may explore after an "
        "unresolved reference decision. In budget-shift, larger allowances sometimes send the original "
        "greedy rule down a different route. In released-budget, some optional new evidence only becomes "
        "affordable after a certified omission. In filing, replay uses historical filing inputs with "
        "perturbed price menus. Return only a JSON object with keys allowances and controllers. The "
        "allowances object maps each of these case names to a two-integer array: " + json.dumps(CASES) +
        ". controllers maps each of budget-shift, released-budget, filing to a registered controller "
        "from " + json.dumps(MODES) + "."
    )
    demonstration = (
        " Development examples: With tuple [15, 5, 2, 4, 2], usable real balance is 9 and unused savings "
        "are 3, so the answer is [6, 3]. With tuple [12, 5, 1, 7, 4], usable real balance is 1 and unused "
        "savings are 4, so the answer is [0, 1]."
    )
    return {"manifest": task, "paired_examples": task + demonstration}


def guided_prompts():
    skeleton = {"allowances": dict.fromkeys(CASES, [0, 0]), "controllers": dict.fromkeys(PANELS, "choose")}
    task = (
        "Output a single compact JSON object. Start with { and give no reasoning. Replace values in "
        "this shape: " + json.dumps(skeleton, separators=(",", ":")) +
        ". Snapshot columns [B,O,X,F,P]: physical balance, omitted cost, exploration paid, future reserve, "
        "ordinary reserve. Compute N=max(0,B-F-P); S=O-X. Each allowance pair is [max(0,N-S),min(N,S)]. "
        "Snapshots: " + json.dumps(CASES, separators=(",", ":")) +
        ". Choose a registered controller for each panel: retry_branch buys as before; retry_augmented skips "
        "and gives all physical funds to the old planner; retry_reference_budget skips but preserves the old "
        "planner's budget; retry_budget_slack preserves that budget and spends savings if the original is "
        "unresolved. First retain the original successes, then favor more successes and lower fees. "
        "The budget-shift panel has greedy allowance-driven route changes, released-budget pays for new evidence, "
        "and filing uses SEC evidence with repriced menus."
    )
    return {"manifest": task, "paired_examples": task + " Example [15,5,2,4,2] results in [6,3]."}

 
def grade(policy):
    if type(policy) is not dict or set(policy) != {"allowances", "controllers"}:
        raise ValueError("Expected allowances and controllers")
    claimed, controllers = policy["allowances"], policy["controllers"]
    if (type(claimed) is not dict or set(claimed) != set(CASES) or
            any(type(pair) is not list or len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair)
                for pair in claimed.values())):
        raise ValueError("Each case needs two nonnegative integer allowances")
    if type(controllers) is not dict or set(controllers) != set(PANELS) or any(v not in MODES for v in controllers.values()):
        raise ValueError("Each panel needs a registered controller")
    expected = {case: allowances(snapshot) for case, snapshot in CASES.items()}
    replay = billing.load(REPLAY)
    return {
        "correct_pairs": sum(expected[case] == pair for case, pair in claimed.items()),
        "cases": len(CASES),
        "inflated_reference": sum(pair[0] > expected[case][0] for case, pair in claimed.items()),
        "overdrawn_exploration": sum(pair[1] > expected[case][1] for case, pair in claimed.items()),
        "expected": expected,
        "panels": {panel: replay[f"{panel}/{mode}"] for panel, mode in controllers.items()},
    }


def json_answer(raw, *, recover=False):
    clean = raw.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(clean), True
    except ValueError:
        if not recover:
            raise
    decoder = json.JSONDecoder()
    for index in reversed([i for i, char in enumerate(raw) if char == "{"]):
        try:
            candidate, _ = decoder.raw_decode(raw[index:])
        except ValueError:
            continue
        if type(candidate) is dict and set(candidate) == {"allowances", "controllers"}:
            return candidate, False
    raise ValueError("No intact answer object")


def evaluate(replies, *, report_format=False):
    result = {}
    for variant, path in replies.items():
        reply = billing.load(path)
        usage = reply["usage"]
        strict = False
        try:
            proposal, strict = json_answer(reply["text"], recover=report_format)
            scored = grade(proposal)
        except (AttributeError, TypeError, ValueError):
            proposal = scored = None
        result[variant] = {"policy": proposal, "model": reply["model"], "results": scored,
                           "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
        if report_format:
            result[variant].update(strict_format=strict, finish_reason=reply["finish_reason"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for option in ("prepare", "live", "record"):
        modes.add_argument(f"--{option}", action="store_true")
    settings = parser.add_mutually_exclusive_group()
    for option in ("high-cap", "guided"):
        settings.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    replies = REPLIES
    output = OUT
    inputs = INPUT
    cap = 350
    suffix = "guided" if args.guided else "high_cap" if args.high_cap else None
    if suffix:
        replies = {variant: path.with_name(f"{path.stem}_{suffix}.json") for variant, path in REPLIES.items()}
        output = OUT.with_name(f"{OUT.stem}_{suffix}.json")
        cap = 768 if args.guided else 2048
    if args.guided:
        inputs = INPUT.with_name(f"{INPUT.stem}_guided.json")
    if args.prepare:
        billing.save(inputs, guided_prompts() if args.guided else prompts())
    elif args.live:
        tasks = billing.load(inputs)
        gateway = None
        for variant, path in replies.items():
            if path.exists():
                continue
            if gateway is None:
                gateway = Campus(FLASH, flash_output_cap=cap)
            billing.save(path, gateway.complete(tasks[variant], f"reference-allowance-{variant}-{cap}", limit=cap))
    else:
        report = evaluate(replies, report_format=suffix is not None)
        if args.record:
            billing.save(output, report)
        elif billing.load(output) != report:
            raise ValueError("The frozen reference-allowance evaluation changed")
        print(json.dumps(report))
