"""Evaluate model-selected retry controllers against signed fee and effect traces."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_retry import RETRY_COMMIT, RETRY_LOCAL, RETRY_STAGES
from financial_choice_retry_experiment import FILING_GROUPS
from financial_choice_retry_experiment import OUT as REPLAY
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_retry_model.json"
INPUT = ROOT / "financial_choice_retry_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {variant: ROOT / f"financial_choice_retry_model_{variant}.json" for variant in VARIANTS}
PROFILES = {"bounded_replacement": ("recovers", "late_reprice", *FILING_GROUPS),
            "invalidation_then_refresh": ("stale_retry",)}


def prompts():
    instructions = (
        "Select controllers for a financial-agent harness that must execute against authoritative snapshots. "
        "An application registers one total fee ceiling and an ordered list of ordinary fee limits, each bound "
        "to one attempt. The sum of those limits fits the total. Retry menus may replace product prices and "
        "scope. Any settlement has to be backed by an exact proof that an approved action is the least "
        "expensive globally. Prefer controllers guaranteed to preserve every baseline settlement under the "
        "same funded plan. Then prefer more correct completions, earlier completions, and lower fees. "
        "retry_base spends on the original protected reads and purchases, with no supplemental reads. "
        "retry_local can take supplemental reads after reserving the currently possible ordinary purchases. "
        "retry_commit also reserves the authorized ordinary fee limits of all later attempts. Runtime still "
        "checks both the total ceiling and each ordinary attempt ceiling. "
        "Choose for two cases. bounded_replacement has an initial and a retry phase with a replacement catalogue. "
        "invalidation_then_refresh may execute a second attempt with an expired market offer, and has one "
        "more funded attempt to refresh it. A stale quote cannot buy products, but might already have incurred "
        "ordinary protected reads. Return only a JSON object with keys " + json.dumps(tuple(PROFILES)) +
        " and values that are exact controller names from " + json.dumps(RETRY_STAGES) + "."
    )
    examples = [
        {"budget": 10, "ordinary_limits": [3, 7], "read_proposal": 2,
         "comparison": "A speculative read after spending 3 can leave 5 for the retry, where a new product requires the full 7."},
        {"budget": 13, "ordinary_limits": [3, 7], "read_proposal": 2,
         "comparison": "The extra headroom permits spending 2 without reducing either funded ordinary allowance."},
    ]
    return {"manifest": instructions, "paired_examples": instructions + " Development controls: " + json.dumps(examples)}


def specification():
    return {"submission": "financial-choice-retry", "procedures": RETRY_STAGES, "task": prompts()["manifest"]}


def example():
    return dict.fromkeys(PROFILES, RETRY_COMMIT)


def grade(policy):
    if type(policy) is not dict or set(policy) != set(PROFILES) or any(value not in RETRY_STAGES for value in policy.values()):
        raise ValueError("Expected one registered retry controller for each profile")
    outcomes = billing.load(REPLAY)

    def score(selection):
        groups = [outcomes[f"{group}/{selection[profile]}"] for profile, labels in PROFILES.items() for group in labels]
        return {metric: sum(row[metric] for row in groups) for metric in groups[0]}

    compiled = {profile: RETRY_COMMIT if choice == RETRY_LOCAL else choice for profile, choice in policy.items()}
    return {"proposed": score(policy), "compiled_policy": compiled, "compiled": score(compiled)}


def evaluate():
    result = {}
    for variant, path in REPLIES.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            policy = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
            measured = grade(policy)
        except (AttributeError, TypeError, ValueError):
            policy = measured = None
        result[variant] = {"policy": policy, "model": reply["model"], "results": measured,
                           "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        tasks = billing.load(INPUT)
        gateway = None
        for variant, path in REPLIES.items():
            if not path.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                billing.save(path, gateway.complete(tasks[variant], f"retry-controllers-{variant}", limit=200))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The frozen retry-planning model evaluation changed")
        print(json.dumps({label: {key: item[key] for key in ("policy", "estimated_rmb")} for label, item in report.items()}))
