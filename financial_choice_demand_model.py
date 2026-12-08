"""Generate and replay a bounded quote-proof controller with Flash."""

import argparse
import json
from collections import Counter

from campus_api import FLASH, Campus, cost
from financial_choice_demand_experiment import EXTRA, ROOT, make_bundles, run
from financial_choice_demand_experiment import OUT as REPLAY
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_demand_model.json"
INPUT = OUT.with_name("financial_choice_demand_model_input.json")
VARIANTS = ("manifest", "counterfactual")
REPLIES = {variant: OUT.with_name(f"financial_choice_demand_model_{variant}.json") for variant in VARIANTS}
OPTIONS = {
    "on_capacity_limit": ("read_price_intervals", "conditioned_joint_search"),
    "when_witnesses_differ": ("fixed_impact", "prefer_disagreement"),
    "when_witnesses_agree": ("defer", "continue_protected_reads"),
    "retain_current_proofs": ("yes", "no"),
}


def prompts():
    common = (
        "Generate a typed controller for a simulated financial supplier. You must avoid every suboptimal effect, "
        "then maximize confirmed coverage, then minimize paid source reads and proof computation. Providers have "
        "different signed sets of transaction-readable roles. A decision compares a selected quote with all "
        "competing price tiers on the same source assignment. New signed reads narrow the feasible worlds. "
        "on_capacity_limit selects a conservative price-interval fallback or an integer search over the selected "
        "quote's conditional proof queries. This search returns proved safe, proved suboptimal, or unresolved, "
        "and can expose one acceptable and one adverse world. Two witness worlds are examples only. Some source "
        "roles are sealed at execution and cannot be read. when_witnesses_differ chooses fixed impact per price or "
        "reading a cheap protected role on which the witnesses differ. when_witnesses_agree chooses deferring "
        "immediately if both witnesses agree on all remaining protected roles, or continuing protected reads. "
        "retain_current_proofs preserves or discards proof results between reads in one transaction; the integer "
        "engine rechecks witness compatibility and uses a prior impossibility result only when new findings imply "
        "the earlier observations. A budget-exhausted query never authorizes action. Return one JSON object with "
        "these exact fields and use one JSON string per field. Allowed values: " + json.dumps(OPTIONS)
    )
    example = {
        "worlds": {"roles": ["readable_r", "opaque_h"], "witness_1": [1, 1], "witness_2": [1, 0]},
        "same_protected_coordinate_in_both_witnesses": "readable_r = 1",
        "authorized_skip": "skip is correct whenever the sole discount, r AND h, is unavailable",
        "reference": "reading readable_r = 0 proves skip despite both prior witnesses agreeing at 1",
    }
    return {"manifest": common, "counterfactual": common + " A development execution pair: " + json.dumps(example)}


def validate(data):
    if type(data) is not dict or set(data) != set(OPTIONS):
        raise ValueError("Expected the four registered controller fields")
    if any(type(value) is not str or value not in OPTIONS[key] for key, value in data.items()):
        raise ValueError("Unknown conditional proof setting")
    return data


def parse(reply):
    return validate(json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip()))


def procedure(policy):
    if policy["on_capacity_limit"] == "read_price_intervals":
        return "joint"
    if policy["when_witnesses_agree"] == "defer" and policy["when_witnesses_differ"] == "fixed_impact":
        return "demand_fixed_agreement" if policy["retain_current_proofs"] == "yes" else "demand_fixed_fresh_agreement"
    if policy["when_witnesses_agree"] == "defer":
        return "demand_agreement" if policy["retain_current_proofs"] == "yes" else "demand_fresh_agreement"
    if policy["when_witnesses_differ"] == "fixed_impact":
        return "demand_fixed" if policy["retain_current_proofs"] == "yes" else "demand_fixed_fresh"
    return "demand" if policy["retain_current_proofs"] == "yes" else "demand_fresh"


def scored_mode(mode):
    totals = billing.load(REPLAY)["by_width"]
    if not any(name.endswith("/" + mode) for name in totals):
        totals = billing.load(EXTRA)["by_width"] if EXTRA.exists() else {}
        if not any(name.endswith("/" + mode) for name in totals):
            totals = run(make_bundles(), modes=(mode,))[0]["by_width"]
    report = {group.removesuffix("/" + mode): values for group, values in totals.items() if group.endswith("/" + mode)}
    combined = Counter()
    for row in report.values():
        combined.update({name: value for name, value in row.items() if name != "max_regret"})
    combined["max_regret"] = max(row["max_regret"] for row in report.values())
    return {"procedure": mode, "total": dict(combined), "details": report}


def score(policy):
    return scored_mode(procedure(policy))


def verified_stopping(policy):
    eligible = policy["on_capacity_limit"] == "conditioned_joint_search" and (
        policy["when_witnesses_differ"], policy["retain_current_proofs"]) == ("prefer_disagreement", "yes")
    return scored_mode("demand_prune") if eligible else None


def specification():
    return {"submission": "financial-choice-demand", "rules": OPTIONS, "task": prompts()["manifest"]}


def example():
    return {"on_capacity_limit": "conditioned_joint_search", "when_witnesses_differ": "prefer_disagreement",
            "when_witnesses_agree": "continue_protected_reads", "retain_current_proofs": "yes"}


def grade(submission):
    policy = validate(submission)
    return score(policy) | {"certified_stopping": verified_stopping(policy)}


def evaluate():
    kept = {}
    memo = {}
    for label, file in REPLIES.items():
        reply = billing.load(file)
        usage = reply["usage"]
        try:
            program = parse(reply)
        except (AttributeError, ValueError, TypeError):
            program = None
        performance = None
        if program is not None:
            key = procedure(program)
            if key not in memo:
                memo[key] = score(program)
            performance = memo[key]
        kept[label] = {"model": reply["model"], "policy": program, "performance": performance,
                       "certified_stopping": verified_stopping(program) if program else None,
                       "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--live", action="store_true")
    phase.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        elicited = billing.load(INPUT)
        client = None
        for mode, path in REPLIES.items():
            if not path.exists():
                if client is None:
                    client = Campus(FLASH)
                billing.save(path, client.complete(elicited[mode], f"financial-choice-demand-{mode}", limit=370))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The sealed model-demand replay changed")
        print(json.dumps({mode: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]}
                          for mode, row in report.items()}))
