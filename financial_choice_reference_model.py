"""Score model proposals for an exact procurement reference and retry controller."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_demand import Decision
from financial_choice_market import Market, Product
from financial_choice_proof import UNKNOWN
from financial_choice_reference_experiment import OUT as REPLAY
from financial_choice_retry import RETRY_ACTUAL, RETRY_COMMIT, RETRY_REFERENCE
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_reference_model.json"
INPUT = ROOT / "financial_choice_reference_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {key: ROOT / f"financial_choice_reference_model_{key}.json" for key in VARIANTS}
CONTROLLERS = (RETRY_COMMIT, RETRY_ACTUAL, RETRY_REFERENCE)
PANELS = ("replacement", "filing")
CASES = {
    "priced_chain": {"premium": 6, "ordinary": 8, "known": "xy", "menu": [
        ("a", "x", 2), ("b", "xy", 5), ("c", "y", 4),
    ]},
    "ties_by_scope": {"premium": 6, "ordinary": 6, "known": "xy", "menu": [
        ("alpha", "x", 2), ("beta", "xy", 4), ("gamma", "y", 2),
    ]},
    "unreachable_expansion": {"premium": 6, "ordinary": 3, "known": "x", "menu": [
        ("local", "x", 2), ("new", "yz", 4),
    ]},
    "reachable_expansion": {"premium": 6, "ordinary": 5, "known": "x", "menu": [
        ("local", "x", 2), ("new", "y", 1),
    ]},
    "skip_public": {"premium": 5, "ordinary": 9, "known": "x", "public": "y", "menu": [
        ("public", "y", 1), ("replica", "xy", 3), ("local", "x", 3),
    ]},
    "used_once": {"premium": 6, "ordinary": 6, "known": "xyz", "already_purchased": ("a",), "menu": [
        ("a", "xyz", 1), ("b", "x", 3), ("c", "yz", 4), ("d", "z", 2),
    ]},
    "empty_when_tight": {"premium": 2, "ordinary": 4, "known": "x", "menu": [
        ("replica", "x", 4), ("new", "yz", 3),
    ]},
    "same_scope_budget_switch": {"premium": 11, "ordinary": 8, "known": "xy", "menu": [
        ("grand", "xy", 5), ("middle", "x", 3), ("small", "y", 2), ("side", "x", 1),
    ]},
}


def reference(case):
    market = Market({"cap": case["premium"], "rank": "scope", "allowed": ("aggregate",)}, None)
    menu = tuple(Product(name, "aggregate", tuple(roles), fee) for name, roles, fee in case["menu"])
    roles = sorted({role for product in menu for role in product.roles} |
                   set(case.get("public", "")) | set(case["known"]))
    index = {role: i for i, role in enumerate(roles)}
    state = [1 if role in case.get("public", "") else UNKNOWN for role in roles]
    local = [1 if value == 1 or role in case["known"] else UNKNOWN for role, value in zip(roles, state)]
    spent = set(case.get("already_purchased", ()))
    remaining = min(case["premium"], case["ordinary"])
    pair = Decision(None)
    current, _ = market.eligible(menu, remaining, spent, state, index, pair, None)
    if current is None:
        return []
    if not market.redundant_suffix(menu, remaining, spent, state, local, index):
        return None
    answer = []
    while current is not None:
        answer.append(current.name)
        spent.add(current.name)
        remaining -= current.fee
        current, _ = market.eligible(menu, remaining, spent, state, index, pair, None)
    return answer


def prompts():
    task = (
        "Choose a controller for simulated financial retries and compute exact reference purchase suffixes. "
        "All three controllers reserve ordinary current and future retry fees. retry_commit follows physical "
        "purchases without pruning. retry_actual omits proven redundant purchases and orders later attempts with "
        "the actual reduced spend. retry_reference also omits the same redundant purchases but orders later "
        "attempts with actual premium spend plus the exact reference prices of omitted purchases. Only physical "
        "purchases and protected reads are billed. First preserve every baseline settlement across catalogue "
        "changes; then maximize correct completions and minimize billed costs. Choose separately for replacement "
        "(repriced menus) and filing (dense filing-derived quotes). "
        "For each microcase, the current private aggregate is opaque and all scopes are strings of one-letter "
        "source names. A menu entry is [product, scope, fee]. Fields known are privately known from the paid "
        "aggregate, fields public are already in the baseline observation, and already_purchased entries cannot "
        "be purchased again. Absent public and already_purchased fields are empty. A product is relevant if it "
        "adds a non-public role. It is initially affordable if its fee fits both premium and ordinary remainders. "
        "If any initially affordable relevant unpurchased product has a role outside public and known, give null. "
        "Otherwise every eligible product is proven opaque. Iteratively select among unpurchased relevant affordable "
        "products by descending count of non-public roles per unit fee, then descending count, ascending fee, "
        "and ascending product name. Debit both remainders and return names in order. Individual opaque products "
        "do not add any public roles. Use [] for an empty suffix. Return only a JSON object with two keys: "
        "controllers maps replacement and filing to a literal controller name, reference maps the eight case "
        "names to suffix arrays or null. Cases: " + json.dumps(CASES)
    )
    pairs = (
        " Development examples: if ordinary and premium are 3, known=x, and menu is [u,x,2],[v,x,2], "
        "the suffix is [u]. If an affordable first product could read y while only x is known, abstain with null. "
        "When a skipped fee of 3 raises the actual premium remainder from 6 to 9, a later 8-unit product may "
        "enter the actual ranking; the reference controller retains an available premium of 6 for ordinary ranking."
    )
    return {"manifest": task, "paired_examples": task + pairs}


def grade(policy):
    if type(policy) is not dict or set(policy) != {"controllers", "reference"}:
        raise ValueError("Expected controller labels and reference suffixes")
    selection, predicted = policy["controllers"], policy["reference"]
    if (type(selection) is not dict or set(selection) != set(PANELS) or any(v not in CONTROLLERS for v in selection.values())
            or type(predicted) is not dict or set(predicted) != set(CASES)):
        raise ValueError("Expected controllers and predictions for every named case")
    if any(value is not None and (type(value) is not list or any(type(p) is not str for p in value))
           for value in predicted.values()):
        raise ValueError("Each reference suffix must be an ordered list or null")
    outcomes = billing.load(REPLAY)
    compiled = {key: RETRY_REFERENCE if val == RETRY_ACTUAL else val for key, val in selection.items()}
    actual = {name: reference(case) for name, case in CASES.items()}
    return {"proposed": {key: outcomes[f"{key}/{selection[key]}"] for key in PANELS},
            "compiled_policy": compiled, "compiled": {key: outcomes[f"{key}/{compiled[key]}"] for key in PANELS},
            "reference_exact": sum(predicted[name] == suffix for name, suffix in actual.items()),
            "reference_cases": len(actual), "verified_reference": actual}


def example():
    return {"controllers": dict.fromkeys(PANELS, RETRY_REFERENCE), "reference": {key: reference(case) for key, case in CASES.items()}}


def specification():
    return {"submission": "financial-choice-reference", "task": prompts()["manifest"]}


def evaluate():
    result = {}
    for variant, path in REPLIES.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            policy = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
            scored = grade(policy)
        except (AttributeError, TypeError, ValueError):
            policy = scored = None
        result[variant] = {"policy": policy, "model": reply["model"], "results": scored,
                           "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for option in ("prepare", "live", "record"):
        modes.add_argument(f"--{option}", action="store_true")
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
                billing.save(path, gateway.complete(tasks[variant], f"reference-controllers-{variant}", limit=350))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The frozen reference-model evaluation changed")
        print(json.dumps({key: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]} for key, row in report.items()}))
