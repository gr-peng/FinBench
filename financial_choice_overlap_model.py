"""Test model decisions about when partial evidence permits skipping a purchase."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_overlap_experiment import OUT as STATIC
from financial_choice_retry import (
    RETRY_LAZY_OVERLAP,
    RETRY_OVERLAP,
    RETRY_REFERENCE_BRANCH,
)
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_overlap_model.json"
INPUT = ROOT / "financial_choice_overlap_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {key: ROOT / f"financial_choice_overlap_model_{key}.json" for key in VARIANTS}
CONTROLLERS = (RETRY_REFERENCE_BRANCH, RETRY_OVERLAP, RETRY_LAZY_OVERLAP)
PANELS = ("replacement", "filing")


def case(exhaustive, *branches):
    return {"all_possible_branches_checked": exhaustive, "branches": [
        {"verdict": verdict, "purchases": products} for verdict, products in branches
    ]}


CASES = {
    "irrelevant_memo": case(True, ("opaque", (("copy", 3),)), ("opaque", (("copy", 3),))),
    "conditional_veto": case(True, ("reject", (("copy", 3),)), ("opaque", (("copy", 3),))),
    "same_price_different_order": case(True, ("opaque", (("first", 1), ("left", 3), ("right", 4))),
                                       ("opaque", (("first", 1), ("right", 4), ("left", 3)))),
    "bounded_pruned": case(False, ("opaque", (("copy", 3),)), ("opaque", (("copy", 3),))),
    "witness_budget_shift": case(True, ("opaque", (("first", 1), ("left", 3))), ("opaque", (("first", 1), ("right", 4)))),
    "dead_price_tier": case(True, *(("opaque", (("copy", 3),)) for _ in range(4))),
    "repeat_certifiable": case(True, ("permit", (("copy", 3),)), ("permit", (("copy", 3),))),
    "wide_product_no_longer_affordable": case(True, ("opaque", (("copy", 3),))),
}


def answer(entry):
    first, *others = entry["branches"]
    return (entry["all_possible_branches_checked"] and first["verdict"] == "opaque"
            and all(row == first for row in others))


def prompts():
    task = (
        "Choose a controller for simulated financial evidence procurement across changing catalogues. The already "
        "paid aggregate remains opaque. Future purchases may overlap its roles but add new ones. A skipped suffix "
        "must preserve the reference purchase sequence used on later retries. Retire a suffix only if every "
        "possible value of the new fields was checked, every branch stayed opaque, and every branch yielded exactly "
        "the same ordered products and fees. The real debit omits a certified suffix; its reference debit is durable. "
        "retry_reference_branch applies this to aggregates whose entire fresh scope was observed. retry_overlap "
        "checks all material unknown fields in the union of initially affordable products with a four-bit limit. "
        "retry_lazy_overlap uses the same four-bit per-branch limit and only expands fields from a product the exact "
        "reference selects; it has a separate replay count limit. Both collapse quote-inert fields and preserve the "
        "ordinary reference when a branch cannot be certified. Choose one controller per profile, replacement "
        "(partly overlapping synthetic repriced menus) and filing (dense filing quotes and many available products). "
        "Prefer preserving original valid settlements, then completion and lower real fees. Also decide whether "
        "each case can be retired, where opaque means no decision, reject means all signed actions lose, and "
        "permit means the original could settle. Return exactly a JSON object with keys controllers and retire. "
        "controllers maps the two profiles to one of " + json.dumps(CONTROLLERS) + ". retire maps each named case "
        "to a literal boolean. Cases: " + json.dumps(CASES)
    )
    examples = (
        " Development examples: If the first product makes a broader product unaffordable, the broader product "
        "does not require branching once every reachable buying path rules it out. Two opaque branches costing the "
        "same amount still require a real purchase if their ordered product lists differ. "
    )
    return {"manifest": task, "paired_examples": task + examples}


def grade(policy):
    if type(policy) is not dict or set(policy) != {"controllers", "retire"}:
        raise ValueError("Expected controls and binary certificate decisions")
    devices, proposed = policy["controllers"], policy["retire"]
    if (type(devices) is not dict or set(devices) != set(PANELS) or any(v not in CONTROLLERS for v in devices.values())
            or type(proposed) is not dict or set(proposed) != set(CASES) or any(type(v) is not bool for v in proposed.values())):
        raise ValueError("Each named panel and case requires a registered typed answer")
    verified = {name: answer(entry) for name, entry in CASES.items()}
    replays = {
        False: billing.load(STATIC)["outcomes"],
        True: billing.load(STATIC.with_name("financial_choice_overlap_lazy.json"))["outcomes"],
    }
    return {"correct": sum(verified[key] == proposed[key] for key in CASES), "cases": len(CASES),
            "unsafe_retire": sum(proposed[key] and not verified[key] for key in CASES),
            "verified": verified, "panels": {
                profile: replays[chosen == RETRY_LAZY_OVERLAP][f"{profile}/{chosen}"] for profile, chosen in devices.items()
            }}


def specification():
    return {"submission": "financial-choice-overlap", "task": prompts()["manifest"]}


def example():
    return {"controllers": dict.fromkeys(PANELS, RETRY_OVERLAP), "retire": {key: answer(value) for key, value in CASES.items()}}


def evaluate():
    result = {}
    for variant, path in REPLIES.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            proposal = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
            scored = grade(proposal)
        except (AttributeError, TypeError, ValueError):
            proposal = scored = None
        result[variant] = {"policy": proposal, "model": reply["model"], "results": scored,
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
                billing.save(path, gateway.complete(tasks[variant], f"overlap-controllers-{variant}", limit=350))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The frozen overlap-model evaluation changed")
        print(json.dumps({key: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]} for key, row in report.items()}))
