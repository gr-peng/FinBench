"""Evaluate budget-aware predictions of paid and licensed evidence complementarity."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_overlap_experiment import OUT as DATA
from financial_choice_retry import RETRY_AUGMENTED, RETRY_LAZY_OVERLAP, RETRY_OVERLAP
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_augmentation_model.json"
INPUT = ROOT / "financial_choice_augmentation_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPLIES = {key: ROOT / f"financial_choice_augmentation_model_{key}.json" for key in VARIANTS}
CONTROLLERS = (RETRY_OVERLAP, RETRY_LAZY_OVERLAP, RETRY_AUGMENTED)
PANELS = ("replacement", "filing")


def case(balance, premium, future, reserve, *, product=("bridge",), licensed=None, paid=None, terms=None):
    return {"balance": balance, "product_price": premium, "future": future, "ordinary_suffix_reserve": reserve,
            "private_roles_revealed": product, "licensed": {"l1": 2} if licensed is None else licensed,
            "already_known": {} if paid is None else paid,
            "qualifying_terms": (("bridge", "l1"), ("unseen", "l1")) if terms is None else terms}


CASES = {
    "a": case(8, 3, 2, 1),
    "b": case(8, 3, 3, 1),
    "c": case(11, 4, 1, 1, licensed={"l1": 2, "l2": 3}, terms=(("bridge", "l1", "l2"),)),
    "d": case(11, 4, 2, 1, licensed={"l1": 2, "l2": 3}, terms=(("bridge", "l1", "l2"),)),
    "e": case(6, 3, 2, 1, paid={"l1": 1}),
    "f": case(12, 3, 2, 1, product=("memo",)),
    "g": case(10, 3, 2, 1, paid={"bridge": 0}),
    "h": case(12, 4, 2, 2, product=("bridge", "memo"), licensed={"l1": 2, "l2": 3, "l3": 1},
              terms=(("bridge", "l2", "l3"), ("memo", "l1", "unseen"))),
}


def answer(scenario):
    """Check if any observable pattern could establish a qualifying term within the allowance."""
    room = scenario["balance"] - scenario["product_price"] - scenario["future"] - scenario["ordinary_suffix_reserve"]
    free = set(scenario["private_roles_revealed"])
    known = scenario["already_known"]
    licensed = scenario["licensed"]
    if room < 0:
        return False
    for term in scenario["qualifying_terms"]:
        if any(known.get(role) == 0 for role in term):
            continue
        needed = set(term) - free - set(known)
        if needed <= licensed.keys() and sum(licensed[role] for role in needed) <= room:
            return True
    return False


def prompts():
    text = (
        "Choose controls for financial verification and flag possible losses from discarding opaque aggregate "
        "evidence. For a miniature case, an approved action qualifies if every role in any one qualifying_terms "
        "list is known to equal 1. Unknown values are unrestricted binary values. A product can reveal the named "
        "private roles; licensed roles may subsequently be read at their stated integer fees. Already known "
        "observations are irrevocable and free to reuse; false observations cannot be changed by rereading them. "
        "A role outside those three sources cannot be proved. Supplemental allowance equals balance minus "
        "product_price minus future minus ordinary_suffix_reserve. For each case, decide whether there exists "
        "some assignment and affordable set of licensed reads that can certify the approved action after paying "
        "for the product. Answer true for keeping a potential complement and false if the product cannot help. "
        "Choose a controller per panel. retry_overlap checks ordinal baseline purchases using all affordable "
        "catalogue scopes. retry_lazy_overlap checks only scopes reached by the baseline on some replay path. "
        "retry_augmented also simulates affordable supplemental reads and keeps a product if an enhanced path "
        "can certify a settlement. Each protects the deterministic ordinary reference. Prefer valid settlements "
        "first and lower real fees second. Panel replacement comprises differently priced partial overlaps. "
        "Panel filing comprises dense quotes with licensed supplementary records. Return only a JSON object "
        "with controllers (keys replacement and filing, values one of " + json.dumps(CONTROLLERS) +
        ") and keep (keys a through h, literal booleans). Cases: " + json.dumps(CASES)
    )
    examples = (
        " Development examples: a required field that is hidden and unlicensed cannot be established. If two "
        "licensed fields cost 2 and 3 and the remaining protected allowance is 4, the combination does not fit, "
        "even though each read alone fits. A licensed field already observed true costs zero to reuse. "
    )
    return {"manifest": text, "paired_examples": text + examples}


def grade(policy):
    if type(policy) is not dict or set(policy) != {"controllers", "keep"}:
        raise ValueError("Expected controllers and binary evidence decisions")
    devices, proposed = policy["controllers"], policy["keep"]
    if (type(devices) is not dict or set(devices) != set(PANELS) or any(v not in CONTROLLERS for v in devices.values())
            or type(proposed) is not dict or set(proposed) != set(CASES) or any(type(v) is not bool for v in proposed.values())):
        raise ValueError("Each named panel and case requires a typed answer")
    verified = {name: answer(entry) for name, entry in CASES.items()}
    outcomes = billing.load(DATA.with_name("financial_choice_overlap_augmented.json"))["outcomes"]
    return {"correct": sum(verified[key] == proposed[key] for key in CASES), "cases": len(CASES),
            "missed_complements": sum(verified[key] and not proposed[key] for key in CASES), "verified": verified,
            "panels": {profile: outcomes[f"{profile}/{chosen}"] for profile, chosen in devices.items()}}


def specification():
    return {"submission": "financial-choice-augmentation", "task": prompts()["manifest"]}


def example():
    return {"controllers": dict.fromkeys(PANELS, RETRY_AUGMENTED), "keep": {key: answer(value) for key, value in CASES.items()}}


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
                billing.save(path, gateway.complete(tasks[variant], f"augmented-controllers-{variant}", limit=350))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The frozen augmentation-model evaluation changed")
        print(json.dumps({key: {"policy": row["policy"], "estimated_rmb": row["estimated_rmb"]} for key, row in report.items()}))
