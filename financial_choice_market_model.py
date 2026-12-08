"""Generate and score paid evidence controllers using frozen process traces."""

import argparse
import json
from collections import Counter, defaultdict

from campus_api import FLASH, Campus, cost
from financial_choice_market_boundary import OUT as BOUNDARY
from financial_choice_market_experiment import (
    POLICIES,
    PROOF_POLICY,
    PROOF_TRACES,
    ROOT,
    TRACES,
)
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_market_model.json"
INPUT = ROOT / "financial_choice_market_model_input.json"
VARIANTS = ("manifest", "paired_catalog")
REPLIES = {mode: ROOT / f"financial_choice_market_model_{mode}.json" for mode in VARIANTS}
PLANS = (*POLICIES, *PROOF_POLICY)
FIELDS = ("low_narrow", "low_broad", "high_narrow", "high_broad")
RENEWAL = ("refetch_verified", "repeat_same_offer")


def prompts():
    text = (
        "Generate an evidence purchase controller for a financial agent with a simulated durable invoice. "
        "It first uses the supplier's existing atomic source reads; paid products are considered only after free proof is "
        "insufficient. Success means a mathematically robust price-ordered action is actually posted. Incorrect execution "
        "and spending beyond the authorized cap are forbidden by the worker. Then maximize correct effects, with lower "
        "purchased and reading fees preferred when coverage is equal. A narrow profile can verify half or two thirds of "
        "the relevant roles; a broad one can already verify seven eighths. Low caps allow 6 fee ticks per business intent, "
        "and high caps allow 15 ticks. A rejected old action may need a fresh attempt and the cap does not reset. "
        "Products are priced without access to latent state. Single buys individual rows. Batch buys four raw rows "
        "at a discounted joint price. Aggregate buys an attestation computed on a row group; opaque results return "
        "no underlying values. A larger aggregate may cover all missing rows for a premium. Scope ordering prefers "
        "more unknown rows per fee. Witness ordering prefers more rows distinguishing a safe and a bad completion per fee. "
        "Mixed accepts single, batch and aggregate. Mixed-proof is witness ordering with a proof test that skips an "
        "aggregate if it must give an opaque result for any answer. The free policy abstains from purchase. "
        "At settlement, the signed catalogue must match the exact queued job, protected scope version and live prices. "
        "Choose when the catalogue changes whether to refetch_verified on a fresh authorized attempt or repeat_same_offer. "
        "End with exactly one JSON object. Each value is one string. The four deployment fields are "
        + json.dumps(FIELDS) + ". Each must use one of these strategy identifiers: " + json.dumps(PLANS)
        + '. The fifth field, "after_catalog_change", must use one of ' + json.dumps(RENEWAL) + "."
    )
    pairs = [
        {"scope": "Two missing records both required", "single_price_each": 4, "batch_price": 5, "cap": 6,
         "outcomes": {"one_raw": "still unresolved", "both_raw": "classified if true", "aggregate": "may prove approval"}},
        {"scope": "Three protected and one hidden deciding role", "cap": 6,
         "large_opaque_catalogue": "may never resolve as its rows all precede the decisive role",
         "small_certified_purchase": "can isolate the deciding hidden role"},
        {"scope": "Both repriced and updated coverage leases", "old_receipt": "worker returns unresolved without a debit",
         "current_receipt": "may price a new authorized attempt"},
    ]
    return {"manifest": text, "paired_catalog": text + " Four-source development controls: " + json.dumps(pairs)}


def parse(reply):
    raw = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
    return validate(raw)


def validate(raw):
    if type(raw) is not dict or set(raw) != {*FIELDS, "after_catalog_change"}:
        raise ValueError("Expected the five registered controller fields")
    if any(type(raw[label]) is not str or raw[label] not in PLANS for label in FIELDS):
        raise ValueError("Unknown paid evidence controller")
    if raw["after_catalog_change"] not in RENEWAL:
        raise ValueError("Unknown quote rotation policy")
    return raw


def identity(row):
    return row["quote"], row["cap"], row["profile"], row["scenario"]


def score(program):
    primary, proof = billing.load(TRACES), billing.load(PROOF_TRACES)
    extra = {identity(row): row["outcomes"]["mixed_proof"] for row in proof}
    groups = defaultdict(Counter)
    for row in primary:
        bucket = ("low" if row["cap"] == 6 else "high") + "_" + ("broad" if row["profile"] == "wide" else "narrow")
        control = program[bucket]
        observed = extra[identity(row)] if control == "mixed_proof" else row["outcomes"][control]
        groups[bucket].update({name: value for name, value in observed.items() if type(value) is int})
        free = row["outcomes"]["free"]["correct"]
        groups[bucket].update(cases=1, recovered=int(not free and observed["correct"]))
    aggregate = {"low": {}, "high": {}}
    for budget in aggregate:
        aggregate[budget] = dict(groups[budget + "_narrow"] + groups[budget + "_broad"])
    rotations = billing.load(BOUNDARY)["rotations"]
    selected = program["after_catalog_change"]
    recovery = sum((row[selected]["result"] if selected == "refetch_verified" else row[selected]) == "committed"
                   for row in rotations.values())
    return {"deployments": {name: dict(c) for name, c in groups.items()}, "budget": aggregate,
            "catalog_recovery": {"tested": len(rotations), "committed": recovery}}


def specification():
    return {"submission": "financial-choice-market", "strategies": PLANS, "deployment_fields": FIELDS,
            "task": prompts()["manifest"]}


def example():
    return {"low_narrow": "mixed_proof", "low_broad": "mixed_witness", "high_narrow": "mixed_proof",
            "high_broad": "aggregate", "after_catalog_change": "refetch_verified"}


def grade(submission):
    return score(validate(submission))


def evaluate():
    result = {}
    for mode, file in REPLIES.items():
        model = billing.load(file)
        try:
            program = parse(model)
        except (AttributeError, TypeError, ValueError):
            program = None
        usage = model["usage"]
        result[mode] = {"model": model["model"], "policy": program, "metrics": score(program) if program else None,
                        "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return result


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
        from_file = billing.load(INPUT)
        client = None
        for key, path in REPLIES.items():
            if not path.exists():
                if client is None:
                    client = Campus(FLASH)
                billing.save(path, client.complete(from_file[key], f"quoted-evidence-{key}", limit=320))
    else:
        data = evaluate()
        if args.record:
            billing.save(OUT, data)
        elif billing.load(OUT) != data:
            raise ValueError("The sealed paid evidence controller changed")
        print(json.dumps({key: {"policy": item["policy"], "estimated_rmb": item["estimated_rmb"]}
                          for key, item in data.items()}))
