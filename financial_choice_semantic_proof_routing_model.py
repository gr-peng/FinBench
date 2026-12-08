"""Evaluate Flash proof-routing proposals on families excluded from the prompt."""

import argparse
import json
from collections import Counter, defaultdict

from campus_api import FLASH, Campus, cost
from financial_choice_route_transfer import save_or_check
from financial_choice_semantic_proof_routing import FAMILIES, OUT as PANEL, assess
from sqlite_financial_contract_transfer import billing

OUT = PANEL.with_name(f"{PANEL.stem}_model.json")
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = OUT.with_name(f"{OUT.stem}_replies")
ARMS = "flash", "flash_traces"


def prompts(panel):
    features = tuple(next(iter(panel.values()))["features"])
    specification = (
        "Design a per-instance proof scheduler around a signed financial agent. Exact search optimizes minimum "
        "settlement coverage first, then worst-world cost. Screen tries a safe proof using the cheapest probe "
        "followed by free knowledge of the true candidate, and runs exact search if that proof cannot rule out "
        "querying. Both arms preserve the same optimal objective. Minimize the sum of terminal solver calls. "
        "Screen is costly when it needs many individual candidate proofs and still falls back. Exact is costly "
        "when many branches must be visited or many cash levels need checks. You must return either the JSON "
        'string "screen" or "exact", or [feature,integer_threshold,when_lte,otherwise], nested at most two levels. '
        "Return only a JSON value. Use these integer features in their listed order:\n"
        + json.dumps(features) + "\n"
        "candidates is the number of historical meanings. eligible_probes count affordable probes that strictly "
        "reduce the candidate set on every answer. first_groups counts distinct first-answer candidate subsets. "
        "post_query features use the budget after the cheapest probe. Other offer features count all currently "
        "affordable scopes or their field sizes. Never reason from contract or family names.\n"
    )
    result = {}
    for fold, held_out in enumerate(FAMILIES):
        train = [row for row in panel.values() if row["family"] != held_out]
        counts = defaultdict(Counter)
        for row in train:
            key = tuple(row["features"][name] for name in features)
            counts[key].update(exact=row["exact"], screen=row["screen"], contracts=1)
        packed = [(*values, tally["exact"], tally["screen"], tally["contracts"]) for values, tally in counts.items()]
        result[f"fold-{fold}--flash"] = specification
        result[f"fold-{fold}--flash_traces"] = (specification + "Prior traces from seven source families. Each row "
            "contains the given features followed by exact_calls, screen_calls, and number of contracts sharing "
            "those features. Call counts already sum over contracts in that row. Held-out families are scored "
            "separately. Favor rules that generalize across feature combinations.\n"
            + json.dumps(packed, separators=(",", ":")))
    return result


def validate(rule, fields, depth=2):
    if type(rule) is str:
        return rule in ("exact", "screen")
    return bool(depth and type(rule) is list and len(rule) == 4 and type(rule[0]) is str and rule[0] in fields
                and type(rule[1]) is int and all(validate(child, fields, depth - 1) for child in rule[2:]))


def evaluate(panel):
    if billing.load(INPUT) != prompts(panel):
        raise ValueError("Frozen proof-scheduler prompts have changed")
    totals, folds, spend = defaultdict(Counter), {}, 0.0
    for fold, family in enumerate(FAMILIES):
        test = [row for row in panel.values() if row["family"] == family]
        results = {}
        for arm in ARMS:
            reply = billing.load(REPLIES / f"fold-{fold}--{arm}.json")
            usage = reply["usage"]
            spend += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
            try:
                rule = json.loads(reply["text"])
            except (TypeError, ValueError):
                rule = None
            valid = validate(rule, test[0]["features"])
            chosen = [assess(rule, row) if valid else "exact" for row in test]
            metrics = {"cases": len(test), "checks": sum(row[action] for row, action in zip(test, chosen, strict=True)),
                       "screen": chosen.count("screen"), "valid_proposals": int(valid)}
            totals[arm].update(metrics)
            results[arm] = {"rule": rule, **metrics}
        folds[family] = results
    return {"summary": totals, "folds": folds, "estimated_rmb": spend}


def live():
    REPLIES.mkdir(exist_ok=True)
    client = None
    for label, prompt in billing.load(INPUT).items():
        path = REPLIES / f"{label}.json"
        if not path.exists():
            client = client if client is not None else Campus(FLASH)
            billing.save(path, client.complete(prompt, f"semantic-proof-routing-{label}", limit=160))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.live:
        live()
    else:
        panel = billing.load(PANEL)["cases"]
        if args.prepare:
            save_or_check(INPUT, prompts(panel), True)
        else:
            result = evaluate(panel)
            save_or_check(OUT, result, args.record)
            print(json.dumps({key: result[key] for key in ("summary", "estimated_rmb")}))
