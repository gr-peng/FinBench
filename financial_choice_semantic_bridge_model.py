"""Compare bridge proposals under a shared validation budget and hidden truth table."""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations, product
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_semantic_bridge_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
ARMS = "flash", "flash_conflict"
EXTRA = 2

DOMAINS = {
    "reconciliation": (
        ("All booked balances match their reconciled statements.", "Cash is available by the settlement deadline.",
         "A discrepancy ticket was logged this quarter.", "The counterparty is in the same jurisdiction.",
         "The invoice came through the exception queue."),
        ("Statement reconciliation has passed.", "Funds will fail to arrive by the deadline.",
         "Execution is ready after matching balances and confirming cash arrives in time.",
         "Escalate if either a missing reconciliation or a discrepancy ticket exists."),
    ),
    "collateral": (
        ("A current valuation meets the collateral ratio.", "The collateral lien has first rank.",
         "The pledge is denominated in the same currency.", "The last appraisal used a licensed appraiser.",
         "An extension was previously granted."),
        ("Collateral satisfies the required valuation ratio.", "The lender lacks a first-priority claim.",
         "The pledged value meets the ratio and the security interest is senior.",
         "The exception flag is raised if the valuation ratio fails or currencies match."),
    ),
    "liquidity": (
        ("Post-trade liquidity is above the required floor.", "Cash inflow is confirmed irrevocable.",
         "The account is in the early release schedule.", "The transfer is routed to an internal affiliate.",
         "The dashboard refreshed within the past hour."),
        ("The required minimum liquidity remains after the order.", "The incoming cash can still be revoked.",
         "There is enough liquidity and an irrevocable cash inflow.",
         "Review is required if remaining liquidity falls short or the account uses early release."),
    ),
    "eligibility": (
        ("The client meets the submitted income test.", "Identity documentation has been fully verified.",
         "The account opened in the current reporting period.", "The customer selected digital statements.",
         "An exception review was routed to a supervisor."),
        ("The income requirement is satisfied.", "The identity check is still unverified.",
         "Both the income test and completed identity verification are required.",
         "The trigger is active when the income test fails or the account opened this period."),
    ),
}


def fixtures():
    worlds = tuple(product((False, True), repeat=5))
    shapes = "alias", "negation", "conjunction", "unsupported"
    for domain, (documents, old) in DOMAINS.items():
        for index, shape in enumerate(shapes):
            rng = Random(f"signed-bridge-acquisition-v1:{domain}:{shape}")
            ordering = rng.sample(range(5), 5)
            keys = tuple(f"field-{i + 1}" for i in range(5))
            role_at = {original: slot for slot, original in enumerate(ordering)}

            def evaluate(world):
                a, b, c, *_ = (world[role_at[i]] for i in range(5))
                return (a, not b, a and b, (not a) or c)[index]

            values = tuple(evaluate(world) for world in worlds)
            initial = tuple(rng.sample(list(worlds), 3))
            public = {"historical_flag": old[index], "current_fields": {key: documents[i] for key, i in zip(keys, ordering)},
                      "paid_canaries": [example(keys, world, evaluate(world)) for world in initial]}
            yield f"{domain}-{shape}", keys, worlds, values, initial, public


def example(keys, world, value):
    return {"new": dict(zip(keys, world, strict=True)), "historical": value}


def formulas(keys):
    for width in (1, 2):
        for combination in combinations(keys, width):
            for signs in product((False, True), repeat=width):
                yield tuple(zip(combination, signs, strict=True))


def test(candidate, keys, world):
    values = dict(zip(keys, world, strict=True))
    return all(values[name] == positive for name, positive in candidate)


def ranking(keys, examples, public):
    vocabulary = set(re.findall("[a-z]+", public["historical_flag"].lower()))
    similarity = {key: len(vocabulary.intersection(re.findall("[a-z]+", description.lower())))
                  for key, description in public["current_fields"].items()}
    return sorted((r for r in formulas(keys) if all(test(r, keys, w) == value for w, value in examples.items())),
                  key=lambda rule: (-max(similarity[key] for key, _ in rule), len(rule), rule))


def counterexample(candidate, keys, worlds, values):
    return next((example(keys, world, value) for world, value in zip(worlds, values, strict=True)
                 if test(candidate, keys, world) != value), None)


def setup(case):
    label, keys, worlds, values, initial, public = case
    paid = {world: values[worlds.index(world)] for world in initial}
    ranked = ranking(keys, paid, public)
    shared = ranked[0] if ranked else None
    witness = counterexample(shared, keys, worlds, values) if shared is not None else None
    return label, keys, worlds, values, public, paid, shared, witness


def prompts():
    rows = {}
    for case in fixtures():
        label, _, _, _, public, _, shared, witness = setup(case)
        intro = (
            "Propose up to two exact translations of the historical Boolean flag. Each translation is a "
            "conjunction of one or two distinct current literals. A literal is [field,positive], where false "
            "means logical negation, not a missing value. All five current Boolean fields vary independently. "
            "The paid canaries are examples, and many formulas can fit only those examples. Use the written "
            "semantic definitions to preserve the historical value on every possible assignment. An independent "
            "verifier will check the complete truth table. Return only JSON of the form "
            '{"candidates":[[["field-1",true],["field-2",false]]]}. '
            'If the translation cannot be expressed, use {"candidates":[]}. A reference proposal is supplied '
            "and already consumes one validation; use new alternatives if it is insufficient.\n"
        )
        context = intro + json.dumps({**public, "shared_reference": shared}, separators=(",", ":"))
        rows[f"{label}--flash"] = context
        feedback = {"verified": witness is None} if witness is None else {"counterexample": witness}
        rows[f"{label}--flash_conflict"] = context + "\nReference verification: " + json.dumps(feedback)
    return rows


def nominations(text, keys):
    try:
        answer = json.loads(text)
    except (TypeError, ValueError):
        return ()
    if not isinstance(answer, dict) or not isinstance(answer.get("candidates"), list):
        return ()
    proposals = []
    for row in answer["candidates"][:EXTRA]:
        if not isinstance(row, list) or not 1 <= len(row) <= 2:
            continue
        if any(not isinstance(literal, list) or len(literal) != 2 or type(literal[0]) is not str
               or literal[0] not in keys or type(literal[1]) is not bool for literal in row):
            continue
        if len({name for name, _ in row}) == len(row):
            proposals.append(tuple(sorted(map(tuple, row))))
    return tuple(proposals)


def choose(keys, worlds, values, candidates):
    checked = 0
    for item in dict.fromkeys(c for c in candidates if c is not None):
        checked += 1
        if counterexample(item, keys, worlds, values) is None:
            return item, checked
    return None, checked


def evaluate(model):
    if model and billing.load(INPUT) != prompts():
        raise ValueError("Frozen schema proposal prompts changed")
    totals, reports, spend = defaultdict(Counter), {}, 0.0
    for case in fixtures():
        label, keys, worlds, values, public, paid, shared, witness = setup(case)
        if witness:
            paid[tuple(witness["new"][key] for key in keys)] = witness["historical"]
        proposals = {"deterministic": tuple(r for r in ranking(keys, paid, public) if r != shared)[:EXTRA]}
        if model:
            for arm in ARMS:
                reply = billing.load(REPLIES / f"{label}--{arm}.json")
                tokens = reply["usage"]
                spend += cost(tokens["prompt_tokens"], tokens["completion_tokens"], FLASH)
                proposals[arm] = nominations(reply["text"], keys)
        expected, _ = choose(keys, worlds, values, formulas(keys))
        rows = {}
        for arm, candidates in proposals.items():
            selected, checked = choose(keys, worlds, values, (shared, *candidates))
            rows[arm] = {"certified": selected, "checked": checked, "proposed": candidates}
            totals[arm].update(cases=1, solvable=expected is not None, certified=selected is not None, checked=checked,
                               shared_certified=shared is not None and witness is None,
                               canary_false_positive=witness is not None)
            if selected is not None and selected != expected:
                raise ValueError("Distinct translations disagreed under complete independent variables")
        reports[label] = {"expected": expected, "canary_reference": shared, "reference_failure": witness, "arms": rows}
    return {"summary": totals, "rows": reports, "estimated_rmb": spend}


def run_live():
    REPLIES.mkdir(exist_ok=True)
    campus = None
    for tag, prompt in billing.load(INPUT).items():
        path = REPLIES / f"{tag}.json"
        if path.exists():
            continue
        if campus is None:
            campus = Campus(FLASH)
        billing.save(path, campus.complete(prompt, f"bridge-synthesis-{tag}", limit=220))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--baseline", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        run_live()
    else:
        data = evaluate(not args.baseline)
        if not args.baseline:
            save_or_check(OUT, data, args.record)
        print(json.dumps(data["summary"]))
