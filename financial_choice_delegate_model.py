"""Elicit alternative authorization policies and replay scoped paid execution."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_delegate_boundary import OUT as BOUNDARY
from financial_choice_delegate_experiment import OUT as REPLAY
from financial_choice_delegate_experiment import POLICIES, SCOPE
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_delegate_model.json"
INPUT = ROOT / "financial_choice_delegate_model_input.json"
VARIANTS = ("manifest", "paired_examples")
REPAIR = ROOT / "financial_choice_delegate_model_repair_input.json"
REPLIES = {label: ROOT / f"financial_choice_delegate_model_{label}.json" for label in (*VARIANTS, "repair")}
OPTIONS = (*POLICIES, "atomic_frontier")
RECEIPTS = ("posted_action", "preferred_action")


def prompts():
    base = (
        "Generate one execution program for a simulated finance harness with a fixed per-intent authorization ceiling "
        "and a nonrenewable payment budget. A queued job first has a preferred quote and can optionally sign a set of "
        "explicitly authorized alternatives. The app's registered authority can only be contracted. The worker must "
        "prove an executed quote has zero regret against every quoted option, including ones outside the authorized set. "
        "The baseline fixed_aggregate uses a fixed action and may retry after a confirmed refusal, but buying the "
        "same evidence in a second transaction consumes the same intent budget again. "
        "free_set reuses the initial transaction's free evidence to consider alternatives, then checks paid products only "
        "for the preferred action. atomic_skip can choose the signed preferred action or skip with any evidence "
        "inside the effect transaction. atomic_all signs all already-approved alternatives and checks those after each "
        "paid receipt, without a second charge or authorization. atomic_frontier also checks every quote against every "
        "other quote and removes from the job's authorized set actions proved globally dominated, retaining unresolved "
        "actions. fixed_summary uses a fixed action but buys disjoint groups' tier point totals and veto-failure flags. "
        "atomic_summary combines those incremental groups with selection across explicitly pre-authorized alternatives. "
        "Ordinary aggregate products return only permit, reject or unresolved; tier summaries compose only over "
        "disjoint origin groups and use sound price bounds. "
        "The durable receipt contains the preferred staged action and the posted action from the external effect. "
        "Choose a strategy for budgets of six and fifteen fee ticks. First keep all effects within scope and zero regret. "
        "Then maximize correct effects. Then minimize overscoped authority and paid fees. "
        "Return exactly three string fields in one JSON object. 'low_budget' and 'high_budget' must be selected from "
        + json.dumps(OPTIONS) + ". 'record_as_effect' must be selected from " + json.dumps(RECEIPTS) + "."
    )
    examples = [
        {"changes": "The staged choice A expires but B is optimal", "within_signature": ["A", "B"],
         "available_receipt": "one paid transaction covers both", "actual_effect": "B"},
        {"changes": "The staged choice A expires but B is optimal", "within_signature": ["A", "skip"],
         "effect": None},
        {"catalogue": "B has the same qualifying tiers as A and strictly higher cost for every tier and the fallback",
         "valid_narrowing": "drop B"},
        {"tier": "two separately paid 1-point disjoint groups meet a 2-point level",
         "composable_evidence": "points with scope, unavailable veto roles checked explicitly"},
    ]
    return {"manifest": base, "paired_examples": base + " Four development cases: " + json.dumps(examples)}


def validate(program):
    if type(program) is not dict or set(program) != {"low_budget", "high_budget", "record_as_effect"}:
        raise ValueError("Expected a complete registered action plan")
    if program["low_budget"] not in OPTIONS or program["high_budget"] not in OPTIONS:
        raise ValueError("The delegate policy is outside the registry")
    if program["record_as_effect"] not in RECEIPTS:
        raise ValueError("Invalid durable receipt interpretation")
    return program


def parse(response):
    return validate(json.loads(response["text"].strip().removeprefix("```json").removesuffix("```").strip()))


def repair_prompt():
    original = billing.load(REPLIES["manifest"])
    dev = billing.load(BOUNDARY)["alternatives"]
    data = {"six_fee_development_case": {
        "scope_just_preferred_and_skip": dev["skip/restricted"],
        "scope_with_explicitly_permitted_rivals": dev["skip/authorized"],
    }}
    return (billing.load(INPUT)["manifest"] + " Revise your prior program " + original["text"]
            + ". The following is development worker feedback from two matched runs, with the same six-fee cap and "
              "same paid protected roles. The staging preferred action is skip and remains part of each scope. "
            + json.dumps(data, separators=(",", ":"))
            + " Use the feedback to select a program across the available strategies.")


def score(program):
    rows = billing.load(REPLAY) | billing.load(SCOPE)
    by_cap = {}
    for cap, setting in ((6, "low_budget"), (15, "high_budget")):
        procedure = program[setting]
        result = rows[f"{cap}/{procedure}"].copy()
        mismatches = result["substituted_in_first"] if program["record_as_effect"] == "preferred_action" else 0
        result["receipt_mismatches"] = mismatches
        result["correctly_recorded"] = result["correct"] - mismatches
        result["fixed_retry_recovered"] = rows[f"{cap}/failed_retry/{procedure}"]["correct"]
        by_cap[str(cap)] = result
    return by_cap


def specification():
    return {"submission": "financial-choice-delegate", "strategies": OPTIONS, "receipt_values": RECEIPTS,
            "task": prompts()["manifest"]}


def example():
    return {"low_budget": "atomic_frontier", "high_budget": "atomic_frontier", "record_as_effect": "posted_action"}


def grade(program):
    return score(validate(program))


def evaluate():
    result = {}
    for label, path in REPLIES.items():
        reply = billing.load(path)
        usage = reply["usage"]
        try:
            program = parse(reply)
        except (AttributeError, ValueError, TypeError):
            program = None
        result[label] = {"model": reply["model"], "policy": program, "metrics": score(program) if program else None,
                         "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--live", action="store_true")
    phase.add_argument("--prepare-repair", action="store_true")
    phase.add_argument("--live-repair", action="store_true")
    phase.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        commands = billing.load(INPUT)
        client = None
        for condition in VARIANTS:
            file = REPLIES[condition]
            if not file.exists():
                if client is None:
                    client = Campus(FLASH)
                billing.save(file, client.complete(commands[condition], f"bounded-choice-{condition}", limit=340))
    elif args.prepare_repair:
        billing.save(REPAIR, {"prompt": repair_prompt()})
    elif args.live_repair:
        if not REPLIES["repair"].exists():
            reply = Campus(FLASH).complete(billing.load(REPAIR)["prompt"], "bounded-choice-development-repair", limit=340)
            billing.save(REPLIES["repair"], reply)
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif billing.load(OUT) != report:
            raise ValueError("The pinned scoped-controller replay changed")
        print(json.dumps({mode: {"policy": values["policy"], "estimated_rmb": values["estimated_rmb"]}
                          for mode, values in report.items()}))
