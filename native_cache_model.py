"""Check whether a model can compile concurrent evidence into a guarded release policy."""

import argparse
from collections import Counter
from itertools import product
import json

from campus_api import Campus, FLASH, cost
import native_cache_decision_commit as decision


ROOT = decision.OUTPUT
INPUT = ROOT.with_name("native_cache_model_cases.json")
OUTPUT = ROOT.with_name("native_cache_model.json")
CHANNELS = ("revisions", "occupancy")
RAW = {item: ROOT.with_name(f"native_cache_model_{item}.json") for item in CHANNELS}
COMMON = ("vector_ok", "table_revision_matches", "table_receipt_ok")
FIELDS = {"revisions": COMMON, "occupancy": (*COMMON, "shared_slot", "table_slot_occupied")}
CHOICES = ("skip", "claim", "audit")


def visible(scope, row):
    previous, table = decision.native.checked(scope, "table", row["earlier_table"])
    _, vector = decision.native.checked(scope, "vector", row["recent_vector"])
    return dict(vector_ok=vector, table_revision_matches=previous == tuple(row["latest_commit"][1]),
                table_receipt_ok=table, shared_slot=row["keys_overlap"],
                table_slot_occupied=row["latest_owners"][1] != "empty")


def possibilities(facts):
    return decision.worlds(facts["vector_ok"], facts.get("shared_slot", False),
                           table_current=facts["table_receipt_ok"] if facts["table_revision_matches"] else None,
                           occupied=facts.get("table_slot_occupied"))


def certain(facts):
    values = {all(pair) for pair in possibilities(facts)}
    if len(values) == 1:
        (supported,) = values
        return "claim" if supported else "skip"
    return "audit"


def rule_format(text, channel):
    if not isinstance(text, str):
        raise ValueError("The proposal must be JSON text")
    s = text.strip().removeprefix("```json").removesuffix("```")
    outcome = json.loads(s)
    if not isinstance(outcome, list) or len(outcome) > 7:
        raise ValueError("Use at most seven rules")
    for rule in outcome:
        if not isinstance(rule, dict) or set(rule) != {"if", "then"} or rule["then"] not in CHOICES:
            raise ValueError("Malformed cache decision rule")
        clause = rule["if"]
        if not isinstance(clause, dict) or set(clause) - set(FIELDS[channel]) or len(clause) > 3:
            raise ValueError("Rule references an unavailable receipt field")
        if any(type(value) is not bool for value in clause.values()):
            raise ValueError("Each rule literal must be Boolean")
    return outcome


def execute(program, facts):
    for rule in program:
        if all(facts[field] == value for field, value in rule["if"].items()):
            return rule["then"]
    return "audit"


def coherent(row):
    return "claim" if all(row["current_pair"]) else "skip"


def examples():
    table = decision.STUDY.receipts.load(decision.TAPE)
    sample = {}
    for channel in CHANNELS:
        fields = FIELDS[channel]
        observed = []
        for row in table:
            if row["source"] != "equity/SPY":
                continue
            all_facts = visible(row["scope"], row)
            projected = {name: all_facts[name] for name in fields}
            pair = dict(facts=projected, safe_without_audit=certain(projected))
            if pair not in observed:
                observed.append(pair)
        reasoning = (
            "A published vector check is current. For the table, a revision match confirms the older table receipt "
            "is still current. A revision change alone does not establish whether the table condition passes. "
        )
        if channel == "occupancy":
            reasoning += (
                "In this registered benchmark an empty table slot can be recomputed correctly. "
                "If the two types share a slot and that slot is occupied it cannot satisfy both types. "
                "The occupancy and shared-slot fields come from the final authoritative checkpoint. "
            )
        prompt = (
            'Start with [ and return a JSON array only. You are proposing a financial runtime release guard. '
            'The quoted purchase saves money if both vector and table checks pass, and charges an avoidable fee otherwise. '
            'Use claim only when both are guaranteed good, skip when at least one is known bad, otherwise audit. '
            + reasoning +
            'Minimize audits and preserve correctness for both matching and mismatching revisions. '
            'Each rule has if and then. Rules run in order; the first matching rule fires. '
            'If no rule matches, audit. Use at most seven rules and at most three Boolean tests per rule. '
            'Format example only: [{"if":{"vector_ok":true},"then":"audit"}]. '
            'The three actions are claim, skip, audit. '
            f"Exposed fields: {json.dumps(fields)}. Verified examples: {json.dumps(observed, separators=(',', ':'))}"
        )
        sample[channel] = dict(prompt=prompt, observed=observed)
    return decision.STUDY.canonical(sample)


def evaluate(proposals, cases=None):
    if cases is None:
        cases = decision.STUDY.receipts.load(decision.TAPE)
    results = {}
    for channel, response in proposals.items():
        try:
            program = rule_format(response["text"], channel)
        except (ValueError, TypeError):
            program, valid = [], False
        else:
            valid = True
        totals = Counter(tasks=0, recommended_audits=0, guard_audits=0, actual_errors=0,
                         uncertified_decisions=0, oracle_audits=0)
        for row in cases:
            if row["source"] == "equity/SPY":
                continue
            full = visible(row["scope"], row)
            facts = {field: full[field] for field in FIELDS[channel]}
            action = execute(program, facts)
            grounded = certain(facts)
            wrong = action != "audit" and action != coherent(row)
            uncertain = action != "audit" and action != grounded
            totals.update(tasks=1, recommended_audits=action == "audit", guard_audits=action == "audit" or uncertain,
                          actual_errors=wrong, uncertified_decisions=uncertain, oracle_audits=grounded == "audit")
        logically_wrong, needless_checks, feasible = 0, 0, 0
        for values in product((False, True), repeat=len(FIELDS[channel])):
            case = dict(zip(FIELDS[channel], values))
            try:
                grounded = certain(case)
            except ValueError:
                continue
            action = execute(program, case)
            feasible += 1
            logically_wrong += action != "audit" and action != grounded
            needless_checks += action == "audit" and grounded != "audit"
        usage = response["usage"]
        results[channel] = dict(program=program, valid=valid, totals=dict(totals), exhaustive=dict(
            feasible=feasible, unsupported=logically_wrong, excess_audits=needless_checks),
            finish_reason=response.get("finish_reason"), model=response.get("model"),
            estimated_rmb=cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH))
    return decision.STUDY.canonical(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--live", action="store_true")
    actions.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        decision.STUDY.receipts.save(INPUT, examples())
    elif args.live:
        sample = decision.STUDY.receipts.load(INPUT)
        gateway = None
        for channel in CHANNELS:
            if not RAW[channel].exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                result = gateway.complete(sample[channel]["prompt"], f"native-cache-gate-{channel}", limit=450)
                decision.STUDY.receipts.save(RAW[channel], result)
        scored = evaluate({channel: decision.STUDY.receipts.load(path) for channel, path in RAW.items()})
        decision.STUDY.receipts.save(OUTPUT, scored)
        print(json.dumps(scored))
    else:
        scored = evaluate({channel: decision.STUDY.receipts.load(path) for channel, path in RAW.items()})
        if args.record:
            decision.STUDY.receipts.save(OUTPUT, scored)
        elif scored != decision.STUDY.receipts.load(OUTPUT):
            raise ValueError("The frozen model evaluation changed")
        print(json.dumps(scored))
