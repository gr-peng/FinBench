"""Factorized versus direct program generation with matched cash-flow evidence."""

import argparse
import datetime as dt
import itertools
import json
from concurrent.futures import ThreadPoolExecutor

import edgartools_cashflow as cash
from campus_api import Campus, FLASH
from edgartools_model_repair import ERROR, consistent, prompt, scenarios
from edgartools_patch_space import CASH_DATES, CASH_FIELDS, InvalidEdit, parse_patch
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "edgartools_cashflow_render.json"
ARCHIVE = RESULTS / "edgartools_cashflow_render_responses.jsonl"
PLAN_FIELDS = {"target", "when", "match", "value", "exclude_dimensioned"}
MATCHABLE = (CASH_FIELDS | CASH_DATES) - {"concept", "is_dimensioned"}
VALUES = {
    "any": "True",
    "known": "row.numeric_value is not None",
    "nonzero": "row.numeric_value not in (None, 0)",
}


def compile_plan(plan, *, matchable=MATCHABLE):
    if not isinstance(plan, dict) or set(plan) != PLAN_FIELDS:
        raise InvalidEdit("Expected all five structured fields")
    target, when, fields, value, undimensioned = (
        plan[key] for key in ("target", "when", "match", "value", "exclude_dimensioned")
    )
    if (
        target not in ("continuing", "total", "all")
        or when not in ("matching", "always", "never")
        or not isinstance(fields, list)
        or not all(isinstance(f, str) and f in matchable for f in fields)
        or not isinstance(value, str)
        or value not in VALUES
        or type(undimensioned) is not bool
    ):
        raise InvalidEdit("Unrecognized value in structured predicate")
    guard = (
        "True"
        if target == "all"
        else f"fact.concept == 'us-gaap:{cash.CONTINUING if target == 'continuing' else cash.TOTAL}'"
    )
    if when == "never":
        return "False"
    if when == "always":
        return guard
    criteria = [f"row.{f} == fact.{f}" for f in sorted(set(fields))]
    if value != "any":
        criteria.append(VALUES[value])
    if undimensioned:
        criteria.append("not row.is_dimensioned")
    predicate = " and ".join(criteria) or "True"
    return parse_patch(
        "cash_flow", f"{guard} and any(({predicate}) for row in discontinued)", True
    )


def types(receipt):
    def field(value):
        return (
            {"kind": "missing"}
            if value is None
            else {"kind": "reported", "amount_usd": value}
        )

    return {
        **receipt,
        "deployed_output": field(receipt["deployed_output"]),
        "verified_output": field(receipt["verified_output"]),
    }


def request(receipts, *, typed, structured):
    if typed:
        receipts = [types(r) for r in receipts]
    base = prompt("cash_flow", True, receipts, ())
    original_implementation = base.split("\n\nOriginal implementation excerpt:\n", 1)[1]
    if structured:
        surface = (
            "Return a JSON array of up to three candidate objects in preference order. "
            "Each object decides when to return None (no reported amount); otherwise keep the deployed amount. "
            "Use exactly these keys. target: 'continuing' (candidate continuing-operations fact), 'total' "
            "(candidate reported total), or 'all'. when: 'matching' (some discontinued row passes the following tests), "
            "'always', or 'never'. match: list of fields that must equal the candidate fact, chosen from "
            "period_start, period_end, fiscal_year, fiscal_period, unit. An empty list makes no equality checks. "
            "value: 'nonzero', 'known', or 'any' for the discontinued row's raw amount. "
            "exclude_dimensioned: a Boolean. Use no prose or Markdown."
        )
    else:
        surface = (
            "Return a JSON array of up to three Python Boolean expressions as strings, in preference order. "
            "When an expression evaluates to True the tool returns None (no reported amount). Otherwise keep the deployed amount. "
            "Variables are `fact` (candidate fact) and `discontinued` (the indexed discontinued-operation facts). "
            "Fields: concept, fiscal_year, fiscal_period, period_start, period_end, unit, is_dimensioned; "
            "the discontinued rows additionally expose numeric_value. Use comparisons, and/or/not, bool(discontinued), "
            "or any(predicate for row in discontinued). Constants are None, True, False, the integer 0, 'USD', "
            f"'us-gaap:{cash.CONTINUING}', and 'us-gaap:{cash.TOTAL}'. Use no prose or Markdown."
        )
    return (
        "Implement a general repair for the reported operating cash flow lookup given the verified receipts. "
        + surface
        + "\n\nOriginal implementation excerpt:\n"
        + original_implementation
    )


def decode(text, structured):
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [], 1
    if not isinstance(payload, list):
        return [], 1
    out, bad = [], 0
    for item in payload[:3]:
        try:
            out.append(
                compile_plan(item)
                if structured
                else parse_patch("cash_flow", item, True)
            )
        except InvalidEdit:
            bad += 1
    return list(dict.fromkeys(out)), bad


def exercise(patch, version="before"):
    if patch is not None:
        patch = parse_patch("cash_flow", patch, expanded=True)
    ticker, accession, end, period, _ = cash.CASES[0]
    amounts = {}
    for feature, new_value in (
        ("period_start", dt.date(2025, 1, 1)),
        ("period_end", dt.date(2025, 10, 1)),
        ("unit", "EUR"),
        ("is_dimensioned", True),
        ("numeric_value", 0),
        ("negative", -5_000),
    ):
        tool = cash.compile_lookup(version, patch)()
        facts = cash.populate(tool, ticker, accession, end)
        anchor = next(
            f for f in facts[cash.DISCONTINUED] if f.period_end.isoformat() == end
        )
        setattr(
            anchor, "numeric_value" if feature == "negative" else feature, new_value
        )
        try:
            result = tool.get_concept(cash.GROUP, period, "USD", return_metadata=True)
        except (AttributeError, KeyError, TypeError, ValueError):
            result = {"value": ERROR}
        amounts[feature] = result["value"] if result is not None else None
    return amounts


def evaluate(bank, story, typed, structured, with_replay, stress_truth):
    receipts = [story.incident, *([story.menu[0]] if with_replay else [])]
    response = bank.get(
        request(
            [case.receipt() for case in receipts], typed=typed, structured=structured
        )
    )
    candidates, invalid = decode((response.get("text") or "").strip(), structured)
    viable = consistent(candidates, receipts)

    def scores(patch):
        return sum(case.execute(patch) == case.expected for case in story.heldout)

    chosen = viable[0] if viable else None
    observed = exercise(chosen)
    return {
        "incident": story.incident.key,
        "typed": typed,
        "structured": structured,
        "replayed": with_replay,
        "candidates": candidates,
        "viable": viable,
        "invalid": invalid,
        "chosen": chosen,
        "heldout_passed": scores(chosen),
        "heldout_total": len(story.heldout),
        "best_viable": max((scores(patch) for patch in viable), default=0),
        "stress": observed,
        "stress_passed": sum(v == stress_truth[k] for k, v in observed.items()),
        "exact": chosen is not None and scores(chosen) == len(story.heldout),
        "response": response["billing_id"],
        "finish_reason": response["finish_reason"],
        "usage": response["usage"],
    }


def run(live=False, workers=1):
    cash.verify_sources()
    work = [
        (story, *switches)
        for story in scenarios()
        if story.incident.family == "cash_flow"
        for switches in itertools.product((False, True), repeat=3)
    ]
    truth = exercise(None, version="after")
    assert truth == {
        "period_start": 127_000,
        "period_end": 127_000,
        "unit": 127_000,
        "is_dimensioned": 127_000,
        "numeric_value": 127_000,
        "negative": None,
    }
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="edgartools_cashflow_render",
        ordinary_limit=512,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda pair: evaluate(bank, *pair, truth), work))
    summary = {}
    for typed, structured, replayed in itertools.product((False, True), repeat=3):
        group = [
            x
            for x in rows
            if (x["typed"], x["structured"], x["replayed"])
            == (typed, structured, replayed)
        ]
        summary[
            f"typed={int(typed)},structured={int(structured)},replayed={int(replayed)}"
        ] = {
            "exact": sum(x["exact"] for x in group),
            "runs": len(group),
            "deployments": sum(x["chosen"] is not None for x in group),
            "stress_passed": sum(x["stress_passed"] for x in group),
        }
    OUT.write_text(
        json.dumps(
            {"summary": summary, "stress_expected": truth, "rows": rows},
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, workers=args.workers)
