"""Run budgeted model repair on the frozen EdgarTools revenue and cash-flow implementations."""

import argparse
import ast
import asyncio
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache

import edgartools_cashflow as cash
import edgartools_replay as revenue
from campus_api import Campus, FLASH
from edgartools_patch_space import InvalidEdit, parse_patch
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "edgartools_model_repair.json"
ARCHIVE = RESULTS / "edgartools_patch_responses.jsonl"
ORDINARY_OUT = RESULTS / "edgartools_model_repair_ordinary.json"
ORDINARY_ARCHIVE = RESULTS / "edgartools_patch_responses_ordinary.jsonl"
ERROR = "invalid execution"
REPLAYS = 2


@dataclass(eq=False, frozen=True)
class Call:
    family: str
    ticker: str
    accession: str
    period: str
    expected: int | None
    data: object

    @property
    def key(self):
        suffix = "/" + self.data if self.family == "cash_flow" else ""
        return f"{self.ticker}/{self.accession}{suffix}"

    def metadata(self):
        if self.family == "revenue":
            return {
                key.removeprefix("us-gaap:"): [
                    {"days": int(row.duration_days), "amount": int(row.numeric_value)}
                    for row in frame.itertuples()
                ]
                for key, frame in self.data.items()
            }
        facts = cash.populate(
            cash.compile_lookup("before")(), self.ticker, self.accession, self.data
        )
        return {
            key: [
                {
                    "start": str(f.period_start),
                    "end": str(f.period_end),
                    "fy": f.fiscal_year,
                    "fp": f.fiscal_period,
                    "amount": f.numeric_value,
                    "unit": f.unit,
                }
                for f in facts.get(key, ())
            ]
            for key in (cash.TOTAL, cash.CONTINUING, cash.DISCONTINUED)
        }

    @cache
    def execute(self, patch=None, version="before"):
        try:
            if patch is not None:
                patch = parse_patch(self.family, patch, expanded=True)
            if self.family == "revenue":
                replacement = ast.parse(patch, mode="eval").body if patch else None
                tool = revenue.load_tool(version, self.data, replacement=replacement)
                result = asyncio.run(
                    tool(
                        self.ticker, concepts=["revenue"], period=self.period, periods=1
                    )
                )
                return int(result["trends"]["revenue"]["values"][0]["value"])
            lookup = cash.compile_lookup(version, patch)()
            cash.populate(lookup, self.ticker, self.accession, self.data)
            result = lookup.get_concept(
                cash.GROUP, self.period, "USD", return_metadata=True
            )
            return result["value"] if result is not None else None
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            if patch is None:
                raise
            return ERROR

    def receipt(self):
        return {
            "call": self.key,
            "period_argument": self.period,
            "rows": self.metadata(),
            "deployed_output": self.execute(),
            "verified_output": self.expected,
        }


@dataclass(frozen=True)
class Scenario:
    incident: Call
    menu: tuple[Call, ...]
    heldout: tuple[Call, ...]


def revenue_calls(rows):
    return tuple(
        Call("revenue", ticker, accession, period, expected, frames)
        for ticker, accession, _, period, frames, expected in rows
    )


def cash_calls(rows):
    return tuple(
        Call("cash_flow", ticker, accession, period, expected, end)
        for ticker, accession, end, period, expected in rows
    )


def scenarios():
    apple_q3, apple_q2, amazon, met_q3, met_year = revenue_calls(
        row for row in revenue.experiments() if row[2] == "SEC Companyfacts"
    )
    met_prior = Call(
        "revenue",
        "MET",
        "0001099219-25-000044",
        "annual",
        70_986_000_000,
        revenue.from_filings("MET", "0001099219-25-000044", "2024-12-31"),
    )
    revenue_menu = (amazon, met_year, *revenue_calls(revenue.cohort({"AMD", "AMZN"})))
    revenue_holdout = (
        met_q3,
        met_prior,
        *revenue_calls(revenue.cohort({"PRU", "ALL"})),
    )
    sif, att, att_comparative, ge = cash_calls(cash.CASES)
    sif_prior, sif_zero, att_prior, att_q1, ge_later = cash_calls(
        (
            ("SIF", "0001628280-25-058405", "2024-09-30", "2025-FY", None),
            ("SIF", "0000090168-26-000011", "2025-12-31", "2026-Q1", 8_078_000),
            ("T", "0000732717-26-000206", "2025-03-31", "2026-Q1", 9_049_000_000),
            ("T", "0000732717-26-000206", "2026-03-31", "2026-Q1", None),
            ("GE", "0000040545-26-000008", "2024-12-31", "2025-FY", 4_710_000_000),
        )
    )
    cash_menu = (att_comparative, ge, sif_zero)
    cash_holdout = (att, att_prior, att_q1, ge_later)
    result = (
        Scenario(apple_q3, revenue_menu, revenue_holdout),
        Scenario(apple_q2, revenue_menu, revenue_holdout),
        Scenario(sif, cash_menu, cash_holdout),
        Scenario(sif_prior, cash_menu, cash_holdout),
    )
    for story in result:
        sets = [
            {story.incident.key},
            {case.key for case in story.menu},
            {case.key for case in story.heldout},
        ]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError("An adjudication call is shared between phases")
        if story.incident.execute() == story.incident.expected:
            raise ValueError("The source version does not reproduce the incident")
        for case in (story.incident, *story.menu, *story.heldout):
            if case.execute(version="after") != case.expected:
                raise ValueError(
                    "The published fix did not match the reference for " + case.key
                )
    return result


@cache
def source_excerpt(family):
    if family == "revenue":
        module = ast.parse((revenue.SOURCE / "trends_before.py").read_text())
        helper = next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_prefer_consolidated_totals"
        )
        helper.body = helper.body[1:]
        outer = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "edgar_trends"
        )
        restricted_line = next(
            node
            for node in ast.walk(outer)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "concept_name in _CONSOLIDATED_TOTAL_CONCEPTS"
        )
        selection = ast.unparse(restricted_line)
        return (
            "filtered = _of_period_type(ts, period)\n# ordered, one preferred row per period_end\n"
            + selection
            + "\n\n"
            + ast.unparse(helper)
        )
    module = ast.parse((cash.SOURCE / "cash_entity_facts_before.py").read_text())
    wrapper = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "_build_result"
    )
    return ast.unparse(wrapper)


def prompt(family, expanded, receipts, previous):
    if family == "revenue":
        surface = (
            "Replace exactly the right hand side of `filtered = _prefer_consolidated_totals(ts, filtered)`. "
            "Use a Python expression over row sets `ts` (all rows) and `filtered` (one preferred row per period_end). "
            "Existing pure functions: `_of_period_type(rows, mode)` and `_prefer_consolidated_totals(candidates, chosen)`. "
            "Use mode literals 'quarterly' or 'annual'. "
        )
        surface += (
            "The requested `period` variable is also available. A conditional expression on period is allowed. "
            if expanded
            else "This adapter does not expose the requested period variable to the edit. "
        )
        contract = "Return consolidated revenue for the requested reporting period."
    else:
        fields = "concept, fiscal_year, fiscal_period, unit, is_dimensioned"
        if expanded:
            fields += ", period_start, period_end"
        surface = (
            "At the start of `_build_result`, your Boolean expression will be evaluated; True returns None. "
            "Any other result uses the original path. `fact` is the fact about to be returned, and `discontinued` is "
            "a sequence of the indexed cash flows from discontinued operations. "
            f"Fact attributes available in this adapter are {fields}. Each discontinued row also has numeric_value. "
            f"The continuing operations tag is 'us-gaap:{cash.CONTINUING}', and the total tag is 'us-gaap:{cash.TOTAL}'. "
            "Use comparisons, and/or/not, bool(discontinued), or any(predicate for row in discontinued). "
            "The allowed constants are None, True, False, zero, USD and the two tag strings. "
        )
        contract = "Return operating cash flow using this lookup's reported-total contract; do not invent an amount."
    feedback = ""
    if previous:
        feedback = (
            "\nThe prior candidates failed on the verified receipts. Generate a revised portfolio.\n"
            + json.dumps(previous, sort_keys=True)
        )
    return (
        "Repair this deployed financial tool. "
        + contract
        + "\n\n"
        + surface
        + "Return a JSON array of up to four executable expressions as strings, in your order of preference. "
        "Give plausible alternatives with distinct behavior when available. Only use the advertised names and field accesses. "
        "Use general rules and preserve unaffected behavior. Output only the JSON array."
        + "\n\nOriginal implementation excerpt:\n"
        + source_excerpt(family)
        + "\n\nVerified receipts:\n"
        + json.dumps(receipts, sort_keys=True)
        + feedback
    )


def proposals(bank, kind, expanded, receipts, previous=(), *, thinking=True):
    row = bank.get(prompt(kind, expanded, receipts, previous), thinking=thinking)
    raw = (row.get("text") or "").strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        arr = json.loads(raw)
    except json.JSONDecodeError:
        arr = None
    accepted, rejected = [], []
    if isinstance(arr, list):
        for candidate in arr[:4]:
            try:
                accepted.append(parse_patch(kind, candidate, expanded))
            except InvalidEdit as error:
                rejected.append({"expression": candidate, "reason": str(error)})
    else:
        rejected.append({"reason": "Response is not a JSON array"})
    return list(dict.fromkeys(accepted)), {
        "key": row["key"],
        "billing_id": row["billing_id"],
        "usage": row["usage"],
        "expanded": expanded,
        "candidates": accepted,
        "rejected": rejected,
        "finish_reason": row["finish_reason"],
    }


def consistent(patches, receipts):
    return [
        patch
        for patch in patches
        if all(case.execute(patch) == case.expected for case in receipts)
    ]


def delta(old, new):
    if old == new:
        return 0
    if old is None or new is None or new == ERROR:
        return 1
    return abs(old - new) / max(abs(old), abs(new), 1)


def choose(menu, patches, strategy):
    if strategy == "ordered":
        return (menu[0], {}) if menu else (None, {})
    if not menu or not patches:
        return None, {}
    # One vote per observable program behavior so duplicate edits do not change the query policy.
    vectors = tuple(
        dict.fromkeys(tuple(case.execute(patch) for case in menu) for patch in patches)
    )
    scores = []
    for case, predictions in zip(menu, zip(*vectors)):
        groups = Counter(predictions)
        entropy = -sum(
            (n / len(vectors)) * math.log2(n / len(vectors)) for n in groups.values()
        )
        old = case.execute()
        risk = sum(delta(old, value) for value in predictions) / len(vectors)
        scores.append(
            (entropy, risk if strategy == "contradiction" else 0, case, predictions)
        )
    entropy, risk, selected, predictions = max(scores, key=lambda entry: entry[:2])
    if entropy == risk == 0:
        return None, {}
    return selected, {
        "entropy": entropy,
        "deployed_change": risk,
        "predictions": predictions,
    }


@dataclass(frozen=True)
class Policy:
    name: str
    start_expanded: bool
    strategy: str
    budget: int = REPLAYS
    revise: bool = False
    expand: bool = False


POLICIES = (
    Policy("direct_open", True, "ordered", 0),
    Policy("open_ordered", True, "ordered"),
    Policy("open_disagreement", True, "disagreement"),
    Policy("open_contradiction", True, "contradiction", revise=True),
    Policy("closed_retry", False, "contradiction", revise=True),
    Policy("expand_disagreement", False, "disagreement", revise=True, expand=True),
    Policy("expand_contradiction", False, "contradiction", revise=True, expand=True),
)


def simulate(story, policy, bank, thinking=True):
    observations = [story.incident]
    candidates, initial = proposals(
        bank,
        story.incident.family,
        policy.start_expanded,
        [story.incident.receipt()],
        thinking=thinking,
    )
    responses, trace = [initial], []
    available = list(story.menu)
    while True:
        viable = consistent(candidates, observations)
        if not viable and len(responses) == 1 and policy.revise:
            prior = [
                {
                    "expression": patch,
                    "outputs": [case.execute(patch) for case in observations],
                }
                for patch in candidates
            ]
            candidates, updated = proposals(
                bank,
                story.incident.family,
                policy.start_expanded or policy.expand,
                [case.receipt() for case in observations],
                prior,
                thinking=thinking,
            )
            responses.append(updated)
            viable = consistent(candidates, observations)
        if len(trace) == policy.budget:
            break
        selected, selection = choose(available, viable, policy.strategy)
        if selected is None or not viable:
            break
        trace.append(
            {
                "query": selected.key,
                "receipt": selected.expected,
                **selection,
                "remaining": len(consistent(viable, [selected])),
            }
        )
        observations.append(selected)
        available.remove(selected)
    deploy = viable[0] if viable else None
    heldout = [
        {
            "query": case.key,
            "expected": case.expected,
            "old": case.execute(),
            "new": case.execute(deploy),
        }
        for case in story.heldout
    ]
    repaired = sum(row["old"] != row["expected"] == row["new"] for row in heldout)
    regressed = sum(row["old"] == row["expected"] != row["new"] for row in heldout)
    passed = sum(row["new"] == row["expected"] for row in heldout)
    return {
        "family": story.incident.family,
        "incident": story.incident.key,
        "method": policy.name,
        "menu_size": len(story.menu),
        "test_size": len(heldout),
        "responses": responses,
        "trace": trace,
        "deployed": deploy,
        "remaining": viable,
        "heldout": heldout,
        "repaired": repaired,
        "regressed": regressed,
        "heldout_passed": passed,
        "incident_correct": story.incident.execute(deploy) == story.incident.expected,
        "exact": deploy is not None and passed == len(heldout),
    }


def run(live=False, workers=1, inference="reasoning"):
    revenue.verify_sources()
    cash.verify_sources()
    work = [(story, policy) for story in scenarios() for policy in POLICIES]
    thinking = inference == "reasoning"
    bank = FlashBank(
        Campus(FLASH) if live else None,
        reasoning_limit=2200,
        cache_path=ARCHIVE if thinking else ORDINARY_ARCHIVE,
        label="edgartools_model_repair",
        ordinary_limit=512,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda pair: simulate(*pair, bank, thinking), work))
    methods = {}
    for policy in POLICIES:
        sample = [row for row in rows if row["method"] == policy.name]
        methods[policy.name] = {
            "trials": len(sample),
            "exact": sum(row["exact"] for row in sample),
            "deployed": sum(row["deployed"] is not None for row in sample),
            "replays": sum(len(row["trace"]) for row in sample),
            "generation_calls": sum(len(row["responses"]) for row in sample),
            "heldout_regressions": sum(row["regressed"] for row in sample),
        }
    result = {"inference": inference, "methods": methods, "rows": rows}
    path = OUT if thinking else ORDINARY_OUT
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(methods, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--inference", choices=("reasoning", "ordinary"), default="ordinary"
    )
    args = cli.parse_args()
    run(live=args.live, workers=args.workers, inference=args.inference)
