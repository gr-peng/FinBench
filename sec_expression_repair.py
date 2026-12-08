"""Synthesize a replacement for a financial calculator missing from its catalog."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product

import sec_claim_dependencies as source
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from scope_range_receipts import ProofError, wire

OUT = RESULTS / "sec_expression_repair.json"
ARCHIVE = RESULTS / "sec_expression_repair_responses.jsonl"
BUDGET = 3
COSTS = {"change": 1, "numeric": 2}
GRAMMAR = "field; linear=field|add(field,field)|sub(field,field); expression=linear|div(linear,linear)"
TARGETS = {
    "cash": ("capital_per_cash", "retained_cash_share", "gross_flow_share"),
    "profit": ("profit_gap_share", "profit_retention", "net_per_operating"),
    "tax": ("after_tax_share", "tax_per_retained", "pre_tax_multiple"),
    "expense_comparison": ("symmetric_change", "prior_per_current", "combined_expense"),
}
REFERENCE = {
    "capital_per_cash": lambda v: Fraction(v["capex"], v["operating_cash"]),
    "retained_cash_share": lambda v: 1 - Fraction(v["capex"], v["operating_cash"]),
    "gross_flow_share": lambda v: Fraction(
        v["operating_cash"] + v["capex"], v["sales"]
    ),
    "profit_gap_share": lambda v: Fraction(
        v["operating_profit"] - v["net_income"], v["sales"]
    ),
    "profit_retention": lambda v: 1 - Fraction(v["net_income"], v["operating_profit"]),
    "net_per_operating": lambda v: Fraction(v["net_income"], v["operating_profit"]),
    "after_tax_share": lambda v: 1 - Fraction(v["taxes"], v["pretax_income"]),
    "tax_per_retained": lambda v: Fraction(v["taxes"], v["pretax_income"] - v["taxes"]),
    "pre_tax_multiple": lambda v: Fraction(v["pretax_income"], v["taxes"]),
    "symmetric_change": lambda v: Fraction(
        v["current"] - v["prior"], v["current"] + v["prior"]
    ),
    "prior_per_current": lambda v: Fraction(v["prior"], v["current"]),
    "combined_expense": lambda v: Fraction(v["current"] + v["prior"]),
}


@dataclass(frozen=True)
class Program:
    numerator: tuple[int, ...]
    denominator: tuple[int, ...] | None = None

    def __call__(self, inputs):
        if len(inputs) != len(self.numerator):
            raise ProofError("Operand count differs from the verified schema")
        numerator = sum(weight * value for weight, value in zip(self.numerator, inputs))
        if self.denominator is None:
            return Fraction(numerator)
        denominator = sum(
            weight * value for weight, value in zip(self.denominator, inputs)
        )
        return Fraction(numerator, denominator) if denominator else None

    def document(self):
        return [self.numerator, self.denominator]


def compile_expression(expression, fields):
    def linear(node):
        if isinstance(node, str) and node in fields:
            return tuple(int(node == field) for field in fields)
        if (
            not isinstance(node, list)
            or len(node) != 3
            or node[0] not in ("add", "sub")
            or not all(isinstance(role, str) and role in fields for role in node[1:])
        ):
            raise ProofError("Expected a field or the sum or difference of two fields")
        left, right = map(linear, node[1:])
        sign = 1 if node[0] == "add" else -1
        return tuple(a + sign * b for a, b in zip(left, right))

    if isinstance(expression, list) and len(expression) == 3 and expression[0] == "div":
        num, den = map(linear, expression[1:])
        if not any(den):
            raise ProofError("Identically zero denominator")
        direction = next(w for w in den if w)
        factor = math.gcd(*num, *den) * (1 if direction > 0 else -1)
        return Program(tuple(x // factor for x in num), tuple(x // factor for x in den))
    return Program(linear(expression))


@cache
def universe(family):
    fields = tuple(source.FAMILIES[family])
    terms = list(fields)
    for op, left, right in product(("add", "sub"), fields, fields):
        terms.append([op, left, right])
    # The generated denominators A-A are undefined for every possible input.
    denominators = [
        term for term in terms if any(compile_expression(term, fields).numerator)
    ]
    expressions = [*terms, *(["div", a, b] for a, b in product(terms, denominators))]
    return {compile_expression(expr, fields): expr for expr in reversed(expressions)}


@cache
def legacy(family):
    fields = tuple(source.FAMILIES[family])
    return tuple(
        compile_expression(expr, fields) for expr in source.FORMULAS[family].values()
    )


def true_value(target, fields, inputs):
    try:
        return REFERENCE[target](dict(zip(fields, inputs, strict=True)))
    except ZeroDivisionError:
        return None


def visible_value(value):
    return source.rational(value) if value is not None else None


@dataclass(frozen=True)
class Probe:
    key: str
    rows: tuple[tuple[int, ...], ...]
    designed: bool = False
    filing_key: tuple[str, ...] | None = None


def signal(outputs, channel):
    if channel == "numeric":
        return tuple(outputs)
    if None in outputs:
        return None
    return outputs[0] != outputs[1]


@dataclass(frozen=True)
class Observation:
    probe: Probe
    channel: str
    value: tuple | bool | None

    def document(self):
        value = self.value
        if self.channel == "numeric":
            value = [visible_value(v) for v in value]
        return {
            "query": self.probe.key,
            "inputs": self.probe.rows,
            "channel": self.channel,
            "observed_output": value,
        }


def split(rows, family, fold):
    fields = tuple(source.FAMILIES[family])
    rows = [row for row in rows if row["family"] == family]
    issuers = sorted({row["issuer"] for row in rows})
    held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
    test = [row for row in rows if row["issuer"] in held]
    calibration = {}
    for row in sorted(
        rows, key=lambda r: stable(r["issuer"], r["period"], r["after_accession"])
    ):
        if row["issuer"] not in held:
            calibration.setdefault(row["issuer"], row)
    probes = {}
    for i, row in enumerate(list(calibration.values())[:6]):
        operands = tuple(
            tuple(row[name][field] for field in fields)
            for name in ("before_inputs", "after_inputs")
        )
        filing_key = tuple(
            row[k]
            for k in (
                "issuer",
                "family",
                "before_accession",
                "after_accession",
                "period_start",
                "period",
            )
        )
        probes[f"filing{i}"] = Probe(f"filing{i}", operands, filing_key=filing_key)
    return probes, test


def designed_pool(fields):
    return {
        "vector" + "".join(map(str, values)): Probe(
            "vector" + "".join(map(str, values)), ((2,) * len(fields), values), True
        )
        for values in product((1, 2, 3, 5), repeat=len(fields))
    }


def identify(candidates, observations):
    return tuple(
        program
        for program in candidates
        if all(
            signal(tuple(map(program, item.probe.rows)), item.channel) == item.value
            for item in observations
        )
    )


def next_probe(candidates, menu, observations, channel):
    seen = {
        item.probe.key
        for item in observations
        if item.channel == channel or item.channel == "numeric"
    }
    unseen = [probe for key, probe in menu.items() if key not in seen]

    def distinguish(probe):
        groups = Counter(
            signal(tuple(map(program, probe.rows)), channel) for program in candidates
        )
        return -sum(size * size for size in groups.values())

    return max(unseen, key=distinguish, default=None)


def observe(probe, channel, family, target, history):
    fields = tuple(source.FAMILIES[family])
    outputs = tuple(true_value(target, fields, row) for row in probe.rows)
    history.append(Observation(probe, channel, signal(outputs, channel)))


def ask(bank, family, probes, history, allow_design, remaining, numeric_only=False):
    fields = tuple(source.FAMILIES[family])
    view = {
        "operands_in_order": fields,
        "filing_replays_in_USD": {key: probe.rows for key, probe in probes.items()},
        "observed": [item.document() for item in history],
        "remaining_budget": remaining,
    }
    prompt = (
        "Repair an opaque finance calculator by learning its exact executable formula. "
        "Inputs are listed in field order. A recorded output [p,q] means the exact fraction p/q, "
        "and null means undefined. Allowed syntax: a linear term is a field name, "
        '["add",field,field], or ["sub",field,field]. A full expression is a linear term or '
        '["div",linear_term,linear_term]. Names must be the listed operands. '
        "The repaired formula must transfer to other filings, so do not guess a constant. "
    )
    if not remaining:
        prompt += 'Return only {"expression":expression} or {"expression":null}.'
    elif numeric_only:
        prompt += 'Return only {"probe":"filing id","channel":"numeric"} to read the two exact outputs.'
    elif allow_design:
        prompt += (
            "A change probe costs one unit and says whether two defined outputs differ. "
            "A numeric probe costs two units and returns both exact outputs. "
            'Return {"probe":"filing id","channel":"change or numeric"} or '
            '{"before":[positive integers],"after":[positive integers],"channel":"change or numeric"}. '
            "A designed pair is an offline test with one integer from 1 to 12 per field in each vector. "
            "Choose a probe that separates plausible formulas within the remaining budget. "
            'If no probe is needed, return {"expression":expression} directly.'
        )
    else:
        prompt += 'Return only {"probe":"filing id","channel":"change"} to check whether the output changed.'
    response = bank.get(prompt + "\n" + json.dumps(view, sort_keys=True))
    return decode_payload(response["text"]), response["billing_id"]


def accept_probe(proposal, menu, family, allow_design):
    key = proposal.get("probe")
    if isinstance(key, str) and key in menu:
        return menu[key]
    vectors = tuple(proposal.get(name) for name in ("before", "after"))
    if allow_design and all(
        isinstance(values, list)
        and len(values) == len(source.FAMILIES[family])
        and all(type(item) is int and 1 <= item <= 12 for item in values)
        for values in vectors
    ):
        rows = tuple(map(tuple, vectors))
        return Probe("design:" + wire(rows).decode(), rows, True)
    return None


def score(candidates, test, family, target):
    fields = tuple(source.FAMILIES[family])
    total = Counter(
        queries=0,
        published=0,
        wrong=0,
        withheld=0,
        reusable=0,
        unsafe_reuse=0,
        out_of_contract_wrong=0,
        undefined=0,
    )
    for row in test:
        before, after = (
            tuple(row[key][field] for field in fields)
            for key in ("before_inputs", "after_inputs")
        )
        expected = true_value(target, fields, after)
        old = true_value(target, fields, before)
        total["undefined"] += expected is None
        values = {program(after) for program in candidates}
        value = next(iter(values)) if len(values) == 1 else None
        total["queries"] += 1
        if value is None:
            total["withheld"] += 1
        else:
            total["published"] += 1
            total["wrong"] += value != expected
            # A sandboxed issuer-specific override is invisible to every training
            # query, including custom vectors. It is outside the certified grammar.
            shifted = expected + 1 if expected is not None else Fraction(1)
            total["out_of_contract_wrong"] += value != shifted
        if candidates and all(
            program(before) is not None and program(before) == program(after)
            for program in candidates
        ):
            total["reusable"] += 1
            total["unsafe_reuse"] += expected != old
    return dict(total)


def grade(family, target, test, history, proposal=None, billing=()):
    fields = tuple(source.FAMILIES[family])
    programs = identify(universe(family), history)
    by_catalog = identify(legacy(family), history)
    accepted = None
    if proposal is not None:
        try:
            compiled = compile_expression(proposal, fields)
            if identify((compiled,), history):
                accepted = compiled
        except ProofError:
            pass
    return {
        "replays": len(history),
        "cost": sum(COSTS[item.channel] for item in history),
        "numeric_calls": sum(item.channel == "numeric" for item in history),
        "designed": sum(item.probe.designed for item in history),
        "observations": [item.document() for item in history],
        "legacy_candidates": len(by_catalog),
        "legacy_rejected": not by_catalog,
        "survivors": len(programs),
        "certificate": sha256(
            wire([GRAMMAR, family, [p.document() for p in programs]])
        ).hexdigest(),
        "proposal": proposal,
        "proposal_fits": accepted is not None,
        "billing_ids": list(billing),
        "legacy": score(by_catalog, test, family, target),
        "admit_patch": score((accepted,) if accepted else (), test, family, target),
        "verified": score(programs, test, family, target),
    }


def evaluate(rows, family, target, fold, bank=None):
    probes, test = split(rows, family, fold)
    methods = {}
    fields = tuple(source.FAMILIES[family])
    for method, channels in (
        ("fixed_numeric", ("numeric",)),
        ("adaptive_change", ("change",) * BUDGET),
        ("adaptive_change_design", ("change",) * BUDGET),
        ("change_then_numeric", ("change", "numeric")),
    ):
        menu = (
            {**probes, **designed_pool(fields)} if method.endswith("design") else probes
        )
        history = []
        for channel in channels:
            candidates = identify(universe(family), history)
            probe = (
                next(iter(menu.values()))
                if method == "fixed_numeric"
                else next_probe(candidates, menu, history, channel)
            )
            if probe is not None:
                observe(probe, channel, family, target, history)
        methods[method] = grade(family, target, test, history)
    if bank is not None:
        for method in ("model_numeric", "model_change", "model_selective"):
            allow_design = method == "model_selective"
            history, bills = [], []
            budget = 2 if method == "model_numeric" else BUDGET
            proposed_expression = None
            for _ in range(BUDGET):
                if not budget:
                    break
                proposal, ident = ask(
                    bank,
                    family,
                    probes,
                    history,
                    allow_design,
                    budget,
                    method == "model_numeric",
                )
                bills.append(ident)
                if "expression" in proposal:
                    proposed_expression = proposal["expression"]
                    break
                probe = accept_probe(proposal, probes, family, allow_design)
                channel = proposal.get("channel")
                if (
                    probe is None
                    or not isinstance(channel, str)
                    or channel not in COSTS
                    or COSTS[channel] > budget
                    or (method == "model_change" and channel != "change")
                    or (method == "model_numeric" and channel != "numeric")
                    or any(
                        item.probe.key == probe.key
                        and (item.channel == channel or item.channel == "numeric")
                        for item in history
                    )
                ):
                    continue
                observe(probe, channel, family, target, history)
                budget -= COSTS[channel]
            if proposed_expression is None:
                proposal, ident = ask(bank, family, probes, history, allow_design, 0)
                bills.append(ident)
                proposed_expression = proposal.get("expression")
            methods[method] = grade(
                family,
                target,
                test,
                history,
                proposed_expression,
                bills,
            )
    return {
        "family": family,
        "target": target,
        "fold": fold,
        "test": len(test),
        "methods": methods,
    }


def summarize(tracks):
    summary = {}
    for track in tracks:
        for method, scores in track["methods"].items():
            total = summary.setdefault(
                method,
                {
                    "paths": 0,
                    "replays": 0,
                    "cost": 0,
                    "numeric_calls": 0,
                    "designed": 0,
                    "legacy_rejected": 0,
                    "admitted_patches": 0,
                    "exact_patches": 0,
                    "legacy": Counter(),
                    "admit_patch": Counter(),
                    "verified": Counter(),
                },
            )
            total["paths"] += 1
            for key in (
                "replays",
                "cost",
                "numeric_calls",
                "designed",
                "legacy_rejected",
            ):
                total[key] += scores[key]
            total["admitted_patches"] += scores["proposal_fits"]
            patch = scores["admit_patch"]
            total["exact_patches"] += (
                patch["published"] == patch["queries"] - patch["undefined"]
                and patch["wrong"] == 0
            )
            for key in ("legacy", "admit_patch", "verified"):
                total[key].update(scores[key])
    return summary


def run(live=False, model=True):
    rows = json.loads(source.OUT.read_text())["rows"]
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_expression_repair",
            ordinary_limit=160,
        )
        if model
        else None
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = [
            pool.submit(evaluate, rows, family, target, fold, bank)
            for family, targets in TARGETS.items()
            for target, fold in product(targets, range(3))
        ]
        tracks = [job.result() for job in pending]
    result = {
        "model": model,
        "grammar": GRAMMAR,
        "tracks": tracks,
        "summary": summarize(tracks),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} new calculations tested across issuer splits", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()
    run(live=args.live, model=not args.no_model)
