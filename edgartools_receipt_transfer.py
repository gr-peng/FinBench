"""Use report evidence across real EdgarTools upgrades without assuming the newest answer wins."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

from campus_api import Campus, FLASH
import edgartools_release_panel as panel
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "edgartools_receipt_transfer.json"
ARCHIVE = RESULTS / "edgartools_receipt_transfer_responses.jsonl"
DEV = ("AAPL", "MET", "MSFT", "NVDA", "CSCO", "MCD", "INTC", "IBM", "GOOG", "XOM")
FILTERS = ("any", "matching_window", "unambiguous_window")
ORDERS = ("new", "old", "new_for_annual", "larger")
CONDITIONS = ("period_only", "duration", "full")
METHODS = ("routine", "active", "active_refetch", "active_audit")
ESCALATIONS = (0, 1, 3, 8)


@dataclass(frozen=True)
class Rule:
    gate: str
    preference: str


@dataclass(frozen=True)
class Comparison:
    row: dict
    old: dict
    new: dict

    @property
    def key(self):
        return self.row["accession"], self.row["period"], self.row["line"]

    @property
    def expected(self):
        return self.row["expected"]

    def available(self, condition):
        return tuple(
            Rule(gate, order)
            for gate, order in product(
                FILTERS[: CONDITIONS.index(condition) + 1], ORDERS
            )
        )

    def action(self, rule):
        accepted = [
            receipt["value"]
            for receipt in (self.old, self.new)
            if receipt["value"] is not None
            and (
                rule.gate == "any"
                or receipt["matching_windows"]
                and (
                    rule.gate == "matching_window" or self.row["in_scope_figures"] == 1
                )
            )
        ]
        if not accepted:
            return None
        order = rule.preference
        if order == "larger":
            return max(accepted)
        if (
            order == "new"
            or order == "new_for_annual"
            and self.row["period"] == "annual"
        ):
            return accepted[-1]
        return accepted[0]

    def public(self, reference, condition):
        def fields(receipt):
            result = {"amount_usd": receipt["value"]}
            if condition != "period_only":
                result["matching_durations_days"] = receipt["matching_windows"]
                result["other_durations_days"] = receipt["other_windows"]
            return result

        result = {
            "requested_period": self.row["period"],
            "old": fields(self.old),
            "new": fields(self.new),
            "verified_amount_usd": reference,
        }
        if condition == "full":
            result["number_of_distinct_amounts_in_requested_window"] = self.row[
                "in_scope_figures"
            ]
        return result


def loss(rule, cases, statements):
    wrong, missed = 0, 0
    for case in cases:
        if case.key not in statements:
            continue
        target = statements[case.key]
        chosen = case.action(rule)
        wrong += chosen is not None and chosen != target
        missed += chosen is None and target in (case.old["value"], case.new["value"])
    return wrong, missed


def compatible(cases, statements, condition):
    options = cases[0].available(condition)
    ranked = [(loss(rule, cases, statements), rule) for rule in options]
    best = min(score for score, _ in ranked)
    return tuple(rule for score, rule in ranked if score == best), best


def disagreement(case, rules):
    counts = Counter(case.action(rule) for rule in rules)
    return len(rules) - max(counts.values()), len(counts)


def audit_gap(case):
    represented = {
        receipt["value"]
        for receipt in (case.old, case.new)
        if receipt["matching_windows"]
    }
    return case.row["in_scope_figures"] > max(1, len(represented))


def acquire(cases, history, method, condition, budget):
    known = {} if method == "active_refetch" else dict(history)
    probes = []
    candidates, fit = compatible(cases, known, condition)
    for index in range(budget):
        pending = [case for case in cases if case.key not in known]
        if not pending:
            break
        challenges = (
            [
                case
                for case in pending
                if audit_gap(case)
                and any(case.action(rule) is not None for rule in candidates)
            ]
            if method == "active_audit" and condition == "full" and index == 0
            else []
        )
        if challenges:
            chosen = min(
                challenges, key=lambda case: bool(case.new["matching_windows"])
            )
        elif method == "routine":
            chosen = pending[0]
        else:
            chosen = max(pending, key=lambda case: disagreement(case, candidates))
            if disagreement(chosen, candidates)[0] == 0:
                break
        known[chosen.key] = chosen.expected
        probes.append(chosen.key)
        candidates, fit = compatible(cases, known, condition)
    return known, candidates, fit, probes


def consensus(case, rules):
    amounts = {case.action(rule) for rule in rules}
    return amounts.pop() if len(amounts) == 1 else None


def verified(case, value):
    if case.row["in_scope_figures"] != 1:
        return None
    return (
        value
        if any(
            receipt["matching_windows"] and receipt["value"] == value
            for receipt in (case.old, case.new)
        )
        else None
    )


def evaluate(cases, choose):
    scored = [(case, choose(case)) for case in cases]
    totals = Counter(
        correct=0, wrong=0, withheld=0, old_only=0, new_only=0, pool_missing=0
    )
    for case, amount in scored:
        if amount is None:
            totals["withheld"] += 1
        elif amount == case.expected:
            totals["correct"] += 1
            if amount == case.old["value"] and amount != case.new["value"]:
                totals["old_only"] += 1
            if amount == case.new["value"] and amount != case.old["value"]:
                totals["new_only"] += 1
        else:
            totals["wrong"] += 1
        totals["pool_missing"] += case.expected not in (
            case.old["value"],
            case.new["value"],
        )
    # Reading one original statement resolves one withheld report cell. The filing
    # being read is chosen without consulting its authoritative amount.
    withheld = sorted(
        (case for case, amount in scored if amount is None),
        key=lambda case: -case.row["in_scope_figures"],
    )
    totals["fallback"] = {
        budget: {
            "reads": min(budget, len(withheld)),
            "correct": totals["correct"] + min(budget, len(withheld)),
            "remaining_withheld": len(withheld) - min(budget, len(withheld)),
            "requested_statements": [list(case.key) for case in withheld[:budget]],
        }
        for budget in ESCALATIONS
    }
    return dict(totals)


def ordered(cases, rotation):
    return cases[rotation:] + cases[:rotation]


def pairs(rows, before, after):
    return tuple(
        Comparison(row, row["outputs"][before], row["outputs"][after]) for row in rows
    )


def model_rule(bank, cases, known, condition, prior):
    by_key = {case.key: case for case in cases}
    observation = {
        "previous_policy": rule_dict(prior) if prior else None,
        "available_checks": list(FILTERS[: CONDITIONS.index(condition) + 1]),
        "available_preferences": ORDERS,
        "current_examples": [
            by_key[key].public(reference, condition) for key, reference in known.items()
        ],
    }
    reply = bank.get(
        "Edit the persistent verification rule that selects between an older cached financial-report amount and a newer tool amount. "
        "A gate filters candidates, then preference chooses one remaining value. If every candidate fails the gate, it withholds. "
        "any permits every non-null amount. matching_window requires a reported fact in the requested duration. "
        "unambiguous_window also requires exactly one distinct filed amount in that duration. new_for_annual prefers new for annual and old for quarterly. "
        "If the real amount is absent, withholding is the correct action. Choose a rule that preserves coverage when the examples support it. "
        'Return only JSON {"gate":"matching_window","preference":"new"} using a listed gate and preference.\n'
        + json.dumps(observation, sort_keys=True, separators=(",", ":"))
    )
    text = (reply["text"] or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        proposal = json.loads(text)
    except json.JSONDecodeError:
        proposal = None
    rule = None
    if isinstance(proposal, dict) and set(proposal) == {"gate", "preference"}:
        candidate = Rule(proposal["gate"], proposal["preference"])
        if candidate in cases[0].available(condition):
            rule = candidate
    return rule, reply["billing_id"]


def rule_dict(rule):
    return {"gate": rule.gate, "preference": rule.preference}


def read_stream(rows_by_edge, condition, method, budget, rotation, bank=None):
    memory, history = {}, []
    prior = None
    for before, after, dev, holdout in rows_by_edge:
        # Rotate the fixed menu to control for which cases are shown first.
        dev = ordered(dev, rotation)
        known, options, fit, requested = acquire(dev, memory, method, condition, budget)
        if bank is None:
            prior, bill = options[0], None
        else:
            proposal, bill = model_rule(bank, dev, known, condition, prior)
            prior = proposal or prior
        row = {
            "from": before,
            "to": after,
            "reference_reads": len(requested),
            "probes": requested,
            "known_statements": len(known),
            "minimum_calibration_loss": fit,
            "rule": rule_dict(prior) if prior else None,
            "billing_id": bill,
            "compatible_rules": [rule_dict(r) for r in options],
            "point": evaluate(
                holdout, lambda case: case.action(prior) if prior else None
            ),
            "compiled": evaluate(holdout, lambda case: consensus(case, options)),
            "verified_point": evaluate(
                holdout,
                lambda case: verified(case, case.action(prior)) if prior else None,
            ),
            "verified_compiled": evaluate(
                holdout, lambda case: verified(case, consensus(case, options))
            ),
        }
        history.append(row)
        memory = known
    return {
        "method": method,
        "condition": condition,
        "budget": budget,
        "rotation": rotation,
        "model": bank is not None,
        "editions": history,
    }


def baselines(edges):
    return {
        after: {
            **{
                rule.gate
                + "/"
                + rule.preference: evaluate(holdout, lambda case: case.action(rule))
                for rule in holdout[0].available("full")
            },
            "agree": evaluate(
                holdout,
                lambda case: case.old["value"]
                if case.old["value"] == case.new["value"]
                else None,
            ),
            "largest_filed": evaluate(
                holdout, lambda case: case.row["maximum_in_scope"]
            ),
            "per_case_reference": evaluate(
                holdout,
                lambda case: case.expected
                if case.expected in (case.old["value"], case.new["value"])
                else None,
            ),
        }
        for _, after, _, holdout in edges
    }


def persistent_receipts(rows, revisions):
    """Keep approved amounts by immutable report cell, including across bad builds."""
    trajectories = {}
    for policy, budget in product(("latest", "carry"), (0, 1, 2, 4)):
        cache, official = {}, {}
        seed = revisions[0]
        initial = pairs(rows, seed, seed)
        for case in initial:
            amount = verified(case, case.old["value"])
            if amount is not None:
                cache[case.key] = seed, amount
        stages = []
        for before, after in zip(revisions, revisions[1:]):
            comparisons = pairs(rows, before, after)
            source = {}
            output = {}
            available = []
            for case in comparisons:
                if case.key in official:
                    output[case.key] = official[case.key]
                    source[case.key] = "prior_statement"
                    continue
                amount = verified(case, case.new["value"])
                if amount is not None:
                    cache[case.key] = after, amount
                approved = cache.get(case.key) if policy == "carry" else (after, amount)
                if approved is not None and approved[1] is not None:
                    output[case.key] = approved[1]
                    source[case.key] = approved[0]
                else:
                    available.append(case)
            # This ranking uses only observed ambiguity, and rotates no gold labels in.
            selected = sorted(
                available, key=lambda case: -case.row["in_scope_figures"]
            )[:budget]
            for case in selected:
                output[case.key] = official[case.key] = case.expected
                source[case.key] = "new_statement"
            scored = evaluate(comparisons, lambda case: output.get(case.key))
            stages.append(
                {
                    "version": after,
                    "sources": dict(Counter(source.values())),
                    "statement_reads": [case.key for case in selected],
                    "published_from_older_than_previous": sum(
                        origin in revisions
                        and revisions.index(origin) < revisions.index(before)
                        for origin in source.values()
                    ),
                    "score": {k: scored[k] for k in ("correct", "wrong", "withheld")},
                }
            )
        trajectories[f"{policy}/{budget}"] = stages
    return trajectories


def run(live=False, model=True, workers=1):
    fixture = json.loads(panel.OUT.read_text())
    dev = tuple(row for row in fixture["rows"] if row["ticker"] in DEV)
    holdout = tuple(row for row in fixture["rows"] if row["ticker"] not in DEV)
    edges = tuple(
        (before, after, pairs(dev, before, after), pairs(holdout, before, after))
        for before, after in zip(fixture["revisions"], fixture["revisions"][1:])
    )
    rotations = (0, len(dev) // 4, len(dev) // 2, 3 * len(dev) // 4)
    tracks = [
        read_stream(edges, condition, method, budget, rotation)
        for condition, method, budget, rotation in product(
            CONDITIONS, METHODS, (0, 1, 2, 4), rotations
        )
    ]
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="edgartools_receipt_transfer",
            ordinary_limit=140,
        )
        settings = tuple(
            product(CONDITIONS, ("routine", "active"), (2,), rotations)
        ) + tuple(product(("full",), ("active_audit",), (2,), rotations))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tracks.extend(
                pool.map(lambda s: read_stream(edges, *s, bank=bank), settings)
            )
    result = {
        "dev": sorted({r["ticker"] for r in dev}),
        "holdout": sorted({r["ticker"] for r in holdout}),
        "dev_cells": len(dev),
        "holdout_cells": len(holdout),
        "baselines": baselines(edges),
        "persistent": persistent_receipts(holdout, fixture["revisions"]),
        "persistent_all_issuers": persistent_receipts(
            fixture["rows"], fixture["revisions"]
        ),
        "tracks": tracks,
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(len(dev), len(holdout), len(tracks), "transfer streams", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
