"""Compare Flash variable ordering with deterministic orders on capacity-limited prefixes."""

import argparse
import json
from collections import Counter

from campus_api import FLASH, Campus, cost
from finch_symbolic_exposure import DiagramCapacity
from financial_choice_aggregate_stress_native import TRACES as PREFIXES
from financial_choice_aggregate_stress_native import panel
from financial_choice_aggregate_tail_native import TRACES as REFERENCE
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_bundle_symbolic_experiment import evaluate
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_BUNDLE_TAIL
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

CAPACITY = 250000
OUT = ROOT / "financial_choice_bundle_symbolic_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"


def inputs():
    frozen = billing.load(ROOT / "financial_choice_bundle_symbolic_experiment_250000_minimum.json")
    prefixes = {row["episode"]: row["modes"][RETRY_MENU_ADVANCE] for row in billing.load(PREFIXES)
                if row["episode"].endswith("--live")}
    reference = {row["episode"]: row["modes"][RETRY_MENU_BUNDLE_TAIL] for row in billing.load(REFERENCE)}
    for case in panel():
        if frozen["cases"].get(case.name, {}).get("status") != "capacity":
            continue
        prefix = prefixes[case.name]
        known, _ = terminal_evidence(case, prefix)
        quote = case.bundle.quote
        unseen = [role for role in quote.required if role not in known]
        positions = {role: quote.required.index(role) for role in unseen}
        tiers = [(option.name, tier) for option in quote.choices for tier in option.tiers]
        meta = [[action, tier.price, tier.floor] for action, tier in tiers]
        facts = [[i, [tier.weights[positions[role]] for _, tier in tiers],
                  [int(role in tier.mandatory) for _, tier in tiers]] for i, role in enumerate(unseen)]
        products = [[fee, [i for i, role in enumerate(unseen) if role in roles]]
                    for _, kind, roles, fee in case.phases[-1].catalog if kind == "aggregate"]
        public = dict(tiers=meta, roles=facts, bundles=products)
        prompt = (
            "Propose an ordering of Boolean variables for a reduced ordered BDD. The goal is a small graph "
            "representing whether a tiered quote action is a minimum-price choice. Compilation combines "
            "weighted threshold predicates, then projects to variables present in priced evidence bundles. "
            "Each tier is [action, price, minimum points]. Each role is [ID, points by tier, mandatory bits by tier]. "
            "Each bundle is [price, IDs revealed by purchase]. IDs are zero-based and all listed variables are unknown. "
            "Output ONLY a JSON array of all the IDs in your chosen order, each exactly once. "
            + json.dumps(public, separators=(",", ":"))
        )
        yield case, prefix, reference[case.name], unseen, facts, prompt


def parse(raw, width, *, complete_prefix=False):
    try:
        order = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(order, list) or any(type(i) is not int for i in order):
        return None
    expected, actual = set(range(width)), set(order)
    if not order or len(actual) != len(order) or not actual <= expected:
        return None
    if actual == expected or complete_prefix:
        return order + sorted(expected - actual)
    return None


def replay(*, complete_prefix=False):
    results, summary = {}, Counter()
    amount = 0.0
    for case, prefix, incumbent, unseen, facts, prompt in inputs():
        if billing.load(INPUT)[case.name] != prompt:
            raise ValueError("A frozen ordering prompt changed")
        raw = billing.load(REPLIES / f"{case.name}.json")
        use = raw["usage"]
        amount += cost(use["prompt_tokens"], use["completion_tokens"], FLASH)
        proposed = parse(raw["text"], len(unseen), complete_prefix=complete_prefix)
        signature = [row[0] for row in sorted(facts, key=lambda row: tuple(zip(row[2], row[1], strict=True)))]
        weight = [row[0] for row in sorted(facts, key=lambda row: (-sum(row[2]), -sum(row[1]), row[0]))]
        results[case.name] = details = {}
        orders = {"public_signature": signature, "public_weight": weight, "flash": proposed}
        for label, order in orders.items():
            if order is None:
                details[label] = {"status": "format"}
                summary[f"{label}_format"] += 1
                continue
            try:
                report = evaluate(case, prefix, incumbent, CAPACITY, minimum=True, order=tuple(unseen[i] for i in order))
            except DiagramCapacity:
                report = {"status": "capacity"}
            details[label] = report
            summary[f"{label}_{report['status']}"] += 1
        summary["cases"] += 1
        measured = [v for v in details.values() if v["status"] == "evaluated"]
        semantic = {(v["worlds"], v["protected"], v["covered"], tuple(v["plan"]), v["correct"]) for v in measured}
        if len(semantic) > 1:
            raise ValueError(f"Variable ordering changed certification semantics for {case.name}")
    return {"summary": dict(summary), "cases": results, "estimated_rmb": amount}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--complete-prefix", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, {case.name: prompt for case, *_, prompt in inputs()})
    elif args.live:
        REPLIES.mkdir(exist_ok=True)
        client = None
        for name, prompt in billing.load(INPUT).items():
            path = REPLIES / f"{name}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(prompt, f"bundle-symbolic-order-{name}", limit=260))
    else:
        report = replay(complete_prefix=args.complete_prefix)
        output = OUT.with_name(f"{OUT.stem}_prefix.json") if args.complete_prefix else OUT
        if args.record:
            billing.save(output, report)
        elif report != billing.load(output):
            raise ValueError("Frozen Flash ordering replay changed")
        print(json.dumps(report["summary"]))
