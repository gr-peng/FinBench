"""Compare two Flash proposals with and without one verified failure witness."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations

from campus_api import FLASH, Campus, cost
from financial_choice_catalog_migration import historical_support, policy_support, product_policy
from financial_choice_catalog_model import SAMPLE_ORDINALS, examples
from financial_choice_catalog_shocks import OUT as ORACLE
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_feedback.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
ARMS = ("cold", "feedback")
EXTRA_LIMIT = 2


def setup(snapshot, historical):
    planner = compile_snapshot(snapshot)
    paid = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
    protected = historical_support(planner, snapshot.offers, historical, min(snapshot.caps), paid)
    return planner, protected, paid


def structural_candidates(snapshot, historical, offers, paid):
    original = {p.name: p for p in snapshot.offers}
    scopes = []
    for policy in historical:
        _, paths = product_policy(policy, original, min(snapshot.caps))
        scopes.extend(set(role for name in path for role in original[name].roles) - set(paid) for path in paths)
    cap = min(snapshot.caps) + EXTRA_LIMIT
    orders = [(), *((p,) for p in offers if p.fee <= cap)]
    orders.extend((a, b) for a, b in combinations(offers, 2) if a.fee + b.fee <= cap)

    def rank(order):
        seen = {role for p in order for role in p.roles}
        overlap = [len(s & seen) / max(1, len(s)) for s in scopes]
        return -min(overlap), -sum(overlap), sum(p.fee for p in order), tuple(p.name for p in order)

    return [{"fixed": [p.name for p in order]} for order in sorted(orders, key=rank)[:3]]


def witness(planner, root):
    if root == 0:
        return None
    diagram = planner.diagram
    values = [bit if bit != UNKNOWN else 0 for bit in planner.certificate.fixed]
    while root > 1:
        i, low, high = diagram.nodes[root]
        values[i] = 0 if low else 1
        root = low or high
    return dict(zip(planner.certificate.quote.required, values, strict=True))


def cohort(*, hard=False):
    if not hard:
        yield from examples()
        return
    candidates = billing.load(ORACLE)["layouts"]
    for snapshot, shock, history, offered in examples(None):
        if int(snapshot.name.rsplit("-", 1)[1]) in SAMPLE_ORDINALS:
            continue
        row = candidates[snapshot.name][shock]
        minimum = (0 if row["barrier"] == "none" else row["additional_limit"])
        if minimum is None or minimum > EXTRA_LIMIT:
            continue
        planner, protected, paid = setup(snapshot, history)
        structural = structural_candidates(snapshot, history, offered, paid)
        bound = evaluate_plans(planner, protected, {p.name: p for p in offered}, structural, min(snapshot.caps))
        if bound["added_limit"] != minimum:
            yield snapshot, shock, history, offered


def prompts(*, hard=False):
    output = {}
    for snapshot, shock, history, offered in cohort(hard=hard):
        planner, old, paid = setup(snapshot, history)
        options = {p.name: p for p in offered}
        seed = structural_candidates(snapshot, history, offered, paid)[0]
        current = policy_support(planner, seed, options, min(snapshot.caps) + EXTRA_LIMIT)
        failure = planner.diagram.intersect(old, planner.diagram.negate(current))
        example = witness(planner, failure)
        common = (
            "Propose at most two alternative procurement policies for this contract, priced over the NEW catalogue. "
            'Return JSON with just a policies array. A policy is either {"fixed":["product",...]}, '
            'or {"first":"prod", "condition":"role", "no":null, "yes":"other-product"}. '
            "There can be at most two purchases on any path and any test must be revealed by the first order. "
            "Each price listed is a product fee and debits all three caps; each cap may be raised by at most two ticks. "
            "Eligible action cost is its cheapest qualifying tier, otherwise skip price plus the option fee. "
            "A tier needs every mandatory role and at least floor weighted points in required role order. "
            "The historical policies use original terms; the goal is to certify a cheapest authorized action in each "
            "compatible world in which any historical policy can certify one. A policy can stop early if certified. "
            "Do not predict feasibility in prose. Submit valid orders that the verifier can try. "
        )
        context = {"quote": snapshot.quote.body, "historical": history, "old_products": [p.body for p in snapshot.offers],
                   "new_products": [p.body for p in offered], "caps": snapshot.caps, "already_paid": {
                       r: bit for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if r in paid
                   }, "authorized_actions": snapshot.actions, "first_proposal": seed}
        shared = common + "\n" + json.dumps(context, separators=(",", ":"))
        if example is None:
            note = "The verifier found no historical settlement lost by the first proposal at its permitted cost."
        else:
            note = ("The verifier found this hypothetical compatible binary world. A historical policy can certify an "
                    "authorized action here and the first proposal cannot certify one from its own paid observations. "
                    "The values are a counterexample only, never a forecast or evidence. " + json.dumps(example, sort_keys=True))
        name = f"{snapshot.name}-{shock}"
        output[f"{name}--cold"] = shared
        output[f"{name}--feedback"] = shared + "\n" + note
    return output


def evaluate_plans(planner, old, options, proposals, minimum):
    best = None
    valid = 0
    seen = set()
    for candidate in proposals:
        try:
            guard, paths = product_policy(candidate, options, minimum + EXTRA_LIMIT)
        except ValueError:
            continue
        if (guard, paths) in seen:
            continue
        seen.add((guard, paths))
        valid += 1
        necessary = max(sum(options[p].fee for p in path) for path in paths)
        extra = max(0, necessary - minimum)
        found = policy_support(planner, candidate, options, minimum + extra)
        if planner.diagram.intersect(old, planner.diagram.negate(found)) == 0:
            achieved = (extra, -planner.count(found))
            if best is None or achieved < best:
                best = achieved
    return {"valid": valid, "certified": best is not None, "added_limit": best[0] if best is not None else None}


def suggestions(reply):
    try:
        decoded = json.loads(reply)
    except (TypeError, ValueError):
        return []
    if not isinstance(decoded, dict) or not isinstance(decoded.get("policies"), list):
        return []
    return decoded["policies"][:2]


def evaluate(input_path=INPUT, replies=REPLIES, *, hard=False):
    if billing.load(input_path) != prompts(hard=hard):
        raise ValueError("Frozen model inputs changed")
    oracle = billing.load(ORACLE)["layouts"]
    totals, rows = defaultdict(Counter), {}
    amount = 0.0
    for snapshot, shock, history, offered in cohort(hard=hard):
        name = f"{snapshot.name}-{shock}"
        row = oracle[snapshot.name][shock]
        planner, old, paid = setup(snapshot, history)
        options = {p.name: p for p in offered}
        structural = structural_candidates(snapshot, history, offered, paid)
        actual_limit = min(snapshot.caps)
        expected = (0 if row["barrier"] == "none" else row["additional_limit"])
        seed_passes = evaluate_plans(planner, old, options, structural[:1], actual_limit)["certified"]
        results = {"structural": evaluate_plans(planner, old, options, structural, actual_limit)}
        for arm in ARMS:
            raw = billing.load(replies / f"{name}--{arm}.json")
            use = raw["usage"]
            amount += cost(use["prompt_tokens"], use["completion_tokens"], FLASH)
            candidates = suggestions(raw["text"])
            checked = [structural[0], *candidates]
            results[arm] = dict(evaluate_plans(planner, old, options, checked, actual_limit), proposed=len(candidates))
        rows[name] = results
        for arm, result in results.items():
            totals[arm].update(cases=1, valid=result["valid"], certified=result["certified"],
                               minimum=result["certified"] and result["added_limit"] == expected,
                               proposed=result.get("proposed", 0), recovered_seed_failure=result["certified"] and not seed_passes)
    return {"summary": totals, "cases": rows, "estimated_rmb": amount}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--hard", action="store_true")
    args = parser.parse_args()
    output = OUT.with_name(f"{OUT.stem}_hard.json") if args.hard else OUT
    input_path = output.with_name(f"{output.stem}_input.json")
    replies = ROOT / f"{output.stem}_replies"
    if args.prepare:
        save_or_check(input_path, prompts(hard=args.hard), True)
    elif args.live:
        replies.mkdir(exist_ok=True)
        api = None
        for name, prompt in billing.load(input_path).items():
            path = replies / f"{name}.json"
            if not path.exists():
                if api is None:
                    api = Campus(FLASH)
                billing.save(path, api.complete(prompt, f"{output.stem}-{name}", limit=360))
    else:
        report = evaluate(input_path, replies, hard=args.hard)
        save_or_check(output, report, args.record)
        print(json.dumps(report["summary"]))
