"""Test whether a frozen ranking rule reduces route proofs on new contract families."""

import argparse
import json
from collections import Counter, defaultdict

from campus_api import FLASH, Campus, cost
from finch_symbolic_exposure import DiagramCapacity
from financial_choice_aggregate_frontier_native import panel as source_layouts
from financial_choice_aggregate_stress_native import TRACES as PREFIXES
from financial_choice_aggregate_stress_native import panel as source_cases
from financial_choice_budget_terminal_experiment import terminal_evidence
from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_ADVANCE
from financial_choice_route_rank import FEATURES, RouteFeatures, route_rank, weight_vector
from financial_choice_route_transfer_panel import Snapshot, holdout, renamed
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_route_transfer.json"
SOURCE = OUT.with_name(f"{OUT.stem}_source.json")
INPUT = OUT.with_name(f"{OUT.stem}_model_input.json")
REPLIES = ROOT / f"{OUT.stem}_model_replies"
RULES = OUT.with_name(f"{OUT.stem}_rules.json")
CAPACITY = 250000
LIMITS = (1, 2, 4)


def training():
    cases = {case.name: case for case in source_cases() if case.name.endswith("--live")}
    for row in billing.load(PREFIXES):
        if row["episode"] not in cases:
            continue
        old = row["modes"][RETRY_MENU_ADVANCE]
        if old["correct"]:
            continue
        case = cases[row["episode"]]
        phase, quote, last = case.phases[-1], case.bundle.quote, old["chain"][-1]
        if last["reference_menu"][1] != "compatible":
            continue
        known, rates = terminal_evidence(case, old)
        state = tuple(value if role in known else UNKNOWN for role, value in zip(quote.required, phase.after, strict=True))
        paid = {p[0] for p in last["purchases"]}
        ordinary = phase.ordinary - sum(p[3] for p in last["purchases"]) - sum(
            fee for _, channel, fee in last["verification_debits"] if channel == "base"
        )
        premium = case.premium - sum(p[3] for step in old["chain"] for p in step["purchases"])
        cash = case.ceiling - old["total_fee"]
        offers = tuple(Product(*p) for p in phase.catalog if p[1] == "aggregate" and p[0] not in paid)
        yield Snapshot(case.name, "filing", quote, case.choices, state, rates, offers, (cash, ordinary, premium))
    seen = set()
    for case in source_layouts():
        q = case.bundle.quote
        if q.name in seen or not case.name.endswith("--live"):
            continue
        seen.add(q.name)
        phase = case.phases[0]
        yield Snapshot(q.name, "finite", q, case.choices, (UNKNOWN,) * len(q.required), phase.coverage,
                       tuple(Product(*offer) for offer in phase.catalog), (case.ceiling, phase.ordinary, case.premium))


def compile_snapshot(snapshot):
    return SymbolicBundles(snapshot.quote, snapshot.actions, snapshot.state, max_nodes=CAPACITY, minimum=True)


def pair_examples():
    examples, counts = [], Counter()
    for snapshot in training():
        try:
            planner = compile_snapshot(snapshot)
            anchor, routes, scopes = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
            reference = planner.support(frozenset().union(*(scopes[p.name] for p in anchor)))
            evaluated = [(route, planner.route_value(route, scopes, reference)) for route in routes if route]
        except DiagramCapacity:
            counts["capacity"] += 1
            continue
        regular = [pair for pair in evaluated if pair[1] is not None]
        if not regular:
            continue
        best, result = min(regular, key=lambda pair: pair[1])
        if result[0] == 0:
            continue
        # Include the incumbent and plausible equal-budget alternatives, retaining protected-set failures.
        features = RouteFeatures(snapshot.quote, snapshot.state, snapshot.rates, snapshot.caps)
        others = sorted((p for p in evaluated if p[1] is None or p[1][:2] != result[:2]),
                        key=lambda p: (p[0] != anchor, sum(q.fee for q in p[0]), tuple(q.name for q in p[0])))
        for route, value in others[:3]:
            if features(best) == features(route):
                continue
            examples.append(dict(origin=snapshot.name, family=snapshot.family, better=features(best), worse=features(route),
                                 success_gain=(None if value is None else round((value[0] - result[0]) / planner.worlds, 6)),
                                 retains_old=value is not None))
        counts[snapshot.family] += 1
    return {"contrasts": examples, "compiled_positive": dict(counts)}


def score(features, rule):
    return round(sum(x * w for x, w in zip(features, rule, strict=True)), 8)


def fit(examples):
    deltas = [tuple(a - b for a, b in zip(p["better"], p["worse"], strict=True)) for p in examples]

    def preference(rule):
        margins = [score(d, rule) for d in deltas]
        return sum(m > 0 for m in margins), sum(max(-1, min(1, m)) for m in margins), -sum(abs(w) for w in rule)

    rule = [0] * len(FEATURES)
    for _ in range(4):
        for i in range(len(rule)):
            rule[i] = max(range(-4, 5), key=lambda w: preference((*rule[:i], w, *rule[i + 1:])))
    return tuple(rule)


def prompts(rows):
    intro = (
        "You design a reusable ranking rule for an agent harness that buys paid information from a signed catalogue. "
        "Given a new contract and remaining budget, candidate orders are ranked by the sum of your weights times "
        "their features. A symbolic checker then examines only the highest ranked non-incumbent orders, discarding "
        "any order whose cover misses a compatible world with an existing successful settlement. "
        "The features in order are fresh scope fraction, fraction of weight in live unsettled quote tiers, "
        "fraction of remaining mandatory roles, fraction of live tiers whose unknown roles are all in the order, "
        "fraction of unavailable-by-single-read roles covered, order price divided by remaining budget, "
        "first bundle's fraction of live tier weight, and duplicate-observation fraction. "
        "Output only a JSON object with these keys assigning integers from -8 to 8. Keys: "
        + json.dumps(FEATURES) + ". Prefer coverage first and total tool spend second."
    )
    # Prompts contain no held-out layout or names from the source trajectories.
    paired = [[r["better"], r["worse"], r["success_gain"], r["retains_old"]] for r in rows]
    return {"flash_prior": intro, "flash_from_traces": intro + " Source contrasts [better features, worse features, "
            "coverage gain when both retain, whether worse retained]: " + json.dumps(paired, separators=(",", ":"))}


def ranker(snapshot, rule):
    features = RouteFeatures(snapshot.quote, snapshot.state, snapshot.rates, snapshot.caps)
    return route_rank(features, rule)


def compare(snapshot, rules):
    planner = compile_snapshot(snapshot)
    old, routes, scopes = planner.route_choices(snapshot.offers, snapshot.caps, snapshot.rates)
    retained = planner.support(frozenset().union(*(scopes[p.name] for p in old)))
    base = planner.route_value(old, scopes, retained)
    full = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
    full_value = planner.route_value(full[1], scopes, retained)
    count = sum(bool(r) and r != old for r in routes)
    rows = {"reference": base, "all": full_value}
    decisions = {}
    for label, rule in rules.items():
        for limit in LIMITS:
            policy = f"{label}/{limit}"
            _, route, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates,
                                          shortlist=limit, rank=ranker(snapshot, rule))
            value = planner.route_value(route, scopes, retained)
            if value is None or value[:2] < full_value[:2]:
                raise ValueError("A shortlisted order escaped the full protected frontier")
            rows[policy] = value
            decisions[policy] = {"route": value[2], "score": value[:2], "occurring": min(limit, count)}
    values = {label: value[:2] for label, value in rows.items()}
    return dict(worlds=planner.worlds, protected=-base[0], choices=count, values=values, decisions=decisions)


def experiment(rules):
    results, family = {}, defaultdict(lambda: defaultdict(Counter))
    for snapshot in holdout():
        original = compare(snapshot, rules)
        alias = compare(renamed(snapshot), rules)
        if original["values"] != alias["values"] or alias["choices"] != original["choices"]:
            raise ValueError(f"{snapshot.name} varied with equivalent tool labels or order")
        results[snapshot.name] = original
        worlds = original["worlds"]
        for arm, (negative, fee) in original["values"].items():
            count = family[snapshot.family][arm]
            count.update(layouts=1, coverage=-negative / worlds, fee=fee / worlds,
                         exact=(negative, fee) == original["values"]["all"],
                         gains=negative < original["values"]["reference"][0])
    return json.loads(json.dumps({"families": family, "layout_results": results}))


HAND = {"low_price": (0, 0, 0, 0, 0, -1, 0, 0), "wide_scope": (3, 0, 0, 0, 1, -1, 0, 0),
        "tier_structure": (0, 3, 2, 2, 0, -2, 1, -1)}


def trained_rules(with_model):
    data = billing.load(SOURCE)
    rows = data["contrasts"]
    rules = {**HAND, "fit_from_traces": fit(rows)}
    usage = 0.0
    if with_model:
        for label in billing.load(INPUT):
            raw = billing.load(REPLIES / f"{label}.json")
            rules[label] = weight_vector(json.loads(raw["text"]))
            tokens = raw["usage"]
            usage += cost(tokens["prompt_tokens"], tokens["completion_tokens"], FLASH)
    return rules, usage


def save_or_check(path, result, record):
    result = json.loads(json.dumps(result))
    if record:
        billing.save(path, result)
    elif result != billing.load(path):
        raise ValueError(f"Frozen artifact changed: {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        source = pair_examples()
        billing.save(SOURCE, json.loads(json.dumps(source)))
        billing.save(INPUT, prompts(source["contrasts"]))
        print({k: len(v) if isinstance(v, list) else v for k, v in source.items()})
    elif args.live:
        REPLIES.mkdir(exist_ok=True)
        client = None
        for label, prompt in billing.load(INPUT).items():
            path = REPLIES / f"{label}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(prompt, f"bundle-route-transfer-{label}", limit=512))
    else:
        rules, usage = trained_rules(not args.deterministic)
        result = experiment(rules)
        result["estimated_rmb"] = usage
        output = OUT.with_name(f"{OUT.stem}_deterministic.json") if args.deterministic else OUT
        save_or_check(output, result, args.record)
        if not args.deterministic:
            save_or_check(RULES, {label: dict(zip(FEATURES, rule, strict=True)) for label, rule in rules.items()}, args.record)
        aggregated = defaultdict(Counter)
        for counts in result["families"].values():
            for arm, stats in counts.items():
                aggregated[arm].update(stats)
        print(json.dumps({k: v for k, v in aggregated.items() if k in ("reference", "all") or k.endswith("/2")}))
