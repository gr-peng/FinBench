"""Budgeted model nomination of portfolios that must preserve prior settlement coverage."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_migration import product_policy
from financial_choice_catalog_shocks import change
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_shared_budget import BUFFER, portfolio_assessor
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_priced_portfolio_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
ARMS = ("cold", "feedback")
PER_FAMILY = 4


def structural(products, historical, cap, premiums):
    by_name = {p.name: p for p in products}
    frequency = Counter()
    for policy in historical:
        _, paths = product_policy(policy, by_name, cap)
        for path in paths:
            frequency.update(path)
    rosters = [(), *((p,) for p in products), *combinations(products, 2)]
    ranked = sorted(rosters, key=lambda r: (-sum(frequency[p.name] / (1 + premiums[p.name]) for p in r),
                                            sum(premiums[p.name] for p in r), tuple(p.name for p in r)))
    return [tuple(p.name for p in group) for group in ranked[:3]]


def run_ranker(evaluate, names, portfolios):
    best = None
    valid = set()
    for portfolio in [(), *portfolios]:
        if portfolio in valid:
            continue
        valid.add(portfolio)
        covered, _, _ = evaluate(tuple(names[n] for n in portfolio), debit=True)
        if covered is not None:
            value = -sum(covered), len(portfolio), portfolio
            if best is None or value < best:
                best = value
    if best is None:
        raise ValueError("The unreserved portfolio should preserve the unchanged catalogue")
    return -best[0], len(valid - {()}), best[-1]


def fixtures():
    earlier = billing.load(PRIOR)["layout_results"]
    selected = Counter()
    for snapshot in holdout():
        if selected[snapshot.family] >= PER_FAMILY:
            continue
        previous = [earlier[snapshot.name]["arms"][key]["plan"] for key in ("fixed", *VERSIONS)]
        table = Worlds(snapshot)
        anchor = 0
        for policy in previous:
            mask, _ = table.check_plan(snapshot.offers, policy, min(snapshot.caps))
            anchor |= mask
        rng = Random(f"priced-portfolio:{snapshot.name}")
        premiums = {p.name: rng.randrange(1, 4) for p in snapshot.offers}
        assess = portfolio_assessor(snapshot, table, anchor, feedback=True, premiums=premiums, mixed=True)
        products = {p.name: p for p in snapshot.offers}
        baseline = structural(snapshot.offers, previous, min(snapshot.caps), premiums)
        known, _, _ = run_ranker(assess, products, baseline)
        universe = [*((name,) for name in products), *combinations(products, 2)]
        optimum, _, best = run_ranker(assess, products, universe)
        if known == optimum:
            continue
        selected[snapshot.family] += 1
        yield snapshot, products, previous, assess, baseline, optimum, premiums, best


def prompts():
    rows = {}
    for snapshot, names, historical, evaluate, baseline, _, premiums, _ in fixtures():
        _, failure, cap = evaluate(tuple(names[p] for p in baseline[0]), debit=True)
        public = {"quote": snapshot.quote.body, "paid_roles": {r: b for r, b in zip(
            snapshot.quote.required, snapshot.state, strict=True
        ) if b != UNKNOWN}, "offer_terms": [p.body for p in snapshot.offers], "historical_policies": historical,
                  "three_limits_with_buffer": [c + BUFFER for c in snapshot.caps], "seed_reservations": baseline[0],
                  "reservation_premiums": premiums,
                  "scope_replacements": {p.name: next(q.roles for q in change(snapshot, p.name, "scope_change")
                                                       if q.name == p.name) for p in snapshot.offers}}
        introduction = (
            "Nominate at most two portfolios over signed evidence. Output only JSON {\"portfolios\":[[\"product\"]]}. "
            "Each valid portfolio has at most TWO distinct product IDs from this quote. Each reservation costs its premium out "
            "of the first (shared cash) limit. The other two limits do not pay premiums. After a shock a reserved product "
            "can be bought on its original terms, still with cash and two other limits debited by its purchase price. "
            "Score is the number of certified scenarios: each of seven products can be individually withdrawn, get a "
            "+2 fee, or get the new scope listed; every pair can undergo any two of these changes simultaneously. Neither reservation "
            "spends anything in the other limits. The unchanged catalogue must still afford the historical promises. "
            "Historical policies define a union of successes over all binary assignments consistent with paid facts "
            "where their purchased facts suffice to certify a cheapest quote action. A quote tier needs mandatory roles "
            "and the weighted score; unqualified options pay skip plus their fee. The checker can spend on at most two "
            "orders including one possible branch on a paid bit. Propose a portfolio to maximize coverage. Data: "
        )
        prompt = introduction + json.dumps(public, separators=(",", ":"))
        rows[f"{snapshot.name}--cold"] = prompt
        detail = ("Seed has no observed failed scenario." if failure is None else
                  f"Exact verifier: seed fails scenario {json.dumps(failure)} at effective post-premium cap {cap}.")
        rows[f"{snapshot.name}--feedback"] = prompt + "\n" + detail
    return rows


def proposals(reply, available):
    try:
        value = json.loads(reply)
    except (TypeError, ValueError):
        return []
    if not isinstance(value, dict) or not isinstance(value.get("portfolios"), list):
        return []
    return [tuple(sorted(row)) for row in value["portfolios"][:2] if (
        isinstance(row, list) and len(row) <= 2 and all(type(p) is str and p in available for p in row)
        and len(row) == len(set(row))
    )]


def evaluate():
    if billing.load(INPUT) != prompts():
        raise ValueError("Frozen portfolio prompts changed")
    results, totals = {}, defaultdict(Counter)
    amount = 0.0
    for snapshot, offers, _, assessor, baseline, optimal, premiums, optimum_policy in fixtures():
        arm = {"structural": run_ranker(assessor, offers, baseline)}
        for tag in ARMS:
            response = billing.load(REPLIES / f"{snapshot.name}--{tag}.json")
            usage = response["usage"]
            amount += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
            arm[tag] = run_ranker(assessor, offers, [baseline[0], *proposals(response["text"], offers)])
        results[snapshot.name] = {"optimum": optimal, "arms": arm, "premiums": premiums,
                                  "optimum_policy": optimum_policy}
        for label, (coverage, tested, _) in arm.items():
            if coverage > optimal:
                raise ValueError("A verified candidate exceeded the enumerated portfolio frontier")
            totals[label].update(layouts=1, covered=coverage, checked=tested, optimum=optimal,
                                 matches=coverage == optimal, beats_structural=coverage > arm["structural"][0])
    return {"summary": totals, "layouts": results, "estimated_rmb": amount}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        REPLIES.mkdir(exist_ok=True)
        model = None
        for label, prompt in billing.load(INPUT).items():
            path = REPLIES / f"{label}.json"
            if not path.exists():
                if model is None:
                    model = Campus(FLASH)
                billing.save(path, model.complete(prompt, f"shared-portfolio-{label}", limit=260))
    else:
        report = evaluate()
        save_or_check(OUT, report, args.record)
        print(json.dumps(report["summary"]))
