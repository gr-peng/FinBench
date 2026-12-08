"""Bound the coverage achievable when premiums and evidence share cash."""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_shocks import SHOCKS, change, republish
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_reservation_shared_budget.json"
RESERVATION_LIMIT = 2
BUFFER = 1


def analyze(snapshot, history):
    table = Worlds(snapshot)
    protected = 0
    limit = min(snapshot.caps)
    for label in ("fixed", *VERSIONS):
        region, _ = table.check_plan(snapshot.offers, history[label]["plan"], limit)
        protected |= region
    return optimize_portfolios(snapshot, table, protected)


def optimize_portfolios(snapshot, table, protected):
    products = snapshot.offers
    evaluate = portfolio_assessor(snapshot, table, protected)

    best = {"separate": None, "shared": None}
    counts = Counter()
    for size in range(RESERVATION_LIMIT + 1):
        for holds in combinations(products, size):
            names = tuple(p.name for p in holds)
            for key, debit in (("separate", False), ("shared", True)):
                result = evaluate(holds, debit=debit)
                if result is None:
                    counts[f"{key}_exclude_unchanged"] += 1
                    continue
                score = (-sum(result), size, names)
                if best[key] is None or score < best[key][0]:
                    best[key] = score, result
    if any(best[k] is None for k in best):
        raise ValueError("The unchanged historical catalogue lost its unreserved reference")
    data = {policy: {"single": vals[1][0], "joint": vals[1][1], "reserved": vals[0][2]} for policy, vals in best.items()}
    data["no_reserve"] = dict(zip(("single", "joint"), evaluate((), debit=True), strict=True))
    return {"coverage": data, "rejected_portfolios": dict(counts)}


def portfolio_scenarios(snapshot, *, mixed=False):
    products = snapshot.offers
    single = tuple(((shock, p.name), change(snapshot, p.name, shock)) for p in products for shock in SHOCKS)
    if not mixed:
        joint = tuple((("double_withdrawal", *(p.name for p in pair)), tuple(p for p in products if p not in pair))
                      for pair in combinations(products, 2))
        return single, joint
    alternatives = {(key[1], key[0]): next((p for p in menu if p.name == key[1]), None) for key, menu in single}
    cases = []
    for first, later in combinations(products, 2):
        for a, b in product(SHOCKS, repeat=2):
            changed = {first.name: alternatives[first.name, a], later.name: alternatives[later.name, b]}
            menu = tuple(changed.get(p.name, p) for p in products if changed.get(p.name, p) is not None)
            cases.append((("joint", a, first.name, b, later.name), menu))
    return single, tuple(cases)


def semantic_menu(products, unknown, cap):
    cheapest = {}
    for offer in products:
        scope = unknown.intersection(offer.roles)
        if scope and offer.fee <= cap:
            cheapest[scope] = min(cheapest.get(scope, offer.fee), offer.fee)
    return tuple(sorted((tuple(sorted(scope)), fee) for scope, fee in cheapest.items() if not any(
        scope < other and pay <= fee for other, pay in cheapest.items()
    )))


def portfolio_assessor(snapshot, table, protected, *, feedback=False, premiums=None, mixed=False,
                       semantic=True, counts=None, outcomes=False):
    products = snapshot.offers
    single, joint = portfolio_scenarios(snapshot, mixed=mixed)

    unknown = frozenset(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit == UNKNOWN)

    @cache
    def identified(menu, cap):
        if counts is not None:
            counts["proofs"] += 1
        return table.possible(menu, cap, protected)

    @cache
    def quotient(terms, cap):
        canonical = tuple(Product(f"scope-{i}", "aggregate", roles, fee) for i, (roles, fee) in enumerate(terms))
        return identified(canonical, cap)

    @cache
    def reduced(menu, cap):
        return quotient(semantic_menu(menu, unknown, cap), cap)

    def possible(menu, cap):
        if counts is not None:
            counts["requests"] += 1
        return reduced(menu, cap) if semantic else identified(menu, cap)

    def guarded(menu, cap, holds):
        return possible(republish(holds, menu), cap)

    def evaluate(holds, *, debit):
        cash, ordinary, premium = (value + BUFFER for value in snapshot.caps)
        if debit:
            cash -= len(holds) if premiums is None else sum(premiums[p.name] for p in holds)
        cap = min(cash, ordinary, premium)
        if cash < 0 or not possible(products, cap):
            return (None, ("unchanged",), cap) if feedback else None
        if not feedback:
            if outcomes:
                return tuple(tuple(guarded(menu, cap, holds) for _, menu in cases) for cases in (single, joint))
            return tuple(sum(guarded(menu, cap, holds) for _, menu in cases) for cases in (single, joint))
        failures = [[], []]
        for i, cases in enumerate((single, joint)):
            failures[i] = [shock for shock, menu in cases if not guarded(menu, cap, holds)]
        result = tuple(len(arms) - len(missed) for arms, missed in zip((single, joint), failures, strict=True))
        first_missed = next((f[0] for f in failures if f), None)
        return result, first_missed, cap

    return evaluate


def run():
    prior = billing.load(PRIOR)["layout_results"]
    totals, cases = defaultdict(Counter), {}
    for snapshot in holdout():
        result = analyze(snapshot, prior[snapshot.name]["arms"])
        cases[snapshot.name] = result
        for arm, data in result["coverage"].items():
            totals[arm].update(single=data["single"], joint=data["joint"], layouts=1,
                               reservations=len(data.get("reserved", ())))
        totals["checks"].update(result["rejected_portfolios"])
    return {"summary": totals, "layouts": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = run()
    save_or_check(OUT, data, args.record)
    print(json.dumps(data["summary"]))
