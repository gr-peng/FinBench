"""Measure scope-based proof memoization against SKU-specific memoization."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_reservation_shared_budget import portfolio_assessor
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_portfolio_proof_cache.json"


def run():
    old = billing.load(PRIOR)["layout_results"]
    totals, layouts = defaultdict(Counter), {}
    for snapshot in holdout():
        prior = old[snapshot.name]["arms"]
        table = Worlds(snapshot)
        required = 0
        for label in ("fixed", *VERSIONS):
            condition, _ = table.check_plan(snapshot.offers, prior[label]["plan"], min(snapshot.caps))
            required |= condition
        rng = Random(f"priced-portfolio:{snapshot.name}")
        fees = {p.name: rng.randrange(1, 4) for p in snapshot.offers}
        candidates = ((), *[(p,) for p in snapshot.offers], *combinations(snapshot.offers, 2))
        raw, reusable = Counter(), Counter()
        original = portfolio_assessor(snapshot, table, required, premiums=fees, mixed=True, semantic=False,
                                      counts=raw, outcomes=True)
        reduced = portfolio_assessor(snapshot, table, required, premiums=fees, mixed=True, semantic=True,
                                     counts=reusable, outcomes=True)
        for portfolio in candidates:
            for shared in (False, True):
                if original(portfolio, debit=shared) != reduced(portfolio, debit=shared):
                    raise ValueError(f"{snapshot.name} weakened a retained-outcome result after scope canonicalization")
        totals["sku"].update(raw)
        totals["scope"].update(reusable)
        totals["cases"].update(layouts=1, portfolios=2 * len(candidates))
        layouts[snapshot.name] = {"sku": raw, "scope": reusable}
    return {"summary": totals, "layouts": layouts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["summary"]))
