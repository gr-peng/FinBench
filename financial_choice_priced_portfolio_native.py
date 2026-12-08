"""Replay discriminating mixed-shock witnesses of the priced portfolio pilot."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks import republish
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_shared_budget import BUFFER, portfolio_scenarios
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_shared_portfolio_model import OUT as MODEL
from financial_choice_shared_portfolio_model import fixtures
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = MODEL.with_name(f"{MODEL.stem}_native.json")


def requests():
    frozen = billing.load(MODEL)["layouts"]
    for index, (snapshot, products, previous, _, _, _, premiums, optimum) in enumerate(fixtures()):
        table = Worlds(snapshot)
        prior_cap = min(snapshot.caps)
        required = 0
        for old in previous:
            mask, _ = table.check_plan(snapshot.offers, old, prior_cap)
            required |= mask
        if not required:
            continue
        prefix = {r: 1 for r, value in zip(snapshot.quote.required, snapshot.state, strict=True) if value != UNKNOWN}
        original = tuple(p.body for p in snapshot.offers)
        selected = frozen[snapshot.name]["arms"]
        proposals = {arm: tuple(row[-1]) for arm, row in selected.items()}
        proposals["oracle"] = optimum
        cash, ordinary, premium = (b + BUFFER for b in snapshot.caps)

        def feasible(names, menu):
            expense = sum(premiums[n] for n in names)
            if expense > cash:
                return False
            offered = republish(tuple(products[n] for n in names), menu)
            return table.possible(offered, min(cash - expense, ordinary, premium), required)

        single, pairs = portfolio_scenarios(snapshot, mixed=True)
        both = (*single, *pairs)
        witness = next(((label, menu) for label, menu in both
                        if not feasible(proposals["structural"], menu) and feasible(optimum, menu)), None)
        if witness is None:
            continue
        truth = table.worlds[(required & -required).bit_length() - 1]
        _, catalogue = witness
        phase = Phase("settle", ordinary + len(prefix), tuple(p.body for p in catalogue),
                      (1,) * len(snapshot.quote.required), truth, coverage=prefix)
        bundle = bundle_for(snapshot.quote, tuple(DIALECTS)[index % len(DIALECTS)])
        history = {"cap": prior_cap, "prefix": list(prefix), "policies": previous}
        for arm, holds in proposals.items():
            episode = Episode(snapshot.name, bundle, snapshot.family, prefix, snapshot.actions,
                              premium, cash - ordinary, (phase,), demand="demand_fixed", defer_aggregate=True,
                              catalogue_history=history, initial_catalogue=original, reserved_products=holds,
                              reservation_terms={"premium": 1, "ttl": 1, "cap": sum(premiums[n] for n in holds),
                                                 "shared_cash": True, "premiums": premiums})
            yield arm, episode, feasible(holds, catalogue), required.bit_count()


def run():
    work = {(episode.name, arm): (episode, expected, number) for arm, episode, expected, number in requests()}
    rows = []
    with TemporaryDirectory(prefix="priced-repair-witness-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def by_dialect(dialect):
            return [dict(row, arm=arm) for arm in ("structural", "cold", "feedback", "oracle")
                    for row in dialect_replay(Path(scratch) / f"{dialect}-{arm}", dialect, [
                        episode for (_, label), (episode, _, _) in work.items()
                        if episode.bundle.dialect == dialect and arm == label
                    ], (RETRY_MENU_BUNDLE_MINIMUM,))]
        rows = [row for result in pool.map(by_dialect, DIALECTS) for row in result]
    if len(rows) != len(work):
        raise ValueError("The mixed-shock witness replay is incomplete")
    totals, details = defaultdict(Counter), {}
    for row in rows:
        name, arm = row["episode"], row["arm"]
        episode, expected, required = work[name, arm]
        result = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        proof = result["chain"][-1].get("bundle_symbolic", {})
        diagnosis = proof.get("migration", {})
        if diagnosis.get("status") != ("certified" if expected else "infeasible"):
            raise ValueError(f"{name} signed a different result at {arm}: {diagnosis!r}")
        if proof.get("protected", diagnosis.get("protected")) != required or bool(result["correct"]) != expected:
            raise ValueError(f"{name} changed the paid-prefix retention target at {arm}")
        totals[arm].update(cases=1, settled=result["correct"], fee=result["all_in_fee"],
                           blocked=not expected, exercise_fee=result["total_fee"])
        details.setdefault(name, {})[arm] = {"correct": result["correct"], "fee": result["all_in_fee"],
                                           "paid_prefix": list(episode.rates)}
    return {"summary": totals, "diagnostic_worlds": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
