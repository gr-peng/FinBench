"""Reconstruct terminal purchase fees and check them against prior signed ledgers."""

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import product

from financial_choice_branch_native import outcome
from financial_choice_catalog_migration import historical_support, migrate
from financial_choice_proof import UNKNOWN
from financial_choice_release_availability import expanded_variants
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import (
    BUY,
    NATIVE_LONG,
    PROFILES,
    WINDOW,
    Learner,
    afford,
    availability,
    best,
    take,
    tape,
    weights,
)
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_reservation_ledger import OPTION_PREFIX
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_release_fee_replay.json"
LEARN = ROOT / "financial_choice_release_fee_replay_learning.json"


def effective(layout, published, held):
    if not held:
        return published
    old = layout.old[held - 1]
    for term in published:
        if (term.name == old.name and term.kind == old.kind and term.fee == old.fee
                and frozenset(term.roles) == frozenset(old.roles)):
            return published
    return (*published, replace(old, name=f"{OPTION_PREFIX}0/{old.name}"))


def terminal_plan(layout, published, held, wallet_surplus):
    cap = min(layout.price, layout.price + wallet_surplus - PREMIUM * bool(held))
    planner = compile_snapshot(layout.snapshot)
    prefix = tuple(role for role, bit in zip(layout.snapshot.quote.required, layout.snapshot.state, strict=True)
                   if bit != UNKNOWN)
    original = {"fixed": [term.name for term in layout.old]}
    protected = historical_support(planner, layout.old, (original,), layout.price, prefix)
    _, choice, _ = migrate(planner, effective(layout, published, held), (cap,) * 3, layout.snapshot.rates, protected)
    return planner, choice


def terminal_charge(layout, published, held, wallet_surplus):
    planner, choice = terminal_plan(layout, published, held, wallet_surplus)
    if choice is None:
        return False, layout.prefix_fee, layout.prefix_fee
    actual = layout.case.phases[0].after
    if choice.adaptive is None:
        first, *remaining = choice.fixed or (None,)
    else:
        strategy = choice.adaptive
        first = strategy.first
        remaining = (strategy.yes if actual[planner.positions[strategy.condition]] else strategy.no,)
    settled, charged = outcome(planner, layout.snapshot.state, actual, first, remaining)
    return settled, layout.prefix_fee + charged, layout.prefix_fee + choice.cost / planner.worlds


def audit(layouts_by_name, signed):
    scores, mismatches = defaultdict(Counter), []
    for name in signed["cases"]:
        layout = layouts_by_name[name]
        _, announced = menus(layout, full=False)
        releases = {tag: offers for tag, _, offers, _ in expanded_variants(layout, announced)}
        cache = {}
        wallets = [wallet for _, wallet, _ in tape(layout, signed["profile"], 0, signed["length"])]
        for key, row in signed["rows"].items():
            case, turn, mode = key.split("/")
            if name != case:
                continue
            wallet = wallets[int(turn)]
            bought = row["action"] == BUY
            cash = wallet.cash - wallet.fee * bought
            held = next((i for i, ok in enumerate(afford(row["truth"], cash)) if ok), 0) if bought else row["action"]
            if row["advance"] != wallet.fee * bought + PREMIUM * bool(held):
                raise ValueError("The action differs from the previously verified advance debit")
            fixture = row["release"], held, cash
            if fixture not in cache:
                cache[fixture] = terminal_charge(layout, releases[row["release"]], held, cash)
            settled, charged, expected = cache[fixture]
            actual = row["fee"] - row["advance"]
            totals = scores[mode]
            wrong = (settled, charged) != (row["settled"], actual)
            totals.update(rows=1, mismatches=wrong, actual=actual, replayed=charged,
                          absolute_error=abs(actual - charged), expected=expected,
                          expected_absolute_error=abs(actual - expected))
            if wrong and len(mismatches) < 15:
                mismatches.append({"id": key, "charged": actual, "predicted": charged, "settled": row["settled"],
                                   "predicted_settled": settled, "release": row["release"], "hold": held})
    for totals in scores.values():
        for field in ("expected", "expected_absolute_error"):
            totals[field] = round(totals[field], 6)
    return {"signed_rows": len(signed["rows"]), "summary": scores, "mismatches": mismatches}


def economic_replay(cases):
    scores = defaultdict(Counter)
    for layout in cases:
        _, announced = menus(layout, full=False)
        releases = {tag: (branch, offers) for tag, branch, offers, _ in expanded_variants(layout, announced)}
        signatures = {tag: availability(layout, menu) for tag, (_, menu) in releases.items()}
        actual_terms = {tag: menu for tag, (_, menu) in releases.items()}
        listed = tuple(tag for tag, (branch, _) in releases.items() if branch is not None)
        cache, prices = {}, {}

        def utilities(tag, wallet):
            key = tag, wallet
            if key not in prices:
                projections = []
                for action in range(4):
                    decision = take(signatures[tag], wallet, action)
                    surplus = wallet.cash - wallet.fee * decision.read
                    claim = tag, decision.hold, surplus
                    if claim not in cache:
                        cache[claim] = terminal_charge(layout, actual_terms[tag], decision.hold, surplus)
                    settled, fee, expected = cache[claim]
                    if settled != decision.settled:
                        raise ValueError("The fee replay changed whether the contract could settle")
                    reward = decision.utility(wallet)
                    projections.append((reward - fee, reward - expected, decision.settled, decision.advance + fee))
                prices[key] = tuple(projections)
            return prices[key]

        for profile, seed in product(PROFILES, range(4)):
            learner = Learner(tuple(signatures[tag] for tag in listed))
            previous = deque(maxlen=WINDOW)
            for segment, wallet, tag in tape(layout, profile, seed, 60):
                observed = Counter(previous or listed)
                published_distribution = weights(profile, segment)
                predicted = tuple(sum(n * utilities(item, wallet)[action][1] for item, n in observed.items())
                                  for action in range(4))
                comparator = tuple(sum(n * utilities(item, wallet)[action][0] for item, n in published_distribution.items())
                                   / sum(published_distribution.values()) for action in range(4))
                actions = {"announced": learner.decide("announced", wallet), "advance_only": learner.decide("guarded", wallet),
                           "full_cost": best(predicted), "oracle": best(comparator)}
                for mode, action in actions.items():
                    utility, _, settled, fee = utilities(tag, wallet)[action]
                    scores[profile, mode].update(cases=1, utility=utility, settled=settled, fee=fee,
                                                 reads=action == BUY, expected_regret=max(comparator) - comparator[action])
                # Only published terms and estimates based on the historical paid prefix feed the forecast.
                previous.append(tag)
                learner.update(wallet, signatures[tag], releases[tag][0] is None)
    for score in scores.values():
        score["expected_regret"] = round(score["expected_regret"], 6)
    return {"cases": [layout.case.name for layout in cases],
            "summary": {f"{profile}/{mode}": score for (profile, mode), score in scores.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--learn", action="store_true")
    args = parser.parse_args()
    by_name = {layout.case.name: layout for layout in layouts()}
    signed = billing.load(NATIVE_LONG)
    report = economic_replay(tuple(by_name[name] for name in signed["cases"])) if args.learn else audit(by_name, signed)
    save_or_check(LEARN if args.learn else OUT, report, args.record)
    print(json.dumps(report))
