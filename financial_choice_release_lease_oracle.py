"""Measure the hindsight value of acting across a supplier's reactive history."""

import argparse
from collections import Counter, defaultdict
from itertools import product

from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_leases import HORIZONS, TARGET, UPPER, comparable, offered_release, release_stream
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_reactive import footprint
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT

OUT = ROOT / "financial_choice_release_lease_oracle.json"
FILINGS = ROOT / "financial_choice_release_lease_oracle_filings.json"
MODES = ("same-footprint", "conservative", "certified", "unrestricted-fixed", "unrestricted")


def frontier(scores):
    """A path with less credit and no better net value can never improve the continuation."""
    grouped = defaultdict(list)
    for (history, recovery, credit), net in scores.items():
        grouped[history, recovery].append((credit, net))
    for (history, recovery), group in grouped.items():
        best = float("-inf")
        for credit, net in sorted(group, reverse=True):
            if net > best:
                yield (history, recovery, credit), net
                best = net


def optimum(schedule, outcomes, mode, favors_quiet):
    """Enumerate a Pareto frontier over supplier histories and feasible prefix balances."""
    p, q = TARGET.numerator, TARGET.denominator
    active = {(0, 0, 0): 0}
    reference_history, reference_successes = 0, 0
    for turn, (epoch, end, reset, wallet, tag, responsive, baseline) in enumerate(schedule):
        horizon = HORIZONS[epoch]
        history_mask = (1 << horizon) - 1
        if reset:
            reference_history = 0
            if any(recovery for _, recovery, _ in active):
                raise ValueError("The oracle planned a recovery beyond expiry")
            # Every shadow history resets. Merge different pre-reset states at the same credit.
            merged = {}
            for (_, _, credit), net in active.items():
                state = (0, 0, credit)
                merged[state] = max(merged.get(state, float("-inf")), net)
            active = dict(frontier(merged))
        reference_quote = offered_release(tag, (reference_history,), responsive, favors_quiet)
        shadow, _ = outcomes(reference_quote, wallet, baseline)
        reference_successes += shadow
        ref_read = footprint(baseline)
        reference_history = ((reference_history << 1) | ref_read) & history_mask
        guarded = mode in ("same-footprint", "conservative", "certified")
        fixed = mode in ("same-footprint", "unrestricted-fixed")
        bound = UPPER if mode == "conservative" else horizon

        next_scores = {}
        for (history, recovery, credit), net in active.items():
            own_quote = offered_release(tag, (history,), responsive, favors_quiet)
            for action in range(ABSTAIN + 1):
                own_read = footprint(action)
                crosses = own_read != ref_read
                if (fixed and crosses) or (recovery and action != baseline):
                    continue
                following = max(0, recovery - 1)
                if guarded:
                    if crosses:
                        if turn + bound >= end:
                            continue
                        following = bound
                    lower = -p if recovery else min(q * s - p * b for s, b in comparable(action, baseline, wallet, 0))
                    if credit + lower < following * p:
                        continue

                success, cost = outcomes(own_quote, wallet, action)
                balance = credit + q * success - p * shadow
                if balance < 0:
                    continue
                key = (((history << 1) | own_read) & history_mask, following, balance)
                value = net + wallet.value * success - cost
                next_scores[key] = max(next_scores.get(key, float("-inf")), value)
        active = dict(frontier(next_scores))
    # Prefer more settlements among paths tied on net value.
    net, credit = max((net, credit) for (_, _, credit), net in active.items())
    return {"net": net, "settled": (credit + p * reference_successes) // q, "baseline": reference_successes}


def evaluate(cases, length=36, seeds=2):
    rows, totals = {}, defaultdict(Counter)
    for layout in cases:
        releases, evidence, reference, _ = suite(layout, ())

        def outcomes(tag, wallet, action):
            decision, charges = evidence.charge(releases[tag][2], wallet, action)
            return decision.settled, charges

        for seed, quiet in product(range(seeds), (False, True)):
            schedule = tuple((epoch, (epoch + 1) * length, turn % length == 0, wallet, tag,
                              responsive, reference.decide("announced", wallet))
                             for turn, epoch, wallet, tag, responsive in release_stream(layout, seed, length))
            arms = {mode: optimum(schedule, outcomes, mode, quiet) for mode in MODES}
            ranks = [arms[mode]["net"] for mode in MODES]
            if ranks[-1] < max(ranks) or ranks[:3] != sorted(ranks[:3]) or ranks[3] < ranks[0]:
                raise ValueError("The oracle bounds violate inclusion of the feasible trajectories")
            rows[f"{layout.case.name}/{seed}/quiet-{int(quiet)}"] = arms
            for mode, row in arms.items():
                totals[f"quiet-{int(quiet)}/{mode}"].update(row)
    return {"layouts": len(cases), "seeds": seeds, "summary": totals, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filings", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
    result = evaluate(cases)
    save_or_check(FILINGS if args.filings else OUT, result, args.record)
    print(encode(result["summary"]))
