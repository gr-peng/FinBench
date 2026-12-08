"""Hindsight lower bounds on licensed read spend, with concrete counterexamples."""

from dataclasses import dataclass
from functools import cache

from financial_choice_demand import Search, indices
from financial_choice_proof import UNKNOWN


class CoverLimit(RuntimeError):
    pass


def min_hit(cuts, fees, *, max_states=50_000):
    """Solve a finite weighted hitting-set relaxation exactly."""
    reduced = []
    for cut in sorted(set(cuts), key=lambda mask: (mask.bit_count(), mask)):
        if not any(smaller & cut == smaller for smaller in reduced):
            reduced.append(cut)
    visited = 0

    @cache
    def solve(pending):
        nonlocal visited
        visited += 1
        if visited > max_states:
            raise CoverLimit
        if not pending:
            return 0, 0
        best = None
        for i in sorted(indices(pending[0]), key=fees.__getitem__):
            if best is not None and fees[i] > best[0]:
                break
            bit = 1 << i
            remainder, selected = solve(tuple(cut for cut in pending if not cut & bit))
            candidate = (fees[i] + remainder, selected | bit)
            if best is None or candidate < best:
                best = candidate
        return best

    if any(cut == 0 for cut in reduced):
        raise ValueError("A witness matching all eligible fields cannot be covered")
    return solve(tuple(reduced))


@dataclass(frozen=True)
class AccessBound:
    status: str
    min_fee: int | None = None
    reads: tuple[str, ...] = ()
    action: str | None = None
    lower_bound: int | None = None
    cuts: int = 0


def trim_witness(quote, action, adverse, truth, available, fees):
    """Try making expensive adverse disagreements agree with the realized world."""
    world = list(adverse)
    differences = [i for i in indices(available) if world[i] != truth[i]]
    for i in sorted(differences, key=fees.__getitem__, reverse=True):
        world[i] = truth[i]
        prices = quote.prices(world)
        if prices[action] == min(prices.values()):
            world[i] = adverse[i]
    return sum(bit << i for i, bit in enumerate(world))


def price_action(quote, action, before, truth, rates, *, max_cuts=96, trim=False):
    """Find the cheapest reads whose true values certify a specified signed action."""
    available = sum(1 << i for i, role in enumerate(quote.required)
                    if before[i] == UNKNOWN and role in rates)
    fees = tuple(rates.get(role, 0) for role in quote.required)
    actual = sum(bit << i for i, bit in enumerate(truth))
    solver = Search(quote, action, budget=80_000)
    cuts = []
    fee = 0
    while len(cuts) <= max_cuts:
        try:
            fee, selected = min_hit(cuts, fees)
        except CoverLimit:
            break
        observation = tuple(bit if bit != UNKNOWN else truth[i] if selected & (1 << i) else UNKNOWN
                            for i, bit in enumerate(before))
        decision = solver.decide(observation, allowance=8_192)
        if decision.permitted is True:
            return AccessBound("exact", fee, tuple(quote.required[i] for i in indices(selected)), action, fee, len(cuts))
        if decision.permitted is False:
            raise ValueError("The realized world contradicts the oracle's permit candidate")
        if decision.adverse is None:
            break
        adverse = tuple((decision.adverse >> i) & 1 for i in range(len(truth)))
        if any(bit != UNKNOWN and bit != adverse[i] for i, bit in enumerate(observation)):
            raise ValueError("The adverse witness disagrees with the candidate's observations")
        witness = trim_witness(quote, action, adverse, truth, available, fees) if trim else decision.adverse
        disagreement = (witness ^ actual) & available
        if not disagreement:
            return AccessBound("scope_excludes_certificate", action=action, cuts=len(cuts) + 1)
        if disagreement in cuts:
            raise ValueError("A prior cut survived its covering solution")
        cuts.append(disagreement)
    return AccessBound("search_limit", action=action, lower_bound=fee, cuts=len(cuts))


def minimum_certificate(quote, actions, before, truth, rates, *, trim=False):
    if any(bit != UNKNOWN and bit != actual for bit, actual in zip(before, truth, strict=True)):
        raise ValueError("The known fields disagree with the realized world")
    if set(rates) - set(quote.required) or any(type(fee) is not int or fee < 0 for fee in rates.values()):
        raise ValueError("Read prices must be nonnegative integers on known roles")
    actual = quote.prices(truth)
    optimal = [action for action in actions if actual[action] == min(actual.values())]
    if not optimal:
        return AccessBound("action_excluded")
    bounds = [price_action(quote, action, before, truth, rates, trim=trim) for action in optimal]
    feasible = [bound for bound in bounds if bound.status == "exact"]
    limited = [bound for bound in bounds if bound.status == "search_limit"]
    best = min(feasible, default=None, key=lambda bound: bound.min_fee)
    if best is not None and all(bound.lower_bound >= best.min_fee for bound in limited):
        return best
    if limited:
        lower = min(bound.lower_bound for bound in [*feasible, *limited])
        return AccessBound("search_limit", None if best is None else best.min_fee,
                           () if best is None else best.reads, None if best is None else best.action,
                           lower, sum(bound.cuts for bound in bounds))
    return AccessBound("scope_excludes_certificate", cuts=sum(bound.cuts for bound in bounds))
