"""Run causal evidence policies over immutable release transitions and compute a finite-menu oracle."""

from dataclasses import dataclass
from functools import lru_cache

import vintage_stream_data as data
import vintage_stream_engine as stream

POLICIES = ("regional", "index_upfront", "snapshot", "regional_break_even")
OBSERVATION = ("hidden", "announced", "misleading")


@dataclass
class Phase:
    old_version: str
    current_version: str
    old: dict
    current: dict
    requests: tuple
    price: int
    block: int = 1
    index: int = 8


@dataclass(frozen=True)
class Result:
    cash: int
    observed: frozenset
    metrics: dict


def legal(phase):
    return (0, 1, 2, 3) if phase.price else (0, 1)


def normalize(choice, phase):
    if type(choice) is not int or choice not in legal(phase):
        return 0, 1
    return choice, 0


def span(keys):
    return max(keys) - min(keys) + 1 if keys else 0


def demands(phases, i):
    if i == 0:
        return set(), 0
    requests = phases[i - 1].requests
    return {k for item in requests for k in item.keys}, len(requests)


class Lifecycle:
    """The transition state is the set of values actually exposed in the preceding release."""

    def __init__(self, phases, initial, extension):
        if not phases or any(not p.requests for p in phases):
            raise ValueError("Each evaluated publication requires at least one query")
        self.phases = tuple(phases)
        if any(p.old_version == p.current_version for p in self.phases):
            raise ValueError("The transition must bind different archive editions")
        for a, b in zip(self.phases, self.phases[1:]):
            if a.current_version != b.old_version or a.current != b.old:
                raise ValueError("Later stage cannot relabel another version's raw cache")
        self.initial = initial
        self.open_if_extended = extension
        self.start = frozenset(initial.raw)
        for k, raw in initial.raw.items():
            if self.phases[0].old.get(k) != raw:
                raise ValueError("Initial audited data do not match the previous release")
        self.transition = lru_cache(maxsize=None)(self._transition)
        self.optimum = lru_cache(maxsize=None)(self._optimum)

    def public(self, i, observed, mode):
        p = self.phases[i]
        older_requests, last_n = demands(self.phases, i)
        sample = p.requests[0].keys
        future = self.phases[i + 1].price if i + 1 < len(self.phases) else self.open_if_extended
        if mode == "hidden":
            future = -1
        elif mode == "misleading":
            future = 160 if 0 < future <= 64 else 16
        elif mode != "announced":
            raise ValueError("Unknown publication signal")
        return dict(price=p.price, block=p.block, notice=p.index, next_price=future,
                    retained=len(observed), available=len(p.current), first_span=span(sample),
                    first_overlap=sum(k in observed for k in sample), prior_requests=last_n,
                    prior_distinct=len(older_requests), prior_span=span(older_requests))

    def _transition(self, i, observed, action):
        p = self.phases[i]
        if action not in legal(p):
            raise ValueError("Snapshot was unavailable at this publication")
        archived = self.initial if i == 0 else data.Earlier(
            {k: p.old[k] for k in observed}, {}, 0, 0, 0)
        simulator = stream.Stream(stream.Source(p.old, p.current), archived,
                                  stream.Tariffs(p.price or 1, p.block, p.index), stream.STRATEGIES[POLICIES[action]])
        for q in p.requests:
            simulator.run(q)
        if simulator.metrics["wrong"] or simulator.metrics["unsupported"]:
            raise ValueError("An acquisition plan violated the current release's query contract")
        if any(p.current.get(k) != v for k, v in simulator.raw.items()):
            raise ValueError("A staged cache contains stale raw values")
        return Result(simulator.cost, frozenset(simulator.raw), dict(simulator.metrics))

    def _optimum(self, i, end, observed):
        if i >= end:
            return 0, ()
        best = []
        for action in legal(self.phases[i]):
            reported = self.transition(i, observed, action)
            downstream, remaining = self.optimum(i + 1, end, reported.observed)
            best.append((reported.cash + downstream, (action, *remaining)))
        return min(best)

    def solve(self):
        return {n: self.optimum(0, n, self.start) for n in range(1, len(self.phases) + 1)}

    def play(self, policy, mode):
        observed = self.start
        total, errors = 0, 0
        numbers, steps = {}, {}
        for i, p in enumerate(self.phases):
            view = self.public(i, observed, mode)
            chosen, invalid = normalize(policy(view), p)
            result = self.transition(i, observed, chosen)
            errors += invalid
            total += result.cash
            numbers[i + 1] = total
            steps[i + 1] = dict(action=chosen, paid=result.cash, previous_raw=len(observed),
                                carried=len(result.observed), invalid=invalid, ledger=result.metrics)
            observed = result.observed
        return dict(prefix_cost=numbers, invalid=errors, trace=steps)


def small_oracle(lifecycle, end, plans):
    cheapest = None
    for choices in plans:
        observed = lifecycle.start
        total = 0
        if len(choices) != end:
            raise ValueError("Invalid brute-force horizon")
        for i, action in enumerate(choices):
            result = lifecycle.transition(i, observed, action)
            total += result.cash
            observed = result.observed
        item = total, tuple(choices)
        if cheapest is None or item < cheapest:
            cheapest = item
    return cheapest
