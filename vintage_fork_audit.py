"""Cost certificates from completed incumbent logs and metered shadow execution."""

from dataclasses import dataclass, replace
from functools import cache

import vintage_intervention_experiment as schedule
import vintage_lifecycle_engine as life
import vintage_stream_engine as stream


@dataclass(frozen=True)
class Bill:
    factual: int
    lower: int
    upper: int
    shared_snapshot: bool = False


@dataclass(frozen=True)
class Review:
    lower: int
    upper: int
    acquired: int
    observed: int
    stop: str

    @property
    def certified(self):
        return self.upper < 0 or self.lower >= 0

    @property
    def choice(self):
        return int(max(0, self.upper) < max(0, -self.lower))


def operation_caps(phase):
    distinct = {r.result_key for r in phase.requests}
    read_cost = sum(min(stream.ANSWER, stream.POINT * max(0, len(keys) - 2)) for keys, _, _ in distinct)
    region_count = len({k // stream.BLOCK_SIZE for keys, _, _ in distinct for k in keys[1:-1] if k in phase.old})
    region_cost = read_cost + phase.block * region_count
    return ((0, region_cost), (phase.index, phase.index + read_cost),
            (phase.price, phase.price), (0, min(2 * phase.price - 1, phase.price + region_cost)))


def possible_actions(world, index, parent, regime):
    phase = world.phases[index]
    fixed = world.public(index, frozenset(), "hidden")
    points = len(set(phase.requests[0].keys) & phase.old.keys())
    return _possible_actions(parent, tuple(fixed.items()), len(phase.old), points,
                             schedule.active.valid_choices(phase, index, regime))


@cache
def _possible_actions(parent, fixed, population, eligible, legal):
    options = set()
    view = dict(fixed)
    for n in range(population + 1):
        for overlap in range(max(0, n - population + eligible), min(n, eligible) + 1):
            view.update(retained=n, first_overlap=overlap)
            action = parent(view)
            options.add(action if action in legal else 0)
    return frozenset(options)


def incumbent_log(world, age, entered, parent, regime):
    current = entered
    for i in range(age, len(world.phases)):
        action = 3 if i == age else schedule.parent_action(world, i, current, parent, regime)[0]
        result = world.transition(i, current, action)
        yield action, result
        current = result.observed


def bills(world, age, logged, parent, regime, fork_bill):
    public = []
    for i, (action, factual) in enumerate(logged, age):
        phase = world.phases[i]
        caps = operation_caps(phase)
        if i == age:
            common_cash = fork_bill - phase.price
            if factual.cash != fork_bill or common_cash < 0:
                raise ValueError("The factual fork did not pay its posted snapshot price")
            public.append(Bill(factual.cash, common_cash + 1, caps[0][1]))
        else:
            possible = possible_actions(world, i, parent, regime)
            barrier = possible == {2}
            if barrier and (action != 2 or factual.cash != phase.price):
                raise ValueError("The snapshot certificate contradicted the paid invoice")
            lower = min(caps[a][0] for a in possible)
            upper = max(caps[a][1] for a in possible)
            public.append(Bill(factual.cash, lower, upper, barrier))
    return tuple(public)


def shadow(world, age, entered, logged, parent, regime):
    """The ledger reveals the next eligible shadow bill only when advanced."""
    current = entered
    for i, (_, factual) in enumerate(logged, age):
        action = 0 if i == age else schedule.parent_action(world, i, current, parent, regime)[0]
        result = world.transition(i, current, action)
        yield result.cash, factual.observed == result.observed
        current = result.observed


def bounds(public, next_index, observed):
    lower = upper = observed
    for bill in public[next_index:]:
        if bill.shared_snapshot:
            break
        lower += bill.lower - bill.factual
        upper += bill.upper - bill.factual
    return lower, upper


def inspect(public, receive, fee, budget, mode):
    observed = 0
    i = 0
    while True:
        lower, upper = bounds(public, i, observed)
        result = Review(lower, upper, i, observed, "bound")
        if i == len(public) or public[i].shared_snapshot:
            return Review(observed, observed, i, observed, "snapshot" if i < len(public) else "complete")
        if mode in ("sign", "priced") and result.certified:
            return result
        if mode == "priced" and min(max(0, upper), max(0, -lower)) <= fee:
            return Review(lower, upper, i, observed, "price")
        if i * fee + fee > budget or (mode == "fixed_two" and i == 2):
            if mode == "fixed_two":
                return Review(observed, observed, i, observed, "truncate")
            return Review(lower, upper, i, observed, "budget")
        bill, merged = next(receive)
        if not public[i].lower <= bill <= public[i].upper:
            raise ValueError("The shadow invoice escaped its public contract")
        observed += bill - public[i].factual
        i += 1
        if merged:
            return Review(observed, observed, i, observed, "equal_cache")


def restrict_future(client, age, scenario):
    world = client.world
    prices = {"cheap": 16, "outage": 0, "prolonged": 0}
    phases = list(world.phases)
    end = len(phases) if scenario == "prolonged" else age + 2
    for i in range(age + 1, end):
        phases[i] = replace(phases[i], price=prices[scenario])
    return replace(client, world=life.Lifecycle(phases, world.initial, world.open_if_extended))
