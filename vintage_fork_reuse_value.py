"""Price the safe reuse a paid receipt diagnostic can unlock."""

from dataclasses import dataclass
from functools import lru_cache

from vintage_fork_probe_policy import DELIVERIES, FIELDS, KINDS, Meter, field_names, information
from vintage_fork_partial_probe import compile_partial


@dataclass(frozen=True)
class PairDemand:
    notice: int
    changed: int
    channel: int
    count: int

    def describes(self):
        return dict(notice=KINDS[self.notice], changed=field_names(self.changed), channel=DELIVERIES[self.channel],
                    count=self.count)


def masks(labels):
    """Pack a known finite hypothesis space into one bitset per label."""
    values = {}
    for i, label in enumerate(labels):
        plane = values.setdefault(label, bytearray((len(labels) + 7) // 8))
        plane[i // 8] |= 1 << (i % 8)
    return {label: int.from_bytes(plane, "little") for label, plane in values.items()}


class Forecast:
    def __init__(self, belief, tests, demand, stable_fraction, quote_fee, stamp_fee):
        self.all_worlds = (1 << len(belief.worlds)) - 1
        self.tests = tests
        self.outcomes = {p.name: masks(belief.predictions[p.name]) for p in tests}
        self.scope_bits = tuple(tuple(
            masks([bool(scopes[notice] & (1 << i)) for scopes, _ in belief.patches]).get(True, 0)
            for i in range(len(FIELDS))) for notice in range(len(KINDS)))
        self.delays = tuple(masks([timing[i] for _, timing in belief.patches]).get(True, 0)
                            for i in range(len(DELIVERIES)))
        self.demand = tuple((row, self.relevant(row)) for row in demand)
        self.stable_fraction, self.quote_fee, self.stamp_fee = stable_fraction, quote_fee, stamp_fee

    def relevant(self, row):
        mask = 0
        for i, candidates in enumerate(self.scope_bits[row.notice]):
            if (row.changed >> i) & 1:
                mask |= candidates
        return mask

    @lru_cache(maxsize=16384)
    def gross(self, survivors):
        return self.stable_fraction * sum(
            row.count * (self.quote_fee - self.stamp_fee * bool(self.delays[row.channel] & survivors))
            for row, possibly_relevant in self.demand if not possibly_relevant & survivors
        )

    def branches(self, survivors, test):
        return tuple(overlap for result in self.outcomes[test.name].values() if (overlap := survivors & result))

    def action_values(self, survivors, anchors, budget, depth, tests):
        support = survivors.bit_count()
        result = {}
        for test in tests:
            fee = test.cost(anchors)
            if fee > budget:
                continue
            after = self.branches(survivors, test)
            if len(after) < 2:
                continue
            score = sum(s.bit_count() * self.value(s, anchors | test.anchor, budget - fee, depth - 1)
                        for s in after) / support
            result[test.name] = (score - fee - self.gross(survivors), fee)
        return result

    @lru_cache(maxsize=32768)
    def value(self, survivors, anchors, budget, depth):
        stop = self.gross(survivors)
        if not depth:
            return stop
        actions = self.action_values(survivors, anchors, budget, depth, self.tests)
        return stop + max([0.0, *(gain for gain, _ in actions.values())])


def forecast_selector(forecast, depth):
    def choose(worlds, options, history, anchors, budget, survivor_mask):
        ranked = forecast.action_values(survivor_mask, anchors, budget, depth, options)
        worthwhile = [name for name, (gain, _) in ranked.items() if gain > 1e-9]
        choice = min(worthwhile, key=lambda name: (-ranked[name][0], ranked[name][1], name)) if worthwhile else None
        return choice, False
    return choose


def entropy_selector(belief):
    def choose(worlds, options, history, anchors, budget, survivor_mask):
        ranking = information(belief, worlds, options, anchors)
        choice = min(ranking, key=lambda name: (-ranking[name]["entropy"], ranking[name]["fee"], name)) if ranking else None
        return choice, False
    return choose


def fixed_selector(order):
    def choose(worlds, options, history, anchors, budget, survivor_mask):
        available = {p.name for p in options}
        return next((name for name in order if name in available), None), False
    return choose


def acquire(world, tests, belief, budget, forecast, selector, max_calls):
    """Expose only public actions and paid observations, then compile the surviving worlds."""
    current = tuple(range(len(belief.worlds)))
    bitset = forecast.all_worlds
    meter = Meter(world, budget)
    remaining = {p.name: p for p in tests}
    fallback = 0
    for _ in range(max_calls):
        if len(belief.groups(current)) == 1:
            break
        options = tuple(p for p in remaining.values() if p.cost(meter.anchors) <= budget - meter.spent
                        and len(forecast.branches(bitset, p)) > 1)
        if not options:
            break
        choice, replaced = selector(current, options, tuple(meter.trace), meter.anchors, budget - meter.spent, bitset)
        fallback += int(replaced)
        if choice is None:
            break
        if choice not in {p.name for p in options}:
            raise ValueError("The selected probe is absent from the paid menu")
        test = remaining.pop(choice)
        observed = meter.buy(test)
        bitset &= forecast.outcomes[test.name][observed]
        current = belief.refine(current, test, observed)
        if bitset.bit_count() != len(current):
            raise ValueError("The compiled posterior disagrees with exact replay")
    groups = belief.groups(current)
    if world.patch() not in groups:
        raise ValueError("The paid posterior lost the true authority")
    return dict(cost=meter.spent, patch=compile_partial(belief, current), remaining_patches=len(groups),
                expected_gross=forecast.gross(bitset), trace=meter.trace, fallback=fallback)
