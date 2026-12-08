"""Sequential paid observations over hidden quote scopes and delivery delays."""

from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from math import log2

from vintage_fork_receipt_policy import DELIVERIES, FIELDS, NOTICES, parse


KINDS = tuple(NOTICES)
FIELD_MASK = (1 << len(FIELDS)) - 1


def field_names(bits):
    return [name for i, name in enumerate(FIELDS) if bits & (1 << i)]


@dataclass(frozen=True)
class World:
    scopes: tuple
    delays: tuple

    def patch(self):
        return self.scopes, tuple(bool(d) for d in self.delays)

    def deployment(self):
        return parse(dict(keys=dict(zip(KINDS, map(field_names, self.scopes), strict=True)),
                          modes=dict(zip(DELIVERIES, ("conditional" if d else "push" for d in self.delays), strict=True))))


@dataclass(frozen=True)
class Probe:
    name: str
    notice: int | None = None
    flips: int = 0
    channel: int | None = None
    arrival: int = 0
    body_fee: int = 4

    @property
    def anchor(self):
        return 0 if self.notice is None else 1 << self.notice

    def cost(self, cached):
        return self.body_fee + (4 if self.anchor & ~cached else 0)

    def predict(self, world):
        result = ()
        if self.notice is not None:
            result += (int(bool(world.scopes[self.notice] & self.flips)),)
        if self.channel is not None:
            result += (int(world.delays[self.channel] <= self.arrival),)
        return result

    def describes(self, cached):
        return dict(id=self.name, notice=None if self.notice is None else KINDS[self.notice], changed=field_names(self.flips),
                    channel=None if self.channel is None else DELIVERIES[self.channel], arrival=self.arrival,
                    fee_if_purchased=self.cost(cached))


def catalog(joint_fee=5):
    probes = []
    for notice, letter in enumerate(("N", "O")):
        for i in range(len(FIELDS)):
            probes.append(Probe(f"{letter}{i}", notice=notice, flips=1 << i))
        for i in range(len(FIELDS)):
            for j in range(i + 1, len(FIELDS)):
                probes.append(Probe(f"{letter}{i}{j}", notice=notice, flips=(1 << i) | (1 << j)))
    for channel in range(len(DELIVERIES)):
        for arrival in (0, 1):
            probes.append(Probe(f"T{channel}{arrival}", channel=channel, arrival=arrival, body_fee=2 - arrival))
        for notice, letter in enumerate(("N", "O")):
            for i in range(len(FIELDS)):
                probes.append(Probe(f"J{letter}{i}{channel}", notice=notice, flips=1 << i, channel=channel, body_fee=joint_fee))
    return tuple(probes)


def universe():
    scopes = range(FIELD_MASK + 1)
    delays = range(3)
    return tuple(World((n, o), (prompt, lagged)) for n, o, prompt, lagged in product(scopes, scopes, delays, delays))


class Meter:
    """The oracle result is first available from a billed purchase."""

    def __init__(self, world, budget):
        self._world = world
        self.budget = budget
        self.spent = 0
        self.anchors = 0
        self.trace = []

    def buy(self, probe):
        fee = probe.cost(self.anchors)
        if self.spent + fee > self.budget or any(row["id"] == probe.name for row in self.trace):
            raise ValueError("Probe is unaffordable or was already purchased")
        self.spent += fee
        self.anchors |= probe.anchor
        observed = probe.predict(self._world)
        self.trace.append(dict(id=probe.name, cost=fee, observed=list(observed)))
        return observed


class Belief:
    def __init__(self, tests):
        self.worlds = universe()
        self.patches = tuple(w.patch() for w in self.worlds)
        self.predictions = {p.name: tuple(p.predict(w) for w in self.worlds) for p in tests}

    def groups(self, survivors):
        return Counter(self.patches[i] for i in survivors)

    def bins(self, survivors, test):
        histograms = {}
        for i in survivors:
            bit = self.predictions[test.name][i]
            histograms.setdefault(bit, Counter())[self.patches[i]] += 1
        return histograms

    def refine(self, survivors, test, observed):
        predictions = self.predictions[test.name]
        return tuple(i for i in survivors if predictions[i] == observed)


def differing_pairs(freq):
    return (sum(freq.values()) ** 2 - sum(c * c for c in freq.values())) // 2


def information(belief, survivors, tests, anchors):
    initial_pairs = differing_pairs(belief.groups(survivors))
    n = len(survivors)
    result = {}
    for item in tests:
        histograms = belief.bins(survivors, item)
        if len(histograms) <= 1:
            continue
        sizes = [sum(group.values()) for group in histograms.values()]
        price = item.cost(anchors)
        entropy = -sum((size / n) * log2(size / n) for size in sizes)
        residual = sum((size / n) * differing_pairs(group) for size, group in zip(sizes, histograms.values(), strict=True))
        result[item.name] = dict(fee=price, entropy=entropy / price, captured_pairs=(initial_pairs - residual) / price,
                                 worst_policy_count=max(map(len, histograms.values())))
    return result


def fixed(tests, reverse=False):
    """A checklist fixes whether to probe early or late clock samples first."""
    chosen = [p for p in tests if p.notice is None or p.channel is None and p.flips.bit_count() == 1]
    clock = sorted((p for p in chosen if p.notice is None), key=lambda p: (p.channel, -p.arrival if reverse else p.arrival))
    fields = sorted((p for p in chosen if p.notice is not None), key=lambda p: p.name)
    return tuple((*fields, *clock))


def replay(world, tests, belief, budget, selector):
    current = tuple(range(len(belief.worlds)))
    meter = Meter(world, budget)
    remaining = {p.name: p for p in tests}
    fallback = 0
    while len(belief.groups(current)) > 1:
        options = [p for p in remaining.values() if meter.spent + p.cost(meter.anchors) <= budget]
        if not options:
            break
        ready = [p.describes(meter.anchors) for p in options]
        name, replaced = selector(current, options, ready, meter.anchors, tuple(meter.trace), budget - meter.spent)
        fallback += int(replaced)
        if name is None:
            break
        if name not in {p.name for p in options}:
            raise ValueError("Chooser returned an unavailable probe identifier")
        test = remaining.pop(name)
        seen = meter.buy(test)
        current = belief.refine(current, test, seen)
    groups = belief.groups(current)
    if not groups or world.patch() not in groups:
        raise ValueError("Posterior removed the simulated authority")
    patch = belief.worlds[current[0]].deployment() if len(groups) == 1 else None
    return dict(cost=meter.spent, tested=len(meter.trace), remaining_worlds=len(current), remaining_patches=len(groups),
                patch=patch, trace=meter.trace, fallback=fallback)


def certificate(world, tests, belief):
    """A retrospective minimum with one-bit neighbors, then an exact global check."""
    neighbors = []
    for kind, field in product(range(len(KINDS)), range(len(FIELDS))):
        fields = list(world.scopes)
        fields[kind] ^= 1 << field
        neighbors.append(World(tuple(fields), world.delays))
    for channel in range(len(DELIVERIES)):
        for lag in ((1, 2) if world.delays[channel] == 0 else (0,)):
            timings = list(world.delays)
            timings[channel] = lag
            neighbors.append(World(world.scopes, tuple(timings)))
    goal = (1 << len(neighbors)) - 1
    differences = [(p, sum(1 << i for i, h in enumerate(neighbors) if p.predict(h) != p.predict(world))) for p in tests]
    best = {(0, 0): 0}
    queue = [(0, 0, 0, ())]
    while queue:
        expense, done, anchors, path = heappop(queue)
        if expense != best[done, anchors]:
            continue
        if done == goal:
            survivors = tuple(range(len(belief.worlds)))
            for index in path:
                test = tests[index]
                survivors = belief.refine(survivors, test, test.predict(world))
            if len(belief.groups(survivors)) != 1:
                raise ValueError("Local witnesses did not imply global decision identification")
            return dict(cost=expense, ids=[tests[i].name for i in path], wrong_neighbors=len(neighbors))
        for i, (p, change) in enumerate(differences):
            union = done | change
            if union == done:
                continue
            acquired = anchors | p.anchor
            next_cost = expense + p.cost(anchors)
            if next_cost < best.get((union, acquired), float("inf")):
                best[union, acquired] = next_cost
                heappush(queue, (next_cost, union, acquired, (*path, i)))
    raise ValueError("The registered tests do not identify this deployment decision")
