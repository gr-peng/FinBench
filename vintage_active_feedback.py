"""Purchase source evidence to identify alternative harness executions without oracle replies."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from random import Random

import vintage_lifecycle_engine as life
import vintage_lifecycle_shadow as shadow
import vintage_stream_data as values
import vintage_stream_engine as stream


@dataclass(frozen=True, order=True)
class Probe:
    tool: str
    key: int = 0


@dataclass(frozen=True)
class Alternative:
    lower: int
    upper: int
    need: Probe | None = None
    outgoing: frozenset | None = None

    @property
    def cost_known(self):
        return self.lower == self.upper


class Unresolved(Exception):
    def __init__(self, probe):
        self.probe = probe


class ReplayReceipts(shadow.ReceiptSource):
    def cell(self, key):
        if key not in self.tape.raw:
            raise Unresolved(Probe("current", key))
        return self.tape.raw[key]

    def snapshot(self):
        try:
            return super().snapshot()
        except shadow.MissingReply:
            raise Unresolved(Probe("snapshot")) from None

    def unchanged(self):
        try:
            return super().unchanged()
        except shadow.MissingReply:
            raise Unresolved(Probe("index")) from None

    def block_unchanged(self, start):
        try:
            return super().block_unchanged(start)
        except shadow.MissingReply:
            raise Unresolved(Probe("region", start)) from None


def upper_cost(phase, choice):
    if choice == 2:
        return phase.price
    if choice == 3:
        # Any download occurs before the pre-download rental total reaches this price.
        return phase.price * 2 - 1
    keys = {k for request in phase.requests for k in request.keys}
    requests = len({q.result_key for q in phase.requests})
    normal = len(keys) * values.POINT + requests * values.ANSWER
    if choice == 1:
        return normal + phase.index
    blocks = len({k // values.BLOCK_SIZE for k in keys})
    return normal + blocks * phase.block


def initial_log(phase, earlier, behavior):
    connector = shadow.RecordingSource(phase.old, phase.current)
    actor = shadow.play(connector, phase, earlier, behavior)
    connector.tape.raw.update(actor.raw)
    return actor.cost, actor.raw, connector.tape


class Interview:
    """The transcript is public to acquisition rules. Only buy() reaches the real archive."""

    def __init__(self, phase, initial, observed, cap, index_available):
        self.phase = phase
        self.tape = shadow.Transcript(dict(observed.raw), dict(observed.block_notices),
                                     observed.certified_results, observed.change_index)
        self.earlier = initial
        self.previous = dict(initial.raw)
        self.past_keys = set(phase.old)
        self.new_keys = set(phase.current)
        self.source = ReplayReceipts(self.previous, self.past_keys, self.new_keys, self.tape)
        self.cap = cap
        self.available_index = index_available
        self.spent = 0
        self.bought = Counter()
        self.close_equalities()

    @property
    def left(self):
        return self.cap - self.spent

    def fee(self, probe):
        if probe.tool in ("old", "current"):
            return values.POINT
        if probe.tool == "region":
            return self.phase.block
        if probe.tool == "index" and self.available_index:
            return self.phase.index
        if probe.tool == "snapshot" and self.phase.price:
            return self.phase.price
        return None

    def close_equalities(self):
        equal = set(self.tape.change_index or ())
        for start, agrees in self.tape.block_notices.items():
            if agrees:
                equal.update(range(start, start + values.BLOCK_SIZE))
        for key in equal:
            if key in self.previous and key in self.tape.raw:
                if self.previous[key] != self.tape.raw[key]:
                    raise ValueError("Bound equality contradicted a purchased observation")
            elif key in self.previous:
                self.tape.raw[key] = self.previous[key]
            elif key in self.tape.raw:
                self.previous[key] = self.tape.raw[key]

    def replay(self, choice, *, earlier=None):
        phase = self.phase
        actor = stream.Stream(self.source, self.earlier if earlier is None else earlier,
                              stream.Tariffs(phase.price or 1, phase.block, phase.index),
                              stream.STRATEGIES[life.POLICIES[choice]])
        try:
            for q in phase.requests:
                actor.run(q)
        except Unresolved as e:
            upper = upper_cost(phase, choice)
            if not 0 <= actor.cost <= upper:
                raise ValueError("Counterfactual exceeded its certified cost envelope")
            return Alternative(actor.cost, upper, e.probe)
        if actor.metrics["wrong"] or actor.metrics["unsupported"]:
            raise ValueError("A reply from purchased evidence did not certify the query")
        return Alternative(actor.cost, actor.cost, outgoing=frozenset(actor.raw))

    def missing_cells(self, keys):
        return ([Probe("old", k) for k in sorted(keys) if k not in self.previous]
                + [Probe("current", k) for k in sorted(keys) if k not in self.tape.raw])

    def possible_resolution(self, block):
        # A weight of one means the next reply is guaranteed to be unlocked.
        # Smaller positive weights reserve a place for jointly sufficient known-size bundles.
        options = {block: Fraction(1)}
        if block.tool == "region":
            keys = set(range(block.key, block.key + values.BLOCK_SIZE))
            holes = self.missing_cells(keys)
            if holes and len(holes) * values.POINT <= self.left:
                options.update({item: Fraction(1, len(holes)) for item in holes})
            if self.tape.change_index is None:
                options[Probe("index")] = Fraction(1)
            if any(p.tool == "current" for p in holes) and self.new_keys - self.tape.raw.keys():
                olds = sum(p.tool == "old" for p in holes)
                options[Probe("snapshot")] = Fraction(1, 1 + olds)
        elif block.tool == "current":
            options[Probe("snapshot")] = Fraction(1)
            if block.key in self.previous:
                start = block.key // values.BLOCK_SIZE * values.BLOCK_SIZE
                if start not in self.tape.block_notices:
                    options[Probe("region", start)] = Fraction(1, 2)
                if self.tape.change_index is None:
                    options[Probe("index")] = Fraction(1, 2)
        elif block.tool == "index":
            common = self.past_keys & self.new_keys
            holes = self.missing_cells(common)
            if holes and len(holes) * values.POINT <= self.left:
                options.update({item: Fraction(1, len(holes)) for item in holes})
            old = sum(p.tool == "old" for p in holes)
            if old * values.POINT + self.phase.price <= self.left and any(p.tool == "current" for p in holes):
                options[Probe("snapshot")] = Fraction(1, 1 + old)
        elif block.tool == "snapshot":
            missing = self.new_keys - self.tape.raw.keys()
            if missing and values.POINT * len(missing) <= self.left:
                options.update({Probe("current", k): Fraction(1, len(missing)) for k in missing})
        return {p: v for p, v in options.items() if self.affordable(p)}

    def affordable(self, probe):
        fee = self.fee(probe)
        return fee is not None and 0 < fee <= self.left and not self.bought[probe]

    def buy(self, probe):
        if not self.affordable(probe):
            raise ValueError("Purchase exceeds the remaining evidence budget or repeats")
        fee = self.fee(probe)
        self.spent += fee
        self.bought[probe] += 1
        real = stream.Source(self.phase.old, self.phase.current)
        if probe.tool == "current":
            self.tape.raw[probe.key] = real.cell(probe.key)
        elif probe.tool == "old":
            self.previous[probe.key] = self.phase.old[probe.key]
        elif probe.tool == "region":
            self.tape.block_notices[probe.key] = real.block_unchanged(probe.key)
        elif probe.tool == "index":
            self.tape.change_index = real.unchanged()
        elif probe.tool == "snapshot":
            self.tape.raw.update(real.snapshot())
        else:
            raise ValueError("Unsupported evidence acquisition")
        self.close_equalities()


def scores(interview, alternatives, incumbent):
    counts = Counter()
    cover = Counter()
    improvement = Counter()
    for row in alternatives.values():
        if row.need is None:
            continue
        counts[row.need] += 1
        for probe, success in interview.possible_resolution(row.need).items():
            cover[probe] += success
            if not row.cost_known:
                improvement[probe] += success * max(0, incumbent - row.lower)
    return counts, cover, improvement


def collect(phase, earlier, observed, behavior, actual_cost, cap, index_available, method, seed):
    interview = Interview(phase, earlier, observed, cap, index_available)
    available = life.legal(phase)
    rng = Random(seed)
    trace = []
    while True:
        estimates = {k: interview.replay(k) for k in available}
        if not interview.left or method == "passive":
            break
        frequency, coverage, utility = scores(interview, estimates, actual_cost)
        options = sorted(coverage)
        if not options:
            break
        if method == "random":
            selected = rng.choice(options)
        else:
            objective = {"frequency": frequency, "coverage": coverage, "improvement": utility}[method]
            if method != "frequency" and not max(objective.values(), default=0):
                break
            def rank(p, objective=objective):
                fee = interview.fee(p)
                return (-objective[p] if method == "frequency" else -objective[p] / fee, fee, p)
            selected = min(options, key=rank)
        trace.append(selected)
        interview.buy(selected)
    deployed = estimates[behavior]
    if deployed.need is not None or deployed.lower != actual_cost:
        raise ValueError("The deployed policy must be identifiable from its own original trace")
    return estimates, interview.spent, trace
