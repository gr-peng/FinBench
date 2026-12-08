"""Live paid-fork observation and a cost-sensitive decision tree with optional audits."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from random import Random

import vintage_delayed_feedback as delayed
import vintage_intervention_experiment as interventions
import vintage_staggered as serving
import vintage_stream_engine as stream


class ForkStream(stream.Stream):
    def __init__(self, phase, keys, decide):
        self.phase = phase
        source = stream.Source(phase.old, phase.current)
        earlier = delayed.archive({k: phase.old[k] for k in keys})
        super().__init__(source, earlier, stream.Tariffs(phase.price, phase.block, phase.index),
                         stream.STRATEGIES["regional_break_even"])
        self.decide = decide
        self.fork = None
        self.regions = ()
        self.retained_overlap = {}
        self.current = None
        self.audit = None

    def run(self, request):
        self.current = request
        return super().run(request)

    def purchase(self, price, name):
        if self.fork is None and not self.loaded and self.strategy.break_even and self.cost + price >= self.fees.snapshot:
            missing = set(self.current.keys) - self.raw.keys()
            self.fork = {"arrived_requests": self.metrics["requests"], "raw_keys": len(self.raw),
                         "request_width": len(self.current.keys), "unread_in_request": len(missing),
                         "common_calls": sum(self.metrics[t] for t in ("region", "point", "full_answer", "index"))}
            blocks = {k // stream.BLOCK_SIZE * stream.BLOCK_SIZE for k in missing} - self.blocks
            eligible = {}
            for start in blocks:
                region = set(range(start, start + stream.BLOCK_SIZE))
                if region <= self.phase.old.keys() and region <= self.phase.current.keys():
                    eligible[start] = len(region & self.old_cache.keys() & missing), len(region & missing)
            self.regions = tuple(sorted(eligible))
            self.retained_overlap = eligible
            if self.decide(self.fork, self.regions, self.retained_overlap, self.audit_region):
                self.strategy = stream.STRATEGIES["regional"]
        return super().purchase(price, name)

    def audit_region(self, start):
        if start not in self.regions or self.audit is not None:
            raise ValueError("The audit must purchase at most one eligible new region")
        certificate = int(self.source.block_unchanged(start))
        self.audit = start, certificate, self.fees.block
        return certificate


def pick_region(mode, regions, overlap, key):
    if not regions:
        return None
    if mode == "targeted":
        return min(regions, key=lambda i: (-overlap[i][0], -overlap[i][1], i))
    seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
    return Random(seed).choice(regions)


@dataclass(frozen=True)
class Row:
    source: str
    fields: dict
    difference: int
    evidence: int = -1
    fee: int = 0


def act(tree, public, reveal=None):
    """Ask for a receipt only when a terminal decision actually depends on it."""
    while isinstance(tree, dict) and "field" in tree:
        tree = tree["le"] if public[tree["field"]] <= tree["cutoff"] else tree["gt"]
    if isinstance(tree, int):
        return tree
    if reveal is None:
        return 0
    return tree["audit"][reveal()]


def asks_at(tree, public):
    while isinstance(tree, dict) and "field" in tree:
        tree = tree["le"] if public[tree["field"]] <= tree["cutoff"] else tree["gt"]
    return isinstance(tree, dict)


def empirical_cost(tree, rows):
    value = 0
    for r in rows:
        reveals = asks_at(tree, r.fields) and r.evidence != -1
        chosen = act(tree, r.fields, lambda r=r: r.evidence) if reveals else act(tree, r.fields)
        value += r.difference * chosen + (r.fee if reveals else 0)
    return value


def fit(rows, fields, depth, allow_audit):
    """Exactly minimize observed paired costs over the registered tree class."""
    rows = tuple(rows)

    def useful(block):
        return len(block) >= 4 and len({r.source for r in block}) >= 2 and sum(r.difference for r in block) < 0

    @cache
    def choose(ids, available):
        block = [rows[i] for i in ids]
        best = (0, 0, "keep", 0)
        if useful(block):
            best = sum(r.difference for r in block), 0, "regional", 1
        if allow_audit:
            actions = [int(useful([r for r in block if r.evidence == bit])) for bit in (0, 1)]
            if actions[0] != actions[1]:
                policy = {"audit": actions}
                candidate = empirical_cost(policy, block), 1, "audit", policy
                if candidate[:3] < best[:3]:
                    best = candidate
        if available and len(block) >= 8:
            for f in fields:
                order = sorted({r.fields[f] for r in block})[:-1]
                for cut in order:
                    lhs = tuple(i for i in ids if rows[i].fields[f] <= cut)
                    rhs = tuple(i for i in ids if rows[i].fields[f] > cut)
                    if min(len(lhs), len(rhs)) < 4:
                        continue
                    left, right = choose(lhs, available - 1), choose(rhs, available - 1)
                    candidate = (left[0] + right[0], left[1] + right[1] + 1, f"{f}/{cut}",
                                 {"field": f, "cutoff": cut, "le": left[3], "gt": right[3]})
                    if candidate[:3] < best[:3]:
                        best = candidate
        return best

    return choose(tuple(range(len(rows))), depth)[3]


def select(rows, fields, audit):
    sources = sorted({r.source for r in rows})
    if len(sources) < 2:
        raise ValueError("Policy fitting needs multiple source series")
    fold_costs = {}
    for depth in (0, 1, 2):
        fold_costs[depth] = {}
        for hold in sources:
            tree = fit([r for r in rows if r.source != hold], fields, depth, audit)
            fold_costs[depth][hold] = empirical_cost(tree, [r for r in rows if r.source == hold])
    best = min(fold_costs, key=lambda depth: (sum(fold_costs[depth].values()), depth))
    return {"tree": fit(rows, fields, best, audit), "depth": best,
            "cost_by_depth_and_held_series": {str(k): v for k, v in fold_costs.items()}}


def entry(client, age, parent, regime):
    world, keys = client.world, client.world.start
    prefix = 0
    for i in range(age):
        action, _, _ = interventions.parent_action(world, i, keys, parent, regime)
        out = world.transition(i, keys, action)
        prefix += out.cash
        keys = out.observed
    action, allowed, view = interventions.parent_action(world, age, keys, parent, regime)
    _, patch = serving.alternative(view, action)
    return (keys, view, prefix) if (action, patch) == (3, 0) and patch in allowed else None


def execute(client, age, starting, parent, regime, tree, surface, mode, force=False):
    incoming, opening, sunk = starting
    world = client.world

    def decision(late, regions, overlap, buy):
        selected = pick_region(mode, regions, overlap, client.key) if mode else None
        value = buy(selected) if force and selected is not None else None
        reveal = (lambda: value if force else buy(selected)) if selected is not None else None
        return act(tree, late if surface == "late" else opening, reveal)

    actor = ForkStream(world.phases[age], incoming, decision)
    for request in world.phases[age].requests:
        actor.run(request)
    if actor.metrics["wrong"] or actor.metrics["unsupported"]:
        raise ValueError("Edited execution made an invalid evidence decision")
    operated = sunk + actor.cost
    raw = frozenset(actor.raw)
    for i in range(age + 1, len(world.phases)):
        action, _, _ = interventions.parent_action(world, i, raw, parent, regime)
        out = world.transition(i, raw, action)
        operated += out.cash
        raw = out.observed
    return operated, actor
