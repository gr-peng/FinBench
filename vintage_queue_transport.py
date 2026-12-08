"""Match earlier queue changes using public responses to counterfactual stress."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from random import Random

import vintage_queue_contrast as contrast

queue = contrast.queue
STRESSES = ("calm", "common_stale", "independent", "export_stale", "private_stale")


@dataclass(frozen=True)
class Fingerprint:
    origin: str
    geometry: tuple
    response: tuple
    gain: float


@dataclass(frozen=True)
class History:
    fingerprint: Fingerprint
    bounds: tuple


def geometry(slots):
    return tuple(x for slot in slots for x in (
        len(slot.task.cached) / 2, sum(slot.task.cached) / len(slot.task.cached),
        slot.task.threshold / len(slot.task.cached), slot.task.cap / 4,
        slot.deadline / len(slots), int(slot.exports)
    ))


def distances(metric, current, earlier):
    if metric == "recent":
        return 0.0
    if metric == "origin":
        return 0.0 if current.origin == earlier.origin else float("inf")
    if metric == "geometry":
        return sum(abs(a - b) for a, b in zip(current.geometry, earlier.geometry, strict=True)) / len(current.geometry)
    if metric == "gain":
        return abs(current.gain - earlier.gain)
    if metric == "response":
        return max(abs(a - b) for a, b in zip(current.response, earlier.response, strict=True))
    if metric == "ordinary_response":
        return max(abs(a - b) for a, b in zip(current.response[:3], earlier.response[:3], strict=True))
    raise ValueError("Unknown policy-distance rule")


def estimate(current, past, metric, neighbors, minimum, statistic, radius=None):
    ranked = sorted((distances(metric, current, row.fingerprint), i, row)
                    for i, row in enumerate(reversed(past)))
    selected = [(d, i, row) for d, i, row in ranked if isfinite(d) and (radius is None or d <= radius)][:neighbors]
    if len(selected) < minimum:
        return None, tuple()
    if statistic == "lower":
        values = [row.bounds[0] for _, _, row in selected]
    elif statistic == "midpoint":
        values = [sum(row.bounds) / 2 for _, _, row in selected]
    else:
        raise ValueError("Unknown contrast statistic")
    return sum(values) / len(values), tuple((i, d) for d, i, _ in selected)


class PublicResponses:
    def __init__(self, compiler):
        self.compiler = compiler
        self.engine = compiler.engine
        self.transitions = lru_cache(maxsize=4096)(self._transitions)

    def _transitions(self, task, policy, exports, stress):
        outcomes = self.compiler.trials(task, policy)
        normal, stale = self.engine.planners(task)[1]
        logs = {}
        for world, outcome in outcomes.items():
            weight = (1 - stress) * normal.prior[world] + stress * stale.prior[world]
            law = outcome.likelihood if exports else ()
            mass, cost = logs.get(law, (0.0, 0.0))
            logs[law] = mass + weight, cost + weight * outcome.bill[0]
        return tuple((law, mass, cost) for law, (mass, cost) in logs.items() if mass > 0)

    def profiles(self, slots):
        flags = tuple(int(slot.exports) for slot in slots)
        n = len(slots)
        return ((0.0,) * n, (1.0,) * n, (self.engine.stationary,) * n, flags, tuple(1 - x for x in flags))

    def projected(self, slots, fifo, candidate):
        priors = self.profiles(slots)
        rng = Random(0)
        values = []
        for program in (fifo, candidate):
            if program.dispatch != "planned" or program.allow_probe or not program.transfer_logs:
                raise ValueError("Expected both programs to be fixed plan-based policies")
            plan = queue.Queue(self.engine, slots, None, program)

            @lru_cache(maxsize=None)
            def dispatch(mask, p):
                _, job, policy = plan.choose(mask, p, False, rng)
                return job, policy

            @lru_cache(maxsize=None)
            def suffix(mask, p, stress):
                if not mask:
                    return 0.0
                job, policy = dispatch(mask, p)
                slot = slots[job]
                choices = self.transitions(slot.task, policy, slot.exports, stress[job])
                remaining = mask ^ (1 << job)
                return sum(cost + weight * suffix(
                    remaining, queue.base.posterior(p, *law) if law else p, stress
                ) for law, weight, cost in choices)

            values.append(tuple(suffix(plan.all, self.engine.stationary, stress) for stress in priors))
            suffix.cache_clear()
            dispatch.cache_clear()
            plan.close()
        return tuple(round(a - b, 9) for a, b in zip(*values, strict=True))
