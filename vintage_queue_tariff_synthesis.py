"""Compile and refine a small executable language of settlement tariffs."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np


TERMS = ("joint_delay", "total_excess4", "export_excess2")


@dataclass(frozen=True, order=True)
class Tariff:
    flat: int
    intake: int
    exports: int
    term: str = "linear"
    increment: int = 0

    def fee(self, delay):
        a, b = delay
        base = self.flat + self.intake * a + self.exports * b
        if self.term == "linear":
            return base
        if self.term == "joint_delay":
            return base + self.increment * min(a, b)
        if self.term == "total_excess4":
            return base + self.increment * max(0, a + b - 4)
        if self.term == "export_excess2":
            return base + self.increment * max(0, b - 2)
        if self.term == "outside":
            return base + self.increment * a * a
        raise ValueError(f"Unknown tariff term {self.term}")


def library(terms=TERMS):
    additions = [("linear", 0), *product(terms, range(1, 3))]
    return tuple(Tariff(flat, a, b, term, c)
                 for (flat, a, b), (term, c) in product(product(range(3), range(4), range(4)), additions))


class Grammar:
    def __init__(self, formulas):
        self.formulas = formulas
        self.indices = {formula: i for i, formula in enumerate(formulas)}
        self.fees = lru_cache(maxsize=None)(self._fees)

    def _fees(self, delay):
        return np.array([f.fee(delay) for f in self.formulas], dtype=np.int32)

    def candidates(self, family, terms=TERMS):
        return np.array([
            i for i, f in enumerate(self.formulas)
            if (family != "legacy" or (f.term == "linear" and f.intake * f.exports == 0))
            and (f.term == "linear" or f.term in terms)
        ], dtype=np.int32)

    def compatible(self, working, observations, width):
        for delay, bucket in observations:
            working = working[self.fees(delay)[working] // width == bucket]
        return working

    def update(self, previous, initial, observations, width):
        retained = self.compatible(previous, observations, width)
        if len(retained):
            return retained, False
        return self.compatible(initial, observations, width), bool(len(previous))


@dataclass(frozen=True)
class Profile:
    costs: np.ndarray
    bills: tuple


def projected(forecast, grammar, width):
    costs = np.zeros((2, len(grammar.formulas)))
    bills = [[], []]
    for weight, conditioned in zip((1 - forecast.q, forecast.q), forecast.arms, strict=True):
        for a, arm in enumerate(conditioned):
            costs[a] += weight * arm.base
            for delays, mass in arm.distribution:
                if mass <= 0:
                    continue
                fees = grammar.fees(delays)
                probability = weight * mass
                costs[a] += probability * fees
                bills[a].append((probability, fees // width))
    return Profile(costs, tuple(tuple(arm) for arm in bills))


def conditional_risk(regrets, buckets):
    incoming = np.bincount(buckets, weights=regrets[0])
    rearranged = np.bincount(buckets, weights=regrets[1])
    return np.minimum(incoming, rearranged).sum() / len(buckets)


def conditional_entropy(buckets):
    counts = np.bincount(buckets)
    counts = counts[counts > 0]
    return np.dot(counts, np.log(counts)) / len(buckets)


def schedule(profile, remaining, method, horizon):
    costs = profile.costs[:, remaining]
    scores = costs.mean(axis=1)
    if method == "robust":
        return int(np.argmin((costs - costs.min(axis=0)).max(axis=1)))
    if method in ("decision", "entropy") and len(remaining) > 1:
        regret = costs - costs.min(axis=0)
        for a, possibilities in enumerate(profile.bills):
            for mass, buckets in possibilities:
                labels = buckets[remaining]
                risk = conditional_risk(regret, labels) if method == "decision" else conditional_entropy(labels)
                scores[a] += horizon * mass * risk
    return int(np.argmin(scores))


def action_certificate(profile, remaining):
    if not len(remaining):
        return False
    fifo, reorder = profile.costs[:, remaining]
    return bool(np.all(fifo <= reorder + 1e-9) or np.all(reorder <= fifo + 1e-9))
