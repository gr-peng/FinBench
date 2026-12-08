"""Preserve feasible fee programs and select paid evidence by worst-case action loss."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

import vintage_queue_tariff_falsification_diagnostic as syntax
import vintage_queue_tariff_open_grammar as language

DOMAIN = language.DOMAIN
INDEX = syntax.INDEX


def fee_tables(terms, invoices, width):
    """Compile semantically distinct programs that agree with all factual bills."""
    indices = [INDEX[x.delay] for x in invoices]
    buckets = np.array([x.bucket for x in invoices])
    x, y = np.array(DOMAIN, dtype=np.int16).T
    linear = np.array([d + a * x + b * y for d, a, b in product(range(3), range(4), range(4))])
    visited = linear[:, indices]
    supported = {}
    for feature in terms:
        observed = feature[indices]
        for rate in (1, 2):
            matching = np.flatnonzero(np.all(((visited + rate * observed) // width) == buckets, axis=1))
            for index in matching:
                fees = linear[index] + rate * feature
                supported.setdefault(fees.tobytes(), fees)
    return np.array(list(supported.values()), dtype=np.int16).reshape(-1, len(DOMAIN))


def compiled(invoices, width):
    return fee_tables((feature for layer in syntax.expressions() for _, feature in layer), invoices, width)


def action_costs(forecast, tables):
    costs = np.zeros((2, len(tables)))
    for q, conditional in zip((1 - forecast.q, forecast.q), forecast.arms, strict=True):
        for a, arm in enumerate(conditional):
            costs[a] += q * arm.base
            for x, probability in arm.distribution:
                costs[a] += q * probability * tables[:, INDEX[x]]
    return costs


def restrict(tables, delay, label, width):
    return tables[tables[:, INDEX[delay]] // width == label]


def worst_regret(costs):
    loss = costs - costs.min(axis=0)
    return loss.max(axis=1)


@dataclass(frozen=True)
class Plan:
    query: int | None
    objective: float
    action: int


def branches(values, worlds):
    groups = {}
    for i in worlds:
        groups.setdefault(int(values[i]), []).append(i)
    return tuple(tuple(group) for group in groups.values())


def information(values):
    counts = np.bincount(values)
    p = counts[counts > 0] / len(values)
    return float(-(p * np.log(p)).sum())


def assess(regrets, options, fee, depth, mode):
    """Compute a stop-or-query decision tree for a fixed decision and exact observations."""
    universe = tuple(range(regrets.shape[1]))

    @lru_cache(maxsize=None)
    def solve(worlds, pool, depth_left):
        candidates = regrets[:, worlds]
        scores = candidates.mean(axis=1) if mode == "bayes" else candidates.max(axis=1)
        action = int(np.argmin(scores))
        optimal = Plan(None, float(scores[action]), action)
        if depth_left == 0 or optimal.objective <= fee + 1e-9:
            return optimal
        for item in pool:
            children = branches(options[item], worlds)
            if len(children) < 2:
                continue
            rest = tuple(key for key in pool if key != item)
            remaining = [solve(group, rest, depth_left - 1).objective for group in children]
            value = (sum(len(group) * loss for group, loss in zip(children, remaining, strict=True)) / len(worlds)
                     if mode == "bayes" else max(remaining))
            if value + fee < optimal.objective - 1e-9:
                optimal = Plan(item, value + fee, action)
        return optimal

    return solve(universe, tuple(range(len(options))), depth)


def partition_stats(regrets, options):
    """Public group-level loss information for a separate model-selected query."""
    subset = tuple(range(regrets.shape[1]))
    return [[dict(fee=options[j][g[0]].item(), hypotheses=len(g),
                  worst_by_action=np.round(regrets[:, g].max(axis=1), 6).tolist())
             for g in branches(options[j], subset)] for j in range(len(options))]
