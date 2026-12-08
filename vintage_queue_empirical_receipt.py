"""Learn the payoff of a receipt from charged randomized reads."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Offer:
    site: tuple | None
    reports: tuple
    fee: float
    model: float
    switch_probability: float


@dataclass(frozen=True)
class Observation:
    initial: str
    offers: dict
    propensity: dict
    purchased: str
    reward: tuple


def offer(site, reports, fee, cutoff, score):
    initial = score > cutoff
    value = sum(p * max(gain - cutoff, 0) for _, p, gain in reports) - max(score - cutoff, 0) - fee
    flips = sum(p for _, p, gain in reports if (gain > cutoff) != initial)
    return Offer(site, tuple(reports), fee, value, flips)


def reward_bounds(initial, after, verified, price):
    if initial == after:
        return -price, -price
    lo, hi = verified
    if after == "fifo":
        return -hi - price, -lo - price
    return lo - price, hi - price


def propensities(eligible, pick, epsilon):
    ix = ("none", *eligible)
    return {arm: epsilon / len(ix) + (1 - epsilon if arm == pick else 0)
            for arm in ix}


def assign(probabilities, u):
    for arm, p in probabilities.items():
        u -= p
        if u < 0:
            return arm
    return next(reversed(probabilities))


def pseudo_outcome(item, name, correction):
    """Return the IPW or centered augmentation contribution for one logged decision."""
    if item.purchased != name:
        return 0.0, 0.0
    p = item.propensity[name]
    return tuple((side - correction) / p for side in item.reward)


def estimate(history, initial, name, featured, method, support):
    compatible = [
        item for item in history
        if item.initial == initial and item.propensity.get(name, 0) > 0
    ]
    sampled = sum(item.purchased == name for item in compatible)
    if sampled < support or not compatible:
        return None, sampled
    conditional = method in ("augmented", "lower")
    weighted, mass = [0.0, 0.0], 0.0
    for item in compatible:
        past = item.offers[name]
        distance = abs(past.model - featured.model) + abs(past.switch_probability - featured.switch_probability)
        weight = 1 / (1 + distance)
        residual = pseudo_outcome(item, name, past.model if conditional else 0)
        for i, x in enumerate(residual):
            weighted[i] += weight * x
        mass += weight
    correction = featured.model if conditional else 0.0
    return tuple(correction + side / mass for side in weighted), sampled


def choose(offers, initial, history, style, support):
    if style == "none":
        return "none", {}, {}
    if style == "model":
        scores = {k: o.model for k, o in offers.items()}
        best = max(scores, key=scores.__getitem__, default=None)
        return best if best is not None and scores[best] > 1e-9 else "none", scores, {}
    scores, counts = {}, {}
    for name, featured in offers.items():
        limits, n = estimate(history, initial, name, featured, style, support)
        if limits is not None:
            scores[name] = limits[0] if style == "lower" else sum(limits) / 2
        counts[name] = n
    best = max(scores, key=scores.__getitem__, default=None)
    if best is None or not isfinite(scores[best]) or scores[best] <= 1e-9:
        return "none", scores, counts
    return best, scores, counts
