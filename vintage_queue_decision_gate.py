"""Train a queue release threshold against the cost of taking the wrong action."""

from dataclasses import dataclass
from math import inf, isfinite, log2
from statistics import median

import vintage_feedback_queue as queue

base = queue.base
evidence = queue.evidence


@dataclass(frozen=True)
class Outcome:
    score: float
    limits: tuple


def worst_regret(outcome, reorder, downside=1):
    low, high = outcome.limits
    return downside * max(-low, 0) if reorder else max(high, 0)


def fit(history, method, min_history, downside=1):
    """Fit the threshold used on a forecast of FIFO cost minus reorder cost."""
    if len(history) < min_history:
        return inf
    if method == "absolute":
        return median(row.score - sum(row.limits) / 2 for row in history)
    if method == "decision":
        scores = sorted({x.score for x in history})
        thresholds = (-inf, *((a + b) / 2 for a, b in zip(scores, scores[1:])), inf)
        return min(thresholds, key=lambda threshold: (
            sum(worst_regret(row, row.score > threshold, downside) for row in history), -threshold
        ))
    raise ValueError("Unknown gate calibration")


def action(gain, threshold):
    return "reorder" if gain > threshold else "fifo"


def gain(conditional, uncertainty):
    return base.mixture(uncertainty, *conditional)


def report_law(events, cached, age, tool):
    distributions = tuple(evidence.likelihoods((cached,), (age,), event)[0] for event in events)
    if tool == "stamp":
        return tuple(
            (label, *(d[0] if label == evidence.MATCH else d[1] + d[2] for d in distributions))
            for label in (evidence.MATCH, evidence.STALE)
        )
    if tool == "quote":
        return tuple((y, *(d[y] for d in distributions)) for y in evidence.REPORTS)
    raise ValueError("Unknown pre-deployment probe")


def entropy(p):
    return -sum(x * log2(x) for x in (p, 1 - p) if x > 0)


def probe_value(conditional, threshold, uncertainty, reports):
    """Value of the predeclared receipt, under the estimated deployment margin."""
    if not isfinite(threshold):
        return 0.0, 0.0
    before = max(gain(conditional, uncertainty) - threshold, 0.0)
    after, conditional_entropy = 0.0, 0.0
    for _, normal, stale in reports:
        weight = base.mixture(uncertainty, normal, stale)
        post = base.posterior(uncertainty, normal, stale)
        after += weight * max(gain(conditional, post) - threshold, 0.0)
        conditional_entropy += weight * entropy(post)
    return max(0.0, after - before), max(0.0, entropy(uncertainty) - conditional_entropy)
