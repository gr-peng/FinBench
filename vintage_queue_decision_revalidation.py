"""Learn a new contract coordinate from authenticated partial counts."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

import vintage_queue_trace_reopen_experiment as reopen

capsule = reopen.capsule


@dataclass(frozen=True)
class Mass:
    prior: float
    prior_marked: float
    observed: float
    possible: np.ndarray
    scale: float

    def loss(self, rates, marked):
        return self.scale * (np.log(self.prior + rates * self.prior_marked)
                             - np.log(self.observed + rates * np.asarray(marked)[..., None]))


def masses(coarse, public_before, theta, scale, exact=None):
    weights = {x: np.exp(float(theta @ x)) for x in coarse.before}
    prior = sum(weights[x] * n for x, n in coarse.before.items())
    prior_marked = sum(weights[x] * public_before[(*x, 1)] for x in weights)
    observed = sum(weights[x] * n for x, n in coarse.after.items())
    possibilities = np.zeros(1)
    for x, m in coarse.after.items():
        w = weights[x]
        if exact is None:
            marked = public_before[(*x, 1)]
            left, right = max(0, m - (coarse.before[x] - marked)), min(m, marked)
            choices = np.arange(left, right + 1)
        else:
            choices = np.array([exact[(*x, 1)]])
        possibilities = np.unique((possibilities[:, None] + w * choices).ravel())
    return Mass(prior, prior_marked, observed, possibilities, scale)


class Archive:
    """Expose public constraints and meter individually authenticated reads."""

    def __init__(self, trusted, pending, limit):
        self._trusted, self.pending, self.limit = trusted, pending, limit
        self.ledger = capsule.Ledger(reopen.KEY)
        self.seen = []

    def read(self, key):
        if len(self.seen) >= self.limit:
            raise ValueError("Historical read budget exceeded")
        item = self.pending[key]
        receipt = self.ledger.admit(self._trusted[key], item.event, reopen.FINE)
        if (capsule.prior_snapshot(reopen.FINE, receipt.before) != item.event.public_support
                or capsule.migrate(receipt, reopen.BASE) != item.receipt):
            raise ValueError("Revalidated receipt disagrees with the old evidence")
        self.seen.append(key)
        return receipt.after


def menu_margins(features, gross, price, marker_credit, coarse_theta, grid):
    """Evaluate the same paid action on every candidate position coefficient."""
    columns = np.asarray(features, dtype=float)
    fixed = columns[:, :-1] @ coarse_theta
    logits = fixed[:, None] + columns[:, -1:] * grid
    prob = np.exp(logits - logsumexp(logits, axis=0))
    savings = np.asarray(gross) + marker_credit * columns[:, -1]
    return savings @ prob - price


def summarise_decisions(margins, endpoints):
    """Max regret of each action across observationally compatible fitted models."""
    lo, hi = (margins[:, endpoints[i]] for i in range(2))
    take_regret = np.maximum(0., -np.minimum(lo, hi))
    skip_regret = np.maximum(0., np.maximum(lo, hi))
    return take_regret + 1e-12 < skip_regret, np.minimum(take_regret, skip_regret)


def board(margins, weights):
    result = []
    for left in range(margins.shape[1]):
        lo = margins[:, left, None]
        hi = margins[:, left:]
        take = np.maximum(0., -np.minimum(lo, hi))
        skip = np.maximum(0., np.maximum(lo, hi))
        result.append(np.pad(weights @ np.minimum(take, skip), (left, 0), constant_values=np.nan))
    return np.array(result)


class Fit:
    """Track the extreme optimal grid coefficients for all unobserved completions."""

    def __init__(self, grid, penalty, recovered, pending):
        self.grid = grid
        self.rates = np.expm1(grid)
        self.penalty = penalty * grid**2 / 2
        self.lower = self.penalty.copy()
        self.upper = self.penalty.copy()
        self.point = self.penalty.copy()
        for row in recovered:
            loss = row.loss(self.rates, row.possible[0])
            self.lower += loss
            self.upper += loss
            self.point += loss
        self.remaining = {key: row.loss(self.rates, row.possible) for key, row in pending.items()}
        for losses in self.remaining.values():
            self.lower += losses[0]
            self.upper += losses[-1]

    @property
    def endpoints(self):
        return int(self.lower.argmin()), int(self.upper.argmin())

    def branches(self, key):
        losses = self.remaining[key]
        return ((self.lower - losses[0] + losses).argmin(axis=1),
                (self.upper - losses[-1] + losses).argmin(axis=1))

    def admit(self, key, loss):
        options = self.remaining.pop(key)
        self.lower += loss - options[0]
        self.upper += loss - options[-1]
        self.point += loss


def train_data(recovered, pending, theta):
    groups = Counter(a.event.group for a in recovered.values() if a.before.total() != a.after.total())
    groups.update(a.event.group for a in pending.values() if a.receipt.before != a.receipt.after)
    complete = []
    for a in recovered.values():
        if a.before.total() != a.after.total():
            old = capsule.migrate(a, reopen.BASE)
            complete.append(masses(old, a.before, theta, 1 / groups[a.event.group], a.after))
    missing = {key: masses(row.receipt, row.public_before, theta, 1 / groups[row.event.group])
               for key, row in pending.items()}
    return complete, missing
