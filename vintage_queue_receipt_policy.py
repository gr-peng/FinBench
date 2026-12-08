"""Learn how a paid binary receipt should change a deployment decision."""

from dataclasses import dataclass
from itertools import product
from math import isfinite


@dataclass(frozen=True)
class Law:
    site: tuple | None
    fee: float
    q: float
    gaps: tuple[float, float]

    @property
    def slope(self):
        return self.gaps[1] - self.gaps[0]


@dataclass(frozen=True)
class Row:
    law: Law
    label: tuple
    report: int | None
    inclusion: float


@dataclass(frozen=True)
class Offer:
    net: float
    actions: tuple[bool, bool]
    slope: tuple
    support: int


def completion(existing, probability, draw, read):
    """Return the observed report, its inclusion probability and whether it was bought."""
    if existing is not None:
        return existing, 1.0, False
    if draw < probability:
        return read(), probability, True
    return None, probability, False


def residual_score(row):
    """Bound the propensity-weighted score (Z-q)(G-g_model(Z))."""
    if row.report is None:
        return 0.0, 0.0
    z = row.report
    weight = (z - row.law.q) / row.inclusion
    endpoints = [(g - row.law.gaps[z]) * weight for g in row.label]
    return min(endpoints), max(endpoints)


def calibrate(law, history, prior_mass, min_reports):
    """Estimate a local residual slope with the model's Bernoulli variance as exposure."""
    support = sum(row.report is not None for row in history)
    if support < min_reports:
        return (law.slope, law.slope), support
    denom = prior_mass
    lo, hi = 0.0, 0.0
    for row in history:
        past = row.law
        distance = abs(law.q - past.q) + abs(law.slope - past.slope) / 4
        weight = 1 / (1 + distance)
        denom += weight * past.q * (1 - past.q)
        a, b = residual_score(row)
        lo += weight * a
        hi += weight * b
    return (law.slope + lo / denom, law.slope + hi / denom), support


def price(mu, law, slope, support, robust=False):
    """Optimize a reply-contingent action against its actual no-read comparator."""
    base = mu > 0
    unchanged = (base, base)
    if not isfinite(mu):
        return Offer(-law.fee, unchanged, slope, support)
    q = law.q
    endpoints = slope if robust else (sum(slope) / 2,)

    def value(actions):
        r0, r1 = actions
        marginal = ((1 - q) * (r0 - base) + q * (r1 - base)) * mu
        contrast = q * (1 - q) * (r1 - r0)
        return marginal + min(contrast * s for s in endpoints) - law.fee

    options = product((False, True), repeat=2)
    actions = max(options, key=lambda pair: (value(pair), sum(a == base for a in pair)))
    return Offer(value(actions), actions, slope, support)
