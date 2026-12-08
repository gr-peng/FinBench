"""Choose ordinary schedules that can reveal inconsistencies in a tariff grammar."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_synthesis as synth


@dataclass(frozen=True)
class Invoice:
    delay: tuple
    bucket: int


def envelope(delay, invoices, width, rate, maximum):
    """Bounds from monotonicity and bounded cost changes per unit of delay."""
    x, y = delay
    lo, hi = 0, maximum
    for obs in invoices:
        a, b = obs.delay
        step_down = max(0, a - x) + max(0, b - y)
        step_up = max(0, x - a) + max(0, y - b)
        lo = max(lo, width * obs.bucket - rate * step_down)
        hi = min(hi, width * (obs.bucket + 1) - 1 + rate * step_up)
    return lo // width, hi // width


def unseen(allowed, plausible):
    lo, hi = plausible
    if lo > hi:
        raise ValueError("Inconsistent public invoice bounds")
    return (hi - lo + 1 - len({int(b) for b in allowed if lo <= b <= hi})) / (hi - lo + 1)


def delay_laws(forecast):
    dist = [defaultdict(float), defaultdict(float)]
    for probability, conditional in zip((1 - forecast.q, forecast.q), forecast.arms, strict=True):
        for a, arm in enumerate(conditional):
            for delays, weight in arm.distribution:
                dist[a][delays] += probability * weight
    return tuple(dist)


def novelty(forecast, grammar, candidates, invoices, width, rate, maximum):
    return tuple(sum(
        p * unseen(grammar.fees(x)[candidates] // width, envelope(x, invoices, width, rate, maximum))
        for x, p in law.items() if p > 0
    ) for law in delay_laws(forecast))


def choose(forecast, profile, grammar, candidates, invoices, width, cfg, policy, index, used):
    baseline = synth.schedule(profile, candidates, "decision", cfg["lookahead"])
    alternative = 1 - baseline
    delta = float((profile.costs[alternative, candidates] - profile.costs[baseline, candidates]).max())
    if (policy == "passive" or len(invoices) < cfg["warmup"] or used >= cfg["probe_cap"]
            or delta > cfg["projected_extra_cap"] + 1e-9):
        return baseline, baseline, delta, None
    if policy == "periodic":
        return (alternative if index % cfg["period"] == 0 else baseline), baseline, delta, None
    if policy == "geometry":
        widths = tuple(sum(p * (x[0] > 0) for x, p in law.items()) for law in delay_laws(forecast))
    else:
        widths = novelty(forecast, grammar, candidates, invoices, width, cfg["slope"], cfg["maximum"])
    active = widths[alternative] > widths[baseline] + cfg["minimum_gap"]
    return alternative if active else baseline, baseline, delta, widths


def extension(expr, original):
    seen = {language.semantic_vector(f) for f in original.formulas}
    extra = []
    for d, a, b, c in product(range(3), range(4), range(4), (1, 2)):
        candidate = language.ExtendedTariff(d, a, b, c, expr)
        signature = language.semantic_vector(candidate)
        if signature not in seen:
            extra.append(candidate)
            seen.add(signature)
    return synth.Grammar(original.formulas + tuple(extra))


def supported(grammar, invoices, width):
    domain = np.arange(len(grammar.formulas), dtype=np.int32)
    return grammar.compatible(domain, [(row.delay, row.bucket) for row in invoices], width)
