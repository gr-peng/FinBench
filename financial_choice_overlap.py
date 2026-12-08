"""Finite certificates for reference purchases with partly unobserved scope."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product


@lru_cache(maxsize=128)
def pricing_positions(quote):
    """Positions that affect at least one price tier or mandatory condition."""
    return frozenset(i for choice in quote.choices for tier in choice.tiers
                     for i, weight in enumerate(tier.weights) if weight or quote.required[i] in tier.mandatory)


@dataclass(frozen=True)
class ReferenceContinuation:
    purchases: tuple
    supplemental_fee: int


@dataclass(frozen=True)
class OverlapProof:
    rows: tuple | ReferenceContinuation | None
    worlds: int
    relevant: int
    collapsed: int
    reason: str
    replays: int = 0


@dataclass(frozen=True)
class ReferenceNeed:
    fields: tuple[int, ...]


@dataclass(frozen=True)
class ReferenceVeto:
    reason: str


def prove_overlap(quote, revealed, unknown, replay, *, max_relevant=4):
    """Check ordered reference rows in every materially different completion."""
    active = set(unknown).intersection(pricing_positions(quote))
    inert = set(unknown) - active
    if len(active) > max_relevant:
        return OverlapProof(None, 0, len(active), len(inert), "bounded")
    fields = sorted(active)
    canonical = list(revealed)
    for i in inert:
        canonical[i] = 0
    expected = None
    for worlds, bits in enumerate(product((0, 1), repeat=len(fields)), start=1):
        variant = canonical.copy()
        for i, value in zip(fields, bits, strict=True):
            variant[i] = value
        rows = replay(variant)
        if rows is None:
            return OverlapProof(None, worlds, len(active), len(inert), "decisive")
        if expected is not None and rows != expected:
            return OverlapProof(None, worlds, len(active), len(inert), "different_path")
        expected = rows
    return OverlapProof(expected, worlds, len(active), len(inert), "agreed")


def prove_lazy_overlap(quote, revealed, replay, *, max_relevant=4, max_replays=64):
    """Expand unseen fields only after the reference selects a product that needs them."""
    priced = pricing_positions(quote)
    active, inert = set(), set()
    frontier = [(list(revealed), 0)]
    expected = None
    worlds = replays = 0

    def result(rows, reason):
        return OverlapProof(rows, worlds, len(active), len(inert), reason, replays)

    while frontier and replays < max_replays:
        observation, depth = frontier.pop()
        replays += 1
        candidate = replay(observation)
        if isinstance(candidate, ReferenceNeed):
            required = set(candidate.fields)
            visible_pricing = sorted(required & priced)
            active.update(visible_pricing)
            inert.update(required - priced)
            if depth + len(visible_pricing) > max_relevant:
                return result(None, "bounded")
            for i in required - priced:
                observation[i] = 0
            for bits in product((0, 1), repeat=len(visible_pricing)):
                variant = observation.copy()
                for i, value in zip(visible_pricing, bits, strict=True):
                    variant[i] = value
                frontier.append((variant, depth + len(visible_pricing)))
            continue
        worlds += 1
        if isinstance(candidate, ReferenceVeto):
            return result(None, candidate.reason)
        if candidate is None:
            return result(None, "decisive")
        if expected is not None and candidate != expected:
            return result(None, "different_path")
        expected = candidate
    return result(None, "bounded") if frontier else result(expected, "agreed")
