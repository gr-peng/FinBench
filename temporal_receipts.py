"""Reuse stable receipt claims while allowing a different fault source each epoch."""

from dataclasses import dataclass
from functools import cache
from itertools import product

from receipt_consensus import Report, fits, source_edges


@dataclass(frozen=True)
class Claim:
    slot: str
    dependency: str

    def project(self, _fields):
        return self.slot, self.dependency


@cache
def _fits_partition(edges, remaining, kept):
    if not edges:
        return True
    for source in set(edges[0]) - kept:
        epoch, _ = source
        if remaining[epoch]:
            after = list(remaining)
            after[epoch] -= 1
            uncovered = tuple(edge for edge in edges if source not in edge)
            if _fits_partition(uncovered, tuple(after), kept):
                return True
    return False


def fits_partition(edges, bounds, discard=(), keep=()):
    """Find a covering set of source/epoch pairs subject to each epoch's bound."""
    discarded, kept = frozenset(discard), frozenset(keep)
    if discarded & kept:
        return False
    remaining = list(bounds)
    for epoch, _ in discarded:
        remaining[epoch] -= 1
    if min(remaining, default=0) < 0:
        return False
    uncovered = tuple(edge for edge in edges if discarded.isdisjoint(edge))
    return _fits_partition(uncovered, tuple(remaining), kept)


def rank_claims(claims, reports, admissible):
    """Prioritize the claim whose verified action would settle the most others."""
    # The planner is exact for a small unresolved batch. Greedy acquisition can
    # still run without enumerating all joint actions for larger batches.
    if len(claims) < 2 or len(claims) > 8:
        return claims
    objections = [
        [
            frozenset(
                r.source for r in reports if r.view == claim and r.action != value
            )
            for value in (False, True)
        ]
        for claim in claims
    ]
    worlds = [
        actions
        for actions in product((False, True), repeat=len(claims))
        if admissible(
            discard=frozenset().union(
                *(objections[i][action] for i, action in enumerate(actions))
            )
        )
    ]

    def value(index):
        branches = [
            [world for world in worlds if world[index] == action]
            for action in (False, True)
        ]
        determined = [
            sum(len(set(values)) == 1 for values in zip(*branch)) for branch in branches
        ]
        return min(determined), -max(map(len, branches))

    return tuple(
        claims[index] for index in sorted(range(len(claims)), key=value, reverse=True)
    )


def acquire_epoch(
    claims,
    read,
    sources,
    epoch,
    history=(),
    *,
    separate_faults=True,
    limit=None,
    prioritize=False,
    priority_slots=(),
):
    """Use only certified decisions. Preserve raw reports so old blame can be revised."""
    if epoch < 0 or (limit is not None and limit < 0):
        raise ValueError("Cannot use a negative epoch or replay limit")
    if len({claim.slot for claim in claims}) != len(claims):
        raise ValueError("Each claim must have a unique slot in the current epoch")
    reports = list(history)
    trace = []
    tried = set()
    bounds = (1,) * (epoch + 1)
    labels = {}
    while True:
        edges = source_edges(reports, ())

        def admissible(discard=(), keep=()):
            if separate_faults:
                return fits_partition(edges, bounds, discard, keep)
            return fits(edges, 1, discard, keep)

        if not admissible():
            return {}, tuple(reports), trace, True
        for claim in claims:
            options = [
                value
                for value in (False, True)
                if admissible(
                    discard={
                        r.source
                        for r in reports
                        if r.view == claim and r.action != value
                    }
                )
            ]
            if len(options) == 1:
                labels[claim.slot] = options[0]
        if limit is not None and len(trace) >= limit:
            break
        unresolved = tuple(claim for claim in claims if claim.slot not in labels)
        if prioritize:
            unresolved = rank_claims(unresolved, reports, admissible)
        if priority_slots:
            unresolved = sorted(
                unresolved, key=lambda claim: claim.slot not in priority_slots
            )
        request = next(
            (
                (claim, source, identity)
                for claim in unresolved
                for source in sources
                if (claim.slot, source) not in tried
                for identity in ((epoch, source) if separate_faults else source,)
                if admissible(keep={identity})
            ),
            None,
        )
        if request is None:
            break
        claim, source, identity = request
        tried.add((claim.slot, source))
        value = read(claim.slot, source)
        trace.append(
            {
                "epoch": epoch,
                "slot": claim.slot,
                "dependency": claim.dependency,
                "source": source,
                "action": value,
            }
        )
        if value is not None:
            if type(value) is not bool:
                raise ValueError("A valid report must contain a Boolean action")
            reports.append(Report(claim, identity, value))
    return labels, tuple(reports), trace, False
