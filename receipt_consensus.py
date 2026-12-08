"""Exact finite-sample certification with a budget on unreliable receipt sources."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations


@dataclass(frozen=True)
class Report:
    view: object
    source: str | tuple[int, str]
    action: object


def source_edges(reports, fields):
    """Each disagreement on one projection requires discarding at least one source."""
    cells = {}
    for report in reports:
        cells.setdefault(report.view.project(fields), set()).add(
            (report.source, report.action)
        )
    edges = {
        tuple(sorted((left, right)))
        for cell in cells.values()
        for (left, label), (right, other) in combinations(cell, 2)
        if label != other
    }
    return tuple(sorted(edges))


@cache
def _fits(edges, budget, keep):
    if budget < 0:
        return False
    if not edges:
        return True
    first, second = edges[0]
    return any(
        _fits(tuple(edge for edge in edges if source not in edge), budget - 1, keep)
        for source in {first, second} - keep
    )


def fits(edges, budget, discard=(), keep=()):
    discarded, kept = frozenset(discard), frozenset(keep)
    if discarded & kept:
        return False
    pending = tuple(edge for edge in edges if discarded.isdisjoint(edge))
    return _fits(pending, budget - len(discarded), kept)


def possible_actions(reports, view, fields, actions, budget):
    """A proposed label forces removal of every source that contradicts it on that cell."""
    edges = source_edges(reports, fields)
    projection = view.project(fields)
    adjacent = tuple(r for r in reports if r.view.project(fields) == projection)
    return tuple(
        action
        for action in actions
        if fits(
            edges, budget, discard={r.source for r in adjacent if r.action != action}
        )
    )


def unavoidable_faults(reports, fields, budget):
    edges = source_edges(reports, fields)
    if not fits(edges, budget):
        return frozenset()
    return frozenset(
        r.source for r in reports if not fits(edges, budget, keep={r.source})
    )


def robust_extensions(reports, exposed, available, budget):
    """Return smallest field additions with a projected rule consistent after a group deletion."""
    catalog = sorted(available - exposed)
    for n in range(len(catalog) + 1):
        valid = tuple(
            added
            for added in combinations(catalog, n)
            if fits(source_edges(reports, exposed | set(added)), budget)
        )
        if valid:
            return valid
    return ()
