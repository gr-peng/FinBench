"""Find the smallest observable edit surfaces consistent with replay receipts."""

from itertools import combinations


def conflicts(observations, exposed):
    """Return the fields that could break each observed alias with different actions."""
    result = []
    for left, right in combinations(observations, 2):
        if left.action == right.action:
            continue
        if left.view.project(exposed) != right.view.project(exposed):
            continue
        difference = left.view.difference(right.view) - set(exposed)
        result.append((left.view.key, right.view.key, frozenset(difference)))
    return result


def smallest_extensions(witnesses):
    """A field set separates every witnessed alias exactly when it hits every difference set."""
    requirements = [fields for _, _, fields in witnesses]
    if any(not requirement for requirement in requirements):
        return ()
    if not requirements:
        return ((),)
    universe = sorted(set.union(*map(set, requirements)))
    for size in range(1, len(universe) + 1):
        covers = tuple(
            subset
            for subset in combinations(universe, size)
            if all(requirement.intersection(subset) for requirement in requirements)
        )
        if covers:
            return covers
    raise ValueError("Every conflict must have at least one available difference")
