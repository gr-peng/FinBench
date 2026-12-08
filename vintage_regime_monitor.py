"""Certify regime-transition counts using the sets of outputs consistent with a partial history."""

from functools import lru_cache
from itertools import product

UNKNOWN = -1


def actual(history, q):
    n = sum(a != b for a, b in zip(history, history[1:]))
    return int(n >= q) if q else n


def labels(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@lru_cache(maxsize=None)
def segment(edges, a, b, alphabet):
    """One bit for each transition count realizable between these two known labels."""
    if edges == 1:
        return 1 << int(a != b)
    out = 0
    for previous in range(alphabet):
        out |= segment(edges - 1, a, previous, alphabet) << int(previous != b)
    return out


@lru_cache(maxsize=65536)
def possibilities(observed, alphabet, q):
    left, previous = 0, observed[0]
    counts = 1
    for right, value in enumerate(observed[1:], 1):
        if value == UNKNOWN:
            continue
        ways = segment(right - left, previous, value, alphabet)
        combined = 0
        for n in labels(ways):
            combined |= counts << n
        counts = combined
        left, previous = right, value
    if q:
        return int(bool(counts & ((1 << q) - 1))) + 2 * int(bool(counts >> q))
    return counts


def certify(observed, alphabet, q):
    mask = possibilities(observed, alphabet, q)
    if mask.bit_count() == 1:
        return mask.bit_length() - 1
    return None


def middle(observed, choices):
    left, right = 0, 0
    distance = {}
    for i, v in enumerate(observed[1:], 1):
        if v == UNKNOWN:
            continue
        left, right = right, i
        for j in range(left + 1, right):
            distance[j] = min(j - left, right - j)
    return max(choices, key=lambda i: (distance[i], -i))


def best_probe(observed, alphabet, q, candidates):
    def rank(i):
        residual = 0
        for v in range(alphabet):
            alternative = observed[:i] + (v,) + observed[i + 1:]
            residual += possibilities(alternative, alphabet, q).bit_count()
        return residual
    scores = {i: rank(i) for i in candidates}
    best = min(scores.values())
    return middle(observed, [i for i in candidates if scores[i] == best])


def simulator(world, alphabet, q, fee, policy):
    actual_value = actual(world, q)
    observed = (world[0],) + (UNKNOWN,) * (len(world) - 2) + (world[-1],)
    free = int(certify(observed, alphabet, q) is not None)
    collapsed = int(actual(tuple(int(v != 0) for v in world), q) != actual_value)
    paid = 0
    while True:
        if policy == "project_binary":
            reduced = tuple(int(v != 0) if v != UNKNOWN else UNKNOWN for v in observed)
            guessed = certify(reduced, 2, q)
        else:
            guessed = certify(observed, alphabet, q)
        force = policy == "full" or (policy == "invalidate" and alphabet == 3)
        if force:
            return dict(requests=1, free=free, wrong=0, unsupported=0, cells=paid, full=1,
                        cost=paid + fee, changed_contract=collapsed)
        if guessed is not None:
            verified = certify(observed, alphabet, q)
            return dict(requests=1, free=free, wrong=int(guessed != actual_value),
                        unsupported=int(guessed != verified), cells=paid, full=0,
                        cost=paid, changed_contract=collapsed)
        choices = [j for j, v in enumerate(observed) if v == UNKNOWN]
        if policy == "midpoint":
            i = middle(observed, choices)
        elif policy == "greedy":
            i = best_probe(observed, alphabet, q, choices)
        else:
            i = choices[0]
        observed = observed[:i] + (world[i],) + observed[i + 1:]
        paid += 1


@lru_cache(maxsize=65536)
def minimum(world, alphabet, q):
    true = actual(world, q)
    interior = len(world) - 2
    for n in range(interior + 1):
        for mask in range(1 << interior):
            if mask.bit_count() != n:
                continue
            partial = (world[0], *(w if mask & (1 << i) else UNKNOWN
                                   for i, w in enumerate(world[1:-1])), world[-1])
            if certify(partial, alphabet, q) == true:
                return n
    raise ValueError("Full observations should certify the answer")


def verify():
    verified = {}
    for alphabet in (2, 3):
        for gap in range(1, 6):
            sets = {}
            for world in product(range(alphabet), repeat=gap + 1):
                for keep in product((False, True), repeat=gap - 1):
                    partial = (world[0], *(w if seen else UNKNOWN
                                           for w, seen in zip(world[1:-1], keep)), world[-1])
                    sets[partial] = sets.get(partial, 0) | (1 << actual(world, 0))
            for partial, masks in sets.items():
                if possibilities(partial, alphabet, 0) != masks:
                    raise ValueError("Exact count support differs from exhaustive completions")
                for q in range(1, gap + 1):
                    expected = set(int(n >= q) for n in labels(masks))
                    if set(labels(possibilities(partial, alphabet, q))) != expected:
                        raise ValueError("Alert support differs from exhaustive completions")
            verified[f"{alphabet}/{gap}"] = len(sets)
    return verified
