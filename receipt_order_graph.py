"""Exact one-shot memory size for predicted financial decisions with receiver side information."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations


def bits(x, n):
    return tuple((x >> j) & 1 for j in range(n))


def flag(x, k=None):
    return bool(x & (x >> 1)) if k is None else x.bit_count() >= k


def common_masks(x, y, n):
    allowed = ((1 << n) - 1) ^ (x ^ y)
    mask = allowed
    while mask:
        yield mask
        mask = (mask - 1) & allowed


def conflict_graph(n, k=None):
    """Inputs to the reader include both old and new values of every changed index."""
    vertices = 1 << n
    edges = [0] * vertices
    examples = []
    for x, y in combinations(range(vertices), 2):
        if flag(x, k) != flag(y, k):
            continue
        for mask in common_masks(x, y, n):
            if flag(x ^ mask, k) != flag(y ^ mask, k):
                edges[x] |= 1 << y
                edges[y] |= 1 << x
                if x.bit_count() == y.bit_count() and mask.bit_count() == 1:
                    examples.append((x, y, mask))
                break
    return edges, examples


def members(mask):
    while mask:
        v = mask & -mask
        yield v.bit_length() - 1
        mask ^= v


def exact_coloring(edges):
    """DSATUR branch and bound with a witnessed clique as the lower bound."""
    n = len(edges)
    complete = (1 << n) - 1
    clique = []

    def extend(prefix, candidates):
        nonlocal clique
        if len(prefix) > len(clique):
            clique = prefix.copy()
        while candidates:
            if len(prefix) + candidates.bit_count() <= len(clique):
                return
            v = max(
                members(candidates), key=lambda i: (edges[i] & candidates).bit_count()
            )
            candidates ^= 1 << v
            extend([*prefix, v], candidates & edges[v])

    extend([], complete)
    colors = [-1] * n
    for i, v in enumerate(clique):
        colors[v] = i

    def choose(uncolored):
        def rank(v):
            used = {colors[w] for w in members(edges[v]) if colors[w] >= 0}
            return len(used), edges[v].bit_count(), -v

        return max(members(uncolored), key=rank)

    open_set = complete ^ sum(1 << v for v in clique)
    rest = open_set
    while rest:
        v = choose(rest)
        used = {colors[w] for w in members(edges[v])}
        colors[v] = next(i for i in range(n) if i not in used)
        rest ^= 1 << v
    best = colors.copy()
    upper = max(best) + 1
    search_nodes = 0
    for v in members(open_set):
        colors[v] = -1

    def improve(rest, count):
        nonlocal best, upper, search_nodes
        search_nodes += 1
        if count >= upper or upper == len(clique):
            return
        if not rest:
            best = colors.copy()
            upper = count
            return
        v = choose(rest)
        used = {colors[w] for w in members(edges[v])}
        for c in range(min(count + 1, upper - 1)):
            if c in used:
                continue
            colors[v] = c
            improve(rest ^ (1 << v), max(count, c + 1))
            colors[v] = -1

    improve(open_set, len(clique))
    if any(best[i] == best[j] for i, row in enumerate(edges) for j in members(row)):
        raise ValueError("Confusable old histories received equal states")
    return best, clique, search_nodes


def confirm_minimum(edges, colors, clique):
    """A second integer-programming formulation verifies a gap above the witnessed clique."""
    target = max(colors)
    if target < len(clique):
        return "matching_clique"
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_array

    n = len(edges)
    nr = n
    rows = []
    cols = []
    for v in range(n):
        rows.extend([v] * target)
        cols.extend(v * target + c for c in range(target))
    for i, adj in enumerate(edges):
        for j in members(adj):
            if i >= j:
                continue
            for c in range(target):
                rows.extend((nr, nr))
                cols.extend((i * target + c, j * target + c))
                nr += 1
    a = coo_array((np.ones(len(rows)), (rows, cols)), shape=(nr, n * target)).tocsc()
    lower = np.zeros(n * target)
    upper = np.ones(n * target)
    for c, v in enumerate(clique):
        lower[v * target + c] = 1
    policy = LinearConstraint(
        a, np.r_[np.ones(n), np.full(nr - n, -np.inf)], np.ones(nr)
    )
    fit = milp(
        np.zeros(n * target),
        integrality=np.ones(n * target),
        bounds=Bounds(lower, upper),
        constraints=policy,
        options={"time_limit": 45},
    )
    if fit.status != 2:
        raise ValueError(
            f"Independent coloring infeasibility check returned status {fit.status}"
        )
    return "smaller_palette_infeasible_milp"


@lru_cache(maxsize=32)
def distinguish(n, k=None):
    edges, examples = conflict_graph(n, k)
    colors, clique, nodes = exact_coloring(edges)
    decoder = {}
    symmetric = defaultdict(set)
    frequency = Counter()
    for x in range(1 << n):
        for new in range(1 << n):
            mask = x ^ new
            side = (flag(x, k), mask, x & mask)
            label = flag(new, k)
            key = (colors[x], *side)
            if decoder.setdefault(key, label) != label:
                raise ValueError("Color decoder failed native truth")
            bag = (x.bit_count(), *side)
            symmetric[bag].add(label)
            frequency[bag] += 1
    ambiguous = sum(frequency[b] for b in frequency if len(symmetric[b]) == 2)
    return dict(
        coloring=colors,
        clique=clique,
        minimum_verified=confirm_minimum(edges, colors, clique),
        states=max(colors) + 1,
        bits=max(colors).bit_length(),
        search_nodes=nodes,
        edges=sum(e.bit_count() for e in edges) // 2,
        symmetric_required_rereads=ambiguous,
        queries=(1 << n) ** 2,
        same_multiset_example=examples[0] if examples else None,
    )
