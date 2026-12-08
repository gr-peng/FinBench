"""Compile the benchmark's binary full-match regex submissions to finite transition tables."""

from collections import defaultdict
import re
from re import _constants as op
from re import _parser

from receipt_regular_specs import Automaton


def compile_pattern(pattern, *, equivalent_syntax=False):
    if not isinstance(pattern, str) or not 0 < len(pattern) <= 240:
        raise ValueError(
            "Expected a nonempty binary regular expression of at most 240 characters"
        )
    if equivalent_syntax:
        pattern = pattern.replace("(?:", "(")
    if re.fullmatch(r"[01.\[\]()|*+?{},0-9^$]+", pattern) is None or "(?" in pattern:
        raise ValueError("Unsupported regular-expression syntax")
    # Absolute anchors at the boundaries are redundant for this full-match interface.
    if pattern.startswith("^"):
        pattern = pattern[1:]
    if pattern.endswith("$"):
        pattern = pattern[:-1]
    try:
        tree = _parser.parse(pattern, 0)
    except (re.error, OverflowError, RecursionError) as exc:
        raise ValueError(str(exc)) from exc
    edges = []

    def state():
        if len(edges) >= 512:
            raise ValueError("Regex exceeds the NFA state limit")
        edges.append(defaultdict(set))
        return len(edges) - 1

    def path(nodes, start, end):
        cursor = start
        for i, (operation, value) in enumerate(nodes):
            nxt = end if i == len(nodes) - 1 else state()
            if operation == op.LITERAL:
                if value not in (48, 49):
                    raise ValueError("Use binary literals 0 and 1")
                edges[cursor][value - 48].add(nxt)
            elif operation == op.ANY:
                for b in (0, 1):
                    edges[cursor][b].add(nxt)
            elif operation == op.IN:
                for symbol, code in value:
                    if symbol != op.LITERAL or code not in (48, 49):
                        raise ValueError("Use a binary character class")
                    edges[cursor][code - 48].add(nxt)
            elif operation == op.SUBPATTERN:
                _, add, remove, inner = value
                if add or remove:
                    raise ValueError("Flags are unavailable")
                path(inner, cursor, nxt)
            elif operation == op.BRANCH:
                for branch in value[1]:
                    path(branch, cursor, nxt)
            elif operation == op.MAX_REPEAT or (
                equivalent_syntax and operation == op.MIN_REPEAT
            ):
                low, high, inner = value
                if low > 12 or (high != op.MAXREPEAT and high > 12):
                    raise ValueError("Bounded repetitions must be at most twelve")
                ptr = cursor
                for _ in range(low):
                    dest = state()
                    path(inner, ptr, dest)
                    ptr = dest
                if high == op.MAXREPEAT:
                    # Isolate a looping copy so a group's other outgoing branches cannot enter its loop.
                    left, right = state(), state()
                    edges[ptr][None].update((left, nxt))
                    path(inner, left, right)
                    edges[right][None].update((left, nxt))
                else:
                    for _ in range(high - low):
                        edges[ptr][None].add(nxt)
                        dest = state()
                        path(inner, ptr, dest)
                        ptr = dest
                    edges[ptr][None].add(nxt)
            else:
                raise ValueError("Operator outside the binary regex grammar")
            cursor = nxt
        if not nodes:
            edges[start][None].add(end)

    start, goal = state(), state()
    path(tree, start, goal)

    def closure(items):
        new = set(items)
        todo = list(new)
        while todo:
            for reach in edges[todo.pop()].get(None, ()):
                if reach not in new:
                    new.add(reach)
                    todo.append(reach)
        return frozenset(new)

    first = closure({start})
    order = [first]
    idx = {first: 0}
    moves = []
    for subset in order:
        row = []
        for b in (0, 1):
            target = closure(v for s in subset for v in edges[s].get(b, ()))
            if target not in idx:
                if len(order) >= 256:
                    raise ValueError("Regex exceeds the DFA state limit")
                idx[target] = len(order)
                order.append(target)
            row.append(idx[target])
        moves.append(tuple(row))
    return Automaton(tuple(moves), frozenset(i for w, i in idx.items() if goal in w))
