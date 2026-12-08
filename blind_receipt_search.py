"""Budgeted black-box search for an anchor-specific memory collision."""

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass

from blind_receipt_cases import Probe, dot

PRIOR = (
    "flag",
    "gap",
    "packed_gap",
    "total",
    "minimum",
    "maximum",
    "first",
    "last",
    "past",
    "weighted",
)
HELD = (
    "negated_nullable",
    "abs_packed",
    "second",
    "alternating",
    "range",
    "weighted_reverse",
    "trimmed",
    "quantized",
    "guarded",
    "pair_max",
)
SUFFICIENT = {"gap", "packed_gap", "negated_nullable", "abs_packed"}


def write(name, case, x):
    gap = dot(case.weights, x)
    if name == "flag":
        return int(gap > 0)
    if name == "gap":
        return gap
    if name == "packed_gap":
        return 7 * gap + x[0] % 7
    if name == "total":
        return sum(x)
    if name == "minimum":
        return min(x)
    if name == "maximum":
        return max(x)
    if name == "first":
        return x[0]
    if name == "last":
        return x[-1]
    if name == "past":
        return sum(x[: len(x) // 2])
    if name == "weighted":
        return sum((i + 1) * v for i, v in enumerate(x))
    if name == "negated_nullable":
        return -gap if gap else None
    if name == "abs_packed":
        return 11 * abs(gap) + x[-1] % 11
    if name == "second":
        return x[1]
    if name == "alternating":
        return sum(x[1::2])
    if name == "range":
        return max(x) - min(x)
    if name == "weighted_reverse":
        return sum((len(x) - i) * v for i, v in enumerate(x))
    if name == "trimmed":
        return sum(x) - min(x) - max(x)
    if name == "quantized":
        return gap // (3 if case.target < 0 else 100_000_000)
    if name == "guarded":
        return gap if x[0] % 5 else sum(x[1:])
    if name == "pair_max":
        return max(x[0], x[1])
    raise ValueError(f"Unknown writer {name}")


def emit(case, options, roster):
    return {
        n: tuple(
            write(n, case, rows) for rows in [case.before, *[p.rows for p in options]]
        )
        for n in roster
    }


def response(words, visited, a, mode):
    if mode == "anchor":
        return 0 if words[a] == words[0] else -1
    if mode != "tokens":
        raise ValueError("Unknown receipt interface")
    return next((i for i, j in enumerate(visited) if words[a] == words[j]), -1)


@dataclass(frozen=True)
class Test:
    """Public properties of one admissible replay, with hidden output entirely excluded."""

    probe: Probe
    same_sum: int
    same_min: int
    same_max: int
    same_focus: int
    relative_distance: int


def descriptors(case, options):
    x = case.before
    sorted_dist = sorted(set(p.distance for p in options))
    focus = max(range(len(x)), key=lambda i: abs(case.weights[i]))
    return [None] + [
        Test(
            p,
            int(sum(p.rows) == sum(x)),
            int(min(p.rows) == min(x)),
            int(max(p.rows) == max(x)),
            int(p.rows[focus] == x[focus]),
            sorted_dist.index(p.distance) + 1,
        )
        for p in options
    ]


class Planner:
    def __init__(self, case, options, matrix):
        self.rows = descriptors(case, options)
        self.names = tuple(matrix)
        self.matrix = tuple(matrix.values())
        self.prior = tuple(range(len(self.matrix)))
        self.cache = {}
        self.group_cache = {}
        self.static_cache = {}
        self.sql_cache = {}

    def actions(self, visited, allow_calibration):
        return tuple(
            sorted(
                (
                    a
                    for a in range(1, len(self.rows))
                    if a not in visited
                    and (allow_calibration or self.rows[a].probe.opposite)
                ),
                key=self.order,
            )
        )

    def order(self, a):
        p = self.rows[a].probe
        return (not p.opposite, p.distance, p.support, a)

    def hit(self, a, token):
        return self.rows[a].probe.opposite and token == 0

    def groups(self, prior, visited, a, mode):
        key = (prior, visited, a, mode)
        if key not in self.group_cache:
            groups = defaultdict(list)
            for h in prior:
                groups[response(self.matrix[h], visited, a, mode)].append(h)
            self.group_cache[key] = {k: tuple(v) for k, v in groups.items()}
        return self.group_cache[key]

    def choose_exact(self, prior, visited, budget, mode, allow_calibration):
        key = (prior, visited, budget, mode, allow_calibration)
        if key in self.cache:
            return self.cache[key]
        actions = self.actions(visited, allow_calibration)
        if not actions or not budget:
            return 0, None
        choice = (0, actions[0])
        best = (-1, -1)
        for a in actions:
            groups = self.groups(prior, visited, a, mode)
            hits = len(groups.get(0, ())) if self.rows[a].probe.opposite else 0
            value = hits
            if budget > 1:
                for token, group in groups.items():
                    if not self.hit(a, token):
                        value += self.choose_exact(
                            group, visited + (a,), budget - 1, mode, allow_calibration
                        )[0]
            if (value, hits) > best:
                best, choice = (value, hits), (value, a)
        self.cache[key] = choice
        return choice

    def static(self, q):
        if q in self.static_cache:
            return self.static_cache[q]
        actions = self.actions((0,), False)
        masks = {
            a: sum(
                1 << h for h, words in enumerate(self.matrix) if words[a] == words[0]
            )
            for a in actions
        }
        best, best_n = (), -1
        for selected in itertools.combinations(actions, min(q, len(actions))):
            mask = 0
            for a in selected:
                mask |= masks[a]
            if mask.bit_count() > best_n:
                best, best_n = selected, mask.bit_count()
        remaining = list(best)
        ordered = []
        covered = 0
        while remaining:
            a = max(remaining, key=lambda x: (masks[x] & ~covered).bit_count())
            remaining.remove(a)
            ordered.append(a)
            covered |= masks[a]
        self.static_cache[q] = tuple(ordered)
        return tuple(ordered)

    def model_choice(self, score, env, actions, prior, visited, budget, mode):
        key = (score, actions, prior, visited, budget, mode)
        if key in self.sql_cache:
            return self.sql_cache[key]
        best = None
        winner = None
        for a in actions:
            test = self.rows[a]
            groups = self.groups(prior, visited, a, mode)
            sizes = [len(group) for t, group in groups.items() if not self.hit(a, t)]
            params = {
                "opposite": int(test.probe.opposite),
                "support": test.probe.support,
                "distance_rank": test.relative_distance,
                "same_sum": test.same_sum,
                "same_min": test.same_min,
                "same_max": test.same_max,
                "same_focus": test.same_focus,
                "remaining": len(prior),
                "hits": len(prior) - sum(sizes),
                "branches": len(sizes),
                "largest": max(sizes, default=0),
                "budget": budget,
            }
            value, error = env.call(score, params, "no_table", 1)
            if error or value[0] is None:
                self.sql_cache[key] = None
                return None
            if best is None or value[0] > best:
                best, winner = value[0], a
        self.sql_cache[key] = winner
        return winner

    def run(
        self,
        words,
        method,
        q,
        mode="tokens",
        allow_calibration=False,
        score=None,
        env=None,
        seed=None,
    ):
        visited = (0,)
        prior = self.prior
        trace = []
        if method == "random":
            sequence = list(self.actions(visited, allow_calibration))
            random.Random(seed).shuffle(sequence)
        elif method == "static":
            sequence = self.static(q)
        for used in range(q):
            actions = self.actions(visited, allow_calibration)
            if not actions:
                break
            if method in ("static", "random"):
                if used >= len(sequence):
                    break
                a = sequence[used]
            elif method == "nearest":
                a = actions[0]
            elif method == "exact":
                a = (
                    self.choose_exact(
                        prior, visited, q - used, mode, allow_calibration
                    )[1]
                    if prior
                    else actions[0]
                )
            elif method == "model":
                a = self.model_choice(
                    score, env, actions, prior, visited, q - used, mode
                )
            else:
                raise ValueError("Unknown diagnostic")
            if a is None:
                return False, trace, True
            if a not in actions:
                raise ValueError("Replayed an unavailable state")
            t = response(words, visited, a, mode)
            trace.append({"probe": a, "response": t, "prior_size": len(prior)})
            if self.hit(a, t):
                return True, trace, False
            prior = self.groups(prior, visited, a, mode).get(t, ())
            visited = (*visited, a)
        return False, trace, False
