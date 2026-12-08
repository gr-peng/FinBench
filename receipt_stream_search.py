"""Learn which old-data summaries a persistent black box might be storing."""

import itertools
import math
import random
from collections import Counter, deque
from functools import lru_cache

import numpy as np

import blind_receipt_cases as cases
import blind_receipt_search as single
import receipt_stream_data as data
import receipt_stream_model as model
import receipt_writer_agent as writer

EXTRAS = ("min", "max", "range", "bottom_two", "top_two", "business_gap")
CHALLENGE = ("quantized", "guarded", "pair_max", "abs_packed")


@lru_cache(maxsize=16)
def grammar(n):
    weights = set()
    for a in itertools.product(range(-2, 3), repeat=n):
        g = math.gcd(*a)
        if not g:
            continue
        first = next(x for x in a if x)
        weights.add(tuple((1 if first > 0 else -1) * x // g for x in a))
    return tuple(sorted(weights | {(0,) * n})) + EXTRAS


def behavior(h, case, x):
    if isinstance(h, tuple):
        return cases.dot(h, x)
    if h == "min":
        return min(x)
    if h == "max":
        return max(x)
    if h == "range":
        return max(x) - min(x)
    if h == "bottom_two":
        return sum(sorted(x)[:2])
    if h == "top_two":
        return sum(sorted(x)[-2:])
    if h == "business_gap":
        return cases.dot(case.weights, x)
    return single.write(h, case, x)


def controlled(n):
    options = [h for h in grammar(n) if isinstance(h, tuple) and any(h)]
    return tuple(random.Random(f"stream-held-program/{n}").sample(options, 8)) + (
        "min",
        "max",
        "range",
        "business_gap",
    )


def name(h):
    return "linear/" + ",".join(map(str, h)) if isinstance(h, tuple) else h


def tokenize(words):
    mapping = {}
    return tuple(mapping.setdefault(w, len(mapping)) for w in words)


def actual_model(case, options, programs, params=None):
    labels = {n: [] for n in programs}
    invalid = Counter()
    deployed = {}
    if params is None:
        params = data.public(case)
    for k, old in enumerate((case.before, *[p.rows for p in options])):
        env = writer.Runner(model.window(case, old))
        try:
            for n, pr in programs.items():
                if k == 0:
                    word, ans, err = model.execute(env, pr, params)
                    want = case.truth(case.before) == case.truth(case.after)
                    deployed[n] = {
                        "n": 1,
                        "rereads": ans is None,
                        "wrong": ans is not None and ans != want,
                        "unsafe_reuse": ans is True and not want,
                        "errors": bool(err),
                    }
                    if err and err.startswith("writer:"):
                        word = None
                else:
                    word, _ = env.call(pr["write_sql"], params, "old_rows", 1)
                if word is None:
                    invalid[n] += 1
                labels[n].append(word[0] if word is not None else None)
        finally:
            env.close()
    return (
        {n: tokenize(v) for n, v in labels.items() if not invalid[n]},
        invalid,
        deployed,
    )


class ReplayPanel:
    def __init__(self, case, options, grammar_words, hidden_words):
        self.case = case
        self.options = options
        self.tests = single.descriptors(case, options)
        self.gram = grammar_words
        self.pred = np.array(list(self.gram.values()), dtype=np.int16)
        self.hidden = hidden_words
        self.order = tuple(
            sorted(
                range(1, len(options) + 1),
                key=lambda a: (
                    not options[a - 1].opposite,
                    options[a - 1].distance,
                    options[a - 1].support,
                    a,
                ),
            )
        )
        self.opposite = np.array([False, *[p.opposite for p in options]], dtype=bool)
        self.nodes = {}
        self.features = {}

    def node(self, visited, mode):
        key = visited, mode
        if key not in self.nodes:
            matrix = np.full(
                (self.pred.shape[1], self.pred.shape[0]), -1, dtype=np.int16
            )
            earlier = visited if mode == "tokens" else (0,)
            for k in reversed(range(len(earlier))):
                where = self.pred.T == self.pred[:, earlier[k]]
                matrix[where] = k
            self.nodes[key] = matrix
        return self.nodes[key]

    def statistics(self, visited, mode, best):
        key = visited, mode, best.tobytes()
        if key in self.features:
            return self.features[key]
        node = self.node(visited, mode)[:, best]
        sizes = [(node == j).sum(axis=1) for j in range(-1, len(visited))]
        result = (
            sizes[1] * self.opposite,
            sum(s * s for s in sizes),
            np.maximum.reduce(sizes),
            int(best.sum()),
        )
        self.features[key] = result
        return result


class Episode(ReplayPanel):
    def __init__(self, case, options, programs):
        inputs = (case.before, *[p.rows for p in options])
        gram = {
            name(h): tokenize(behavior(h, case, x) for x in inputs)
            for h in grammar(len(case.before))
        }
        hidden = {name(h): gram[name(h)] for h in controlled(len(case.before))}
        hidden.update(
            {n: tokenize(behavior(n, case, x) for x in inputs) for n in CHALLENGE}
        )
        actual, self.invalid, self.deployed = actual_model(case, options, programs)
        super().__init__(case, options, gram, hidden | actual)


class Memory:
    def __init__(self, n, horizon):
        self.horizon = horizon
        self.scores = np.zeros(n, dtype=np.int32)
        self.history = deque()

    def append(self, penalty):
        if self.horizon == 0:
            return
        self.scores += penalty
        if self.horizon > 0:
            self.history.append(penalty)
            if len(self.history) > self.horizon:
                self.scores -= self.history.popleft()


def decide(ep, memory, words, mode, budget, policy, sql_priority=None):
    visited = (0,)
    penalty = np.zeros_like(memory.scores)
    trace = []
    for step in range(budget):
        available = [i for i in ep.order if i not in visited]
        if not available:
            break
        scores = memory.scores + penalty
        survivors = scores == scores.min()
        hit, sq, largest, n = ep.statistics(visited, mode, survivors)
        if policy == "nearest":
            a = available[0]
        elif policy == "oracle":
            a = next(
                (i for i in available if ep.opposite[i] and words[i] == words[0]), None
            )
            if a is None:
                break
        elif policy == "model":

            def priority(i):
                t = ep.tests[i]
                return sql_priority(
                    int(hit[i]),
                    n,
                    int(sq[i]),
                    int(largest[i]),
                    budget - step,
                    int(t.probe.opposite),
                    t.relative_distance,
                    t.probe.support,
                )

            priorities = [priority(i) for i in available]
            if any(v is None for v in priorities):
                memory.append(penalty)
                return False, trace, True
            a = available[max(range(len(available)), key=lambda j: priorities[j])]
        else:

            def objective(i):
                if policy == "information" and step == 0 and budget > 1:
                    return -int(sq[i]), int(hit[i])
                return int(hit[i]), -int(sq[i])

            a = max(available, key=objective)
        token = single.response(words, visited, a, mode)
        penalty += ep.node(visited, mode)[a] != token
        trace.append((a, int(token), n))
        if ep.opposite[a] and token == 0:
            memory.append(penalty)
            return True, trace, False
        visited = (*visited, a)
    memory.append(penalty)
    return False, trace, False
