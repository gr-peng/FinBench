"""Predict opaque replay outcomes while the financial agent silently changes writers."""

import random
from functools import lru_cache

import numpy as np

import blind_receipt_search as single
import receipt_stream_search as stream

HAZARDS = (0.0, 1 / 32, 1 / 4, 1.0)
NOISE = 0.02
SWITCH = 1 / 16
CHALLENGE = ("range_guard", "first_pair_max", "last_gate", "packed_count")


@lru_cache(maxsize=1)
def programs():
    vectors = [h for h in stream.grammar(4) if isinstance(h, tuple)]
    forms = [(kind, h) for kind in ("raw", "indicator") for h in vectors if any(h)]
    # The zero function and all ways of storing the count each receive one prior slot.
    forms = [h for h in forms if h != ("indicator", (1, 1, 1, 1))]
    return (*forms, "public_flag", "min", "max", "count")


@lru_cache(maxsize=1)
def controlled():
    rng = random.Random("breadth-hidden-writers/4")
    forms = programs()
    raw = [h for h in forms if isinstance(h, tuple) and h[0] == "raw"]
    bits = [h for h in forms if isinstance(h, tuple) and h[0] == "indicator"]
    return (
        *rng.sample(raw, 4),
        *rng.sample(bits, 4),
        "min",
        "max",
        "count",
        "public_flag",
    )


def name(h):
    return h[0] + "/" + ",".join(map(str, h[1])) if isinstance(h, tuple) else h


def output(h, x, case):
    bits = tuple(int(v > case.threshold) for v in x)
    if isinstance(h, tuple):
        vals = bits if h[0] == "indicator" else x
        return sum(a * b for a, b in zip(h[1], vals, strict=True))
    if h == "public_flag":
        return int(sum(bits) >= case.count)
    if h == "min":
        return min(x)
    if h == "max":
        return max(x)
    if h == "count":
        return sum(bits)
    if h == "range_guard":
        return sum(x) if (x[0] // case.quantum) % 5 == 0 else max(x) - min(x)
    if h == "first_pair_max":
        return max(x[:2])
    if h == "last_gate":
        return sum(bits[:2]) if bits[-1] else sum(bits[-2:])
    if h == "packed_count":
        return 7 * sum(bits) + (x[0] // case.quantum) % 7
    raise ValueError(h)


class Episode(stream.ReplayPanel):
    def __init__(self, case, options, actual):
        rows = (case.before, *[p.rows for p in options])
        gram = {
            name(h): stream.tokenize(output(h, x, case) for x in rows)
            for h in programs()
        }
        hidden = {name(h): gram[name(h)] for h in controlled()}
        hidden.update(
            {h: stream.tokenize(output(h, x, case) for x in rows) for h in CHALLENGE}
        )
        live, self.invalid, self.deployed = stream.actual_model(
            case, options, actual, case.public()
        )
        super().__init__(case, options, gram, hidden | live)
        self.masks = {}

    def outcomes(self, visited):
        if visited not in self.masks:
            node = self.node(visited, "tokens")
            self.masks[visited] = np.asarray(
                [node == j for j in range(-1, len(visited))], dtype=float
            )
        return self.masks[visited]


class HazardTracker:
    def __init__(self, n_programs, hazards=HAZARDS, switch=0):
        h = len(hazards)
        self.hazards = np.asarray(hazards, dtype=float)[:, None]
        self.p = np.full((h, n_programs), 1 / n_programs)
        self.weights = np.full(h, 1 / h)
        self.switch = switch
        self.expert_loss = np.zeros(h)
        self.loss = 0.0
        self.dates = 0
        self.best_switch_path = np.zeros(h)

    def start_release(self):
        self.p = (1 - self.hazards) * self.p + self.hazards / self.p.shape[1]
        self.weights = (1 - self.switch) * self.weights + self.switch / len(
            self.weights
        )
        if self.dates and self.switch:
            # Minimum penalized loss of a hazard path ending in each expert.
            transition = np.full(
                (len(self.weights), len(self.weights)), self.switch / len(self.weights)
            )
            np.fill_diagonal(
                transition, 1 - self.switch + self.switch / len(self.weights)
            )
            self.best_switch_path = np.min(
                self.best_switch_path[:, None] - np.log(transition), axis=0
            )
        self.dates += 1

    def choose(self, ep, visited):
        mixture = np.einsum("i,ij->j", self.weights, self.p)
        distribution = np.einsum("tah,h->ta", ep.outcomes(visited), mixture)
        hits = distribution[1] * ep.opposite
        concentration = (distribution**2).sum(axis=0)
        candidates = [a for a in ep.order if a not in visited]
        return max(
            candidates,
            key=lambda a: (
                round(float(hits[a]), 12),
                -round(float(concentration[a]), 12),
            ),
        )

    def observe(self, ep, visited, a, token):
        predictions = ep.node(visited, "tokens")[a]
        likelihood = (1 - NOISE) * (predictions == token) + NOISE / (len(visited) + 1)
        likelihood_per_h = np.einsum("ij,j->i", self.p, likelihood)
        prediction = float(np.dot(self.weights, likelihood_per_h))
        losses = -np.log(likelihood_per_h)
        self.expert_loss += losses
        self.best_switch_path += losses
        self.loss -= np.log(prediction)
        self.p *= likelihood[None, :] / likelihood_per_h[:, None]
        self.weights *= likelihood_per_h / prediction
        return prediction


def play(ep, tracker, get_token, budget=2):
    """Only the selected replay can be queried. Its result is learned even on success."""
    tracker.start_release()
    visited = (0,)
    trace = []
    for _ in range(min(budget, len(ep.order))):
        a = tracker.choose(ep, visited)
        token = get_token(visited, a)
        prediction = tracker.observe(ep, visited, a, token)
        trace.append((a, token, prediction))
        if ep.opposite[a] and token == 0:
            return True, trace
        visited = (*visited, a)
    return False, trace


def responder(words):
    return lambda visited, action: single.response(words, visited, action, "tokens")
