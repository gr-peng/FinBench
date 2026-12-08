"""Revalidate the direction of a paid receipt's action rule from settled bills."""

from collections import deque
from dataclasses import dataclass
from math import inf


@dataclass(frozen=True)
class Evidence:
    index: int
    report: int
    q: float
    model_slope: float
    score: float
    gap: tuple[float, float]


@dataclass(frozen=True)
class Contrast:
    dates: tuple[int, int]
    q: float
    limits: tuple[float, float]

    def threshold(self, fee):
        variance = self.q * (1 - self.q)
        return fee / variance if variance > 0 else inf


def distance(left, right):
    return abs(left.q - right.q) + (abs(left.score - right.score)
                                    + abs(left.model_slope - right.model_slope)) / 6


def pair(left, right):
    if left.report == right.report:
        raise ValueError("A receipt contrast needs both reply types")
    match, stale = (left, right) if left.report == 0 else (right, left)
    a, b = match.gap
    c, d = stale.gap
    center = stale.score - match.score
    return Contrast((left.index, right.index), (left.q + right.q) / 2, (c - b - center, d - a - center))


def mean_limits(pairs):
    return tuple(sum(p.limits[j] for p in pairs) / len(pairs) for j in range(2))


class Cell:
    """Collect disjoint matched comparisons and track one incumbent direction."""

    def __init__(self, direction, cfg):
        self.direction = direction
        self.pending = []
        self.pairs = deque(maxlen=cfg["long_window"])
        self.replies = deque(maxlen=2 * cfg["frequency_window"])
        self.confirmed = deque(maxlen=cfg["short_window"])
        self.proposal = []
        self.paused = False
        self.installed = False
        self.alarms = 0
        self.last_frequency_alarm = -inf

    def register(self, evidence, fee, cfg, style):
        """Called only after all decisions on the release date are committed."""
        age = cfg["pair_age"]
        self.pending = [old for old in self.pending if evidence.index - old.index <= age]
        role = min(
            (old for old in self.pending if evidence.report != old.report),
            key=lambda old: (distance(old, evidence), -old.index), default=None,
        )
        observation = None
        if role is not None and distance(role, evidence) <= cfg["caliper"]:
            self.pending.remove(role)
            observation = pair(role, evidence)
            self.pairs.append(observation)
        else:
            self.pending.append(evidence)

        self.replies.append(evidence.report - evidence.q)
        if style == "frequency":
            width = cfg["frequency_window"]
            if len(self.replies) == 2 * width and evidence.index - self.last_frequency_alarm > width:
                seq = list(self.replies)
                if abs(sum(seq[-width:]) - sum(seq[:width])) > width * cfg["frequency_delta"]:
                    self.alarms += 1
                    self.last_frequency_alarm = evidence.index
                    recent = [p for p in self.pairs if p.dates[-1] >= evidence.index - width]
                    self.pairs.clear()
                    self.pairs.extend(recent)
                    return observation, "alarm"
        if style == "witness" and observation is not None:
            return observation, self.consider(observation, fee, cfg["confirmations"])
        return observation, None

    def consider(self, observation, fee, confirmations):
        lo, hi = observation.limits
        bound = observation.threshold(fee)
        incumbent_ceiling = hi if self.direction == 1 else -lo
        support = 1 if lo > bound else -1 if hi < -bound else 0
        paused_now = not self.paused and incumbent_ceiling <= bound
        if paused_now:
            self.paused = True
            self.alarms += 1
            self.proposal.clear()
            self.confirmed.clear()
            self.pending.clear()
        if not support:
            self.proposal.clear()
            return "pause" if paused_now else None
        if self.paused or not self.installed:
            if self.proposal and self.proposal[-1][0] != support:
                self.proposal.clear()
            self.proposal.append((support, observation))
            if len(self.proposal) >= confirmations:
                self.direction = support
                self.confirmed.extend(p for _, p in self.proposal)
                self.proposal.clear()
                self.paused, self.installed = False, True
                return "install"
        elif support == self.direction:
            self.confirmed.append(observation)
        return "pause" if paused_now else None

    def limits(self, law, style, cfg):
        nominal = (law.slope, law.slope)
        if style == "witness":
            if self.paused:
                return (0, 0), 0
            if self.confirmed:
                return mean_limits(self.confirmed), len(self.confirmed)
            return nominal, 0
        if style in ("frequency", "short", "long"):
            width = cfg["short_window"] if style == "short" else cfg["long_window"]
            recent = list(self.pairs)[-width:]
            if len(recent) >= cfg["confirmations"]:
                return mean_limits(recent), len(recent)
        return nominal, 0
