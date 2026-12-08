"""Costed evidence acquisition with a deterministic settlement certificate."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod


UNKNOWN, STALE, MATCH, NO, YES = -2, -1, 0, 1, 2
REPORTS = (MATCH, NO, YES)
TARGETS = ("near", "likely", "approve", "deny")


@dataclass(frozen=True)
class Rule:
    target: str
    stamp_min: int


def parse(program):
    if not isinstance(program, dict) or set(program) != {"target", "stamp_min"}:
        raise ValueError("Expected a witness ranking target and a stamp threshold")
    rule = Rule(**program)
    if rule.target not in TARGETS or type(rule.stamp_min) is not int or not 0 <= rule.stamp_min <= 101:
        raise ValueError("Policy is outside the paid evidence language")
    return rule


def vote(report, cached):
    return cached if report == MATCH else report == YES


def positions(state, cached):
    yes, no = [], []
    for i, report in enumerate(state):
        if report in REPORTS:
            (yes if vote(report, cached[i]) else no).append(i)
    return tuple(yes), tuple(no)


def certificate(state, cached, threshold):
    yes, no = positions(state, cached)
    rejects = len(cached) - threshold + 1
    if len(yes) >= threshold:
        return True, yes[:threshold]
    if len(no) >= rejects:
        return False, no[:rejects]
    return None


def observe(state, choice, report):
    i, tool = choice
    observed = STALE if tool == "stamp" and report != MATCH else report
    return state[:i] + (observed,) + state[i + 1:]


def likelihoods(cached, risk, common_event):
    valid = common_event["match"]
    flip = common_event["flip"]
    rows = []
    for approval, level in zip(cached, risk, strict=True):
        p = valid[level]
        change = 1 - flip if approval else flip
        rows.append((p, (1 - p) * (1 - change), (1 - p) * change))
    return tuple(rows)


def prior(cached, risk, common_events, correlated):
    parts = [(event["weight"], likelihoods(cached, risk, event)) for event in common_events]
    if not correlated:
        marginals = tuple(tuple(sum(weight * rows[i][o] for weight, rows in parts) for o in REPORTS)
                          for i in range(len(cached)))
        parts = [(1.0, marginals)]
    return {world: sum(w * prod(row[value] for row, value in zip(rows, world, strict=True)) for w, rows in parts)
            for world in product(REPORTS, repeat=len(cached))}


class Planner:
    def __init__(self, cached, risk, threshold, fees, events, *, correlated):
        self.cached, self.threshold, self.fees = cached, threshold, fees
        self.prior = prior(cached, risk, events, correlated)
        self.solve = lru_cache(maxsize=None)(self._solve)
        self.distribution = lru_cache(maxsize=None)(self._distribution)

    def _distribution(self, state):
        support = [(world, weight) for world, weight in self.prior.items() if all(
            seen == UNKNOWN or (seen == STALE and actual != MATCH) or seen == actual
            for seen, actual in zip(state, world, strict=True)
        )]
        mass = sum(weight for _, weight in support)
        if mass <= 0:
            raise ValueError("The pricing prior excluded the actual type of evidence")
        return tuple((world, weight / mass) for world, weight in support)

    def options(self, state, budget):
        return tuple((i, tool) for i, x in enumerate(state) if x in (UNKNOWN, STALE)
                     for tool in ("stamp", "quote") if self.fees[tool] <= budget and (x != STALE or tool == "quote"))

    def branches(self, state, action):
        outcomes = {}
        for world, probability in self.distribution(state):
            next_state = observe(state, action, world[action[0]])
            outcomes[next_state] = outcomes.get(next_state, 0) + probability
        return outcomes

    def _solve(self, state, budget):
        if certificate(state, self.cached, self.threshold):
            return self.fees["commit"], None
        best, selected = self.fees["no_decision"], None
        for action in self.options(state, budget):
            fee = self.fees[action[1]]
            total = fee + sum(w * self.solve(next_state, budget - fee)[0]
                              for next_state, w in self.branches(state, action).items())
            if total < best - 1e-9:
                best, selected = total, action
        return best, selected

    def exact(self, state, budget):
        return self.solve(state, budget)[1]

    def greedy(self, state, budget):
        actions = self.options(state, budget)
        risk = self.distribution(state)
        yes, no = positions(state, self.cached)
        a, d = self.threshold - len(yes), len(state) - self.threshold + 1 - len(no)
        ranks = {}
        for i, tool in actions:
            gain = sum(w / (a if vote(world[i], self.cached[i]) else d) for world, w in risk
                       if tool == "quote" or world[i] == MATCH)
            ranks[i, tool] = gain / self.fees[tool]
        return min(actions, key=lambda a: (-ranks[a], self.fees[a[1]], a)) if actions else None

    def typed(self, state, budget, rule):
        actions = self.options(state, budget)
        if not actions:
            return None
        distribution = self.distribution(state)
        yes, no = positions(state, self.cached)
        if rule.target == "near":
            target = self.threshold - len(yes) < len(state) - self.threshold + 1 - len(no)
        elif rule.target == "likely":
            target = sum(w for world, w in distribution if self.truth(world)) >= 0.5
        else:
            target = rule.target == "approve"
        ranks = {}
        for i, tool in actions:
            probability = sum(w for world, w in distribution if world[i] == MATCH)
            if tool == "stamp" and probability * 100 + 1e-8 < rule.stamp_min and (i, "quote") in actions:
                continue
            if tool == "quote" and probability * 100 + 1e-8 >= rule.stamp_min and (i, "stamp") in actions:
                continue
            directional = sum(w for world, w in distribution if vote(world[i], self.cached[i]) == target
                              and (tool == "quote" or world[i] == MATCH))
            ranks[i, tool] = directional / self.fees[tool]
        return min(ranks, key=lambda a: (-ranks[a], self.fees[a[1]], a))

    def truth(self, world):
        return sum(vote(x, v) for x, v in zip(world, self.cached, strict=True)) >= self.threshold

    def hindsight(self, world, budget):
        actual = self.truth(world)
        needed = self.threshold if actual else len(world) - self.threshold + 1
        costs = sorted(self.fees["stamp"] if x == MATCH else self.fees["quote"] for x, cache in
                       zip(world, self.cached, strict=True) if vote(x, cache) == actual)
        total = sum(costs[:needed])
        return min(total + self.fees["commit"], self.fees["no_decision"]) if total <= budget else self.fees["no_decision"]


def fixed(planner, state, budget, use_stamp):
    valid = planner.options(state, budget)
    if not use_stamp:
        valid = tuple(a for a in valid if a[1] == "quote")
    return valid[0] if valid else None


def execute(planner, world, budget, choose):
    state = (UNKNOWN,) * len(world)
    spend, history = 0, []
    proof = certificate(state, planner.cached, planner.threshold)
    while proof is None:
        action = choose(state, budget - spend)
        if action is None:
            break
        if action not in planner.options(state, budget - spend):
            raise ValueError("An evidence selector attempted an unavailable purchase")
        i, tool = action
        spend += planner.fees[tool]
        state = observe(state, action, world[i])
        history.append(dict(i=i, tool=tool, observed=state[i]))
        proof = certificate(state, planner.cached, planner.threshold)
    if proof is not None and proof[0] != planner.truth(world):
        raise ValueError("A decision conflicted with authority")
    fee = spend + (planner.fees["commit"] if proof else 0)
    return dict(verified=int(proof is not None), authorized=int(proof is not None and proof[0]),
                fees=fee, objective=fee + (planner.fees["no_decision"] if proof is None else 0),
                lookups=len(history), evidence=list(proof[1]) if proof else [], history=history)
