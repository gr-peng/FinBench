"""Cost-bounded experiment selection with separate approval and diagnostic state."""

from collections import Counter, defaultdict
from functools import cache
from math import log2

HOLD = "hold"
AUDIT = "audit-c"


class DecisionProblem:
    def __init__(
        self, models, costs, approvals, weights, require_audit, audit_probe=AUDIT
    ):
        self.models = tuple(models)
        self.costs = costs
        self.approvals = approvals
        self.weights = tuple(weights)
        self.require_audit = require_audit
        self.audit_probe = audit_probe
        self.initial = tuple(range(len(models)))
        self.partitions = cache(self._partitions)
        self.optimal = cache(self._optimal)

    def _partitions(self, states, probe):
        buckets = defaultdict(list)
        for state in states:
            buckets[self.models[state]["observations"][probe]].append(state)
        return {value: tuple(members) for value, members in buckets.items()}

    def retain(self, states, probe, observed):
        return self.partitions(states, probe).get(observed, ())

    def certified(self, states):
        labels = {self.models[state]["decision"] for state in states}
        if not labels or labels == {HOLD}:
            return HOLD
        if len(labels) == 1 and not self.require_audit:
            return next(iter(labels))
        return None

    def classify(self, states, observations):
        if self.audit_probe in observations:
            return self.approvals.get(observations[self.audit_probe], HOLD)
        return self.certified(states)

    def mass(self, states):
        return sum(self.weights[state] for state in states)

    def correct_mass(self, states, declaration):
        return sum(
            self.weights[state]
            for state in states
            if self.models[state]["decision"] == declaration
        )

    def informative_probes(self, states, budget):
        """Omit redundant partitions and strictly dominated prices."""
        unique = {}
        for name, cost in self.costs.items():
            if cost > budget:
                continue
            partition = self.partitions(states, name)
            if name == self.audit_probe:
                unique[(self.audit_probe,)] = name
                continue
            if len(partition) < 2:
                continue
            split = tuple(sorted(partition.values()))
            incumbent = unique.get(split)
            if incumbent is None or (cost, name) < (self.costs[incumbent], incumbent):
                unique[split] = name
        return tuple(sorted(unique.values()))

    def _optimal(self, states, budget):
        """Maximize weighted correct decisions, then minimize weighted cost."""
        decision = self.certified(states)
        if decision is not None:
            return self.correct_mass(states, decision), 0, None
        best = self.correct_mass(states, HOLD), 0, None
        mass = self.mass(states)
        for probe in self.informative_probes(states, budget):
            cost = self.costs[probe]
            children = self.partitions(states, probe)
            if probe == self.audit_probe:
                good = sum(
                    self.correct_mass(group, self.approvals.get(result, HOLD))
                    for result, group in children.items()
                )
                spent = cost * mass
            else:
                subtrees = [
                    self.optimal(group, budget - cost) for group in children.values()
                ]
                good = sum(child[0] for child in subtrees)
                spent = cost * mass + sum(child[1] for child in subtrees)
            if (good, -spent) > (best[0], -best[1]):
                best = good, spent, probe
        return best

    def immediate_gain(self, states, probe):
        baseline = self.correct_mass(states, HOLD)
        certified = 0
        for outcome, group in self.partitions(states, probe).items():
            if probe == self.audit_probe:
                result = self.approvals.get(outcome, HOLD)
            else:
                result = self.certified(group) or HOLD
            certified += self.correct_mass(group, result)
        return certified - baseline

    def entropy(self, states, probe):
        mass = self.mass(states)
        parts = [
            self.mass(group) / mass for group in self.partitions(states, probe).values()
        ]
        return -sum(p * log2(p) for p in parts if p)

    def step(self, method, states, balance, observations, prescribed=()):
        if self.classify(states, observations) is not None or not balance:
            return None
        if method == "exact":
            return self.optimal(states, balance)[2]
        if method in ("fixed", "audit_first"):
            order = (
                ((self.audit_probe,) + prescribed)
                if method == "audit_first"
                else prescribed + (self.audit_probe,)
            )
            return next(
                (
                    option
                    for option in order
                    if option not in observations
                    and self.costs.get(option, balance + 1) <= balance
                ),
                None,
            )
        if method not in ("entropy", "greedy"):
            raise ValueError(f"Unknown selector: {method}")
        options = self.informative_probes(states, balance)
        if not options:
            return None
        return max(
            options,
            key=lambda x: (
                self.immediate_gain(states, x) / self.costs[x]
                if method == "greedy"
                else 0.0,
                self.entropy(states, x) / self.costs[x],
            ),
        )

    def play(self, world, budget, select):
        observations = {}
        states = self.initial
        remaining = budget
        while self.classify(states, observations) is None and remaining:
            probe = select(states, remaining, observations)
            if (
                not isinstance(probe, str)
                or probe not in self.costs
                or probe in observations
                or self.costs[probe] > remaining
            ):
                break
            result = world["observations"][probe]
            observations[probe] = result
            remaining -= self.costs[probe]
            states = self.retain(states, probe, result)
        return {
            "declaration": self.classify(states, observations) or HOLD,
            "observations": observations,
            "remaining": remaining,
            "spent": budget - remaining,
            "survivors": len(states),
            "audit": self.audit_probe in observations,
            "viable_approvals": sorted(
                {
                    self.models[state]["decision"]
                    for state in states
                    if self.models[state]["decision"] != HOLD
                }
            ),
        }


def class_weights(models, allow=1, deny=1):
    """Assign a total prior weight ratio of allow:deny using integers."""
    count = Counter(row["decision"] != HOLD for row in models)
    if not count[True] or not count[False]:
        raise ValueError("The design library must cover publish and withhold decisions")
    return [
        allow * count[False] if row["decision"] != HOLD else deny * count[True]
        for row in models
    ]
