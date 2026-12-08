"""A reusable equality-based receipt verifier and bounded counterexample selector."""

from collections import Counter
from functools import reduce
from operator import or_


class ScopeGate:
    """Interpret a set of possible evidence bindings without assuming a tool schema."""

    def __init__(self, fields):
        self.fields = tuple(fields)
        if len(set(self.fields)) != len(self.fields) or not self.fields:
            raise ValueError("Scope fields must be nonempty and distinct")
        self.rules = range(1 << len(self.fields))

    def mask(self, fields):
        fields = set(fields)
        return sum(
            1 << index for index, name in enumerate(self.fields) if name in fields
        )

    def names(self, rule):
        return tuple(
            name for index, name in enumerate(self.fields) if rule & (1 << index)
        )

    def compare(self, origin, target):
        # Missing metadata cannot establish equality, even if missing from both.
        return self.mask(
            {
                name
                for name in self.fields
                if origin.get(name) is None
                or target.get(name) is None
                or origin[name] != target[name]
            }
        )

    @staticmethod
    def accepts(rule, changed):
        return rule is not None and not rule & changed

    def fit(self, observations, candidates=None):
        observations = tuple(observations)
        return tuple(
            rule
            for rule in (self.rules if candidates is None else candidates)
            if all(
                self.accepts(rule, change) == valid for change, valid in observations
            )
        )

    @staticmethod
    def compile(candidates):
        """Compile the intersection of every possible rule's acceptance decisions."""
        return reduce(or_, candidates) if candidates else None

    def compile_observations(self, observations):
        """Compile all consistent conjunctions without enumerating candidates."""
        return self.compile_bounds((change, change, valid) for change, valid in observations)

    def compile_bounds(self, observations):
        """Compile when every observed difference set is bounded by two masks."""
        positive_changes = 0
        rejected = []
        for lower, upper, valid in observations:
            if lower & ~upper:
                raise ValueError("A confirmed difference is excluded by its upper bound")
            if valid:
                positive_changes |= lower
            else:
                rejected.append(upper)
        rule = self.rules[-1] & ~positive_changes
        if any(self.accepts(rule, change) for change in rejected):
            return None
        return rule

    def branches(self, rules, change):
        return (
            tuple(rule for rule in rules if self.accepts(rule, change)),
            tuple(rule for rule in rules if not self.accepts(rule, change)),
        )

    def unresolved(self, candidates, deployment):
        if not candidates:
            return sum(deployment.values())
        stricter = self.compile(candidates)
        return sum(
            count
            for change, count in deployment.items()
            if not self.accepts(stricter, change)
            and any(self.accepts(rule, change) for rule in candidates)
        )

    def next_query(self, rules, patterns, deployment=None):
        """Use only projected inputs, with an optional weight for unresolved decisions."""
        best, rank = None, (0, 0)
        for change in patterns:
            agree, disagree = self.branches(rules, change)
            balance = min(len(agree), len(disagree))
            if not balance:
                continue
            saved = (
                -max(
                    self.unresolved(branch, deployment) for branch in (agree, disagree)
                )
                if deployment
                else 0
            )
            proposed = (saved, balance)
            if best is None or proposed > rank:
                best, rank = change, proposed
        return best

    def next_coverage_query(self, rules, patterns, deployment):
        """Rank a probe by expected new certified requests under uniform candidates."""
        current = self.compile(rules)
        pending = {
            change: count for change, count in deployment.items()
            if not self.accepts(current, change)
        }
        best, rank = None, (0, 0)
        for change in patterns:
            agree, disagree = self.branches(rules, change)
            if not agree or not disagree:
                continue
            gain = 0
            for branch in (agree, disagree):
                compiled = self.compile(branch)
                released = sum(
                    count for pattern, count in pending.items()
                    if self.accepts(compiled, pattern)
                )
                gain += released * len(branch)
            proposed = (gain, min(len(agree), len(disagree)))
            if proposed > rank:
                best, rank = change, proposed
        return best

    def certify(self, origin, target, candidates):
        return self.accepts(self.compile(candidates), self.compare(origin, target))


def contradictory(observations):
    """Find projections shared by opposing independently verified outcomes."""
    counts = Counter(observations)
    return {
        change: (counts[(change, False)], counts[(change, True)])
        for change, valid in counts
        if not valid and (change, True) in counts
    }
