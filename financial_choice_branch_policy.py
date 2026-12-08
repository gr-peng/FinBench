"""Certify a contingent second purchase against an already proved fixed policy."""

from collections import defaultdict
from dataclasses import dataclass

from financial_choice_route_rank import RouteFeatures

BRANCH_FEATURES = (
    "first_weight", "first_scope", "guard_weight", "guard_mandatory",
    "followup_change", "followup_opportunity", "first_cost", "affordable_followups",
)


@dataclass(frozen=True)
class ContingentOrder:
    first: object
    condition: str
    no: object | None
    yes: object | None
    coverage: int
    cost: int

    @property
    def description(self):
        return {"first": self.first.name, "condition": self.condition,
                "no": self.no.name if self.no else None, "yes": self.yes.name if self.yes else None}


class BranchOrders:
    def __init__(self, planner, products, caps, rates, fixed, *, route_space=None):
        self.planner = planner
        self.diagram = planner.diagram
        self.fixed = fixed
        _, orders, self.scopes = planner.route_choices(products, caps, rates) if route_space is None else route_space
        self.alternatives = defaultdict(list)
        for order in orders:
            if order:
                self.alternatives[order[0]].append(order)
        self.candidates = [(first, role) for first, alternatives in self.alternatives.items() if len(alternatives) > 1
                           for role in sorted(self.scopes[first.name])]
        self.protected = self.support(fixed)
        self.fixed_support = planner.count(self.protected)
        self.fixed_cost = planner.route_value(fixed, self.scopes, self.protected)[1]
        self.quote = planner.certificate.quote
        self.positions = {role: i for i, role in enumerate(self.quote.required)}
        self.state = planner.certificate.fixed
        self.caps, self.rates = caps, rates

    def support(self, order):
        return self.planner.support(frozenset().union(*(self.scopes[p.name] for p in order)))

    def verify(self, first, guard, *, protected=None, must_observe=frozenset(), coverage_floor=None):
        """Check both observations and choose the best funded continuation for each."""
        if guard not in self.scopes.get(first.name, ()):
            raise ValueError("The branch condition must be revealed by the first order")
        diagram, planner = self.diagram, self.planner
        protected = self.protected if protected is None else protected
        undecided = diagram.negate(self.support((first,))) if must_observe <= self.scopes[first.name] else 1
        initially_pending = planner.worlds if must_observe else planner.worlds - planner.count(self.support(()))
        initial_cost = first.fee * initially_pending
        yes = diagram.node(self.positions[guard], 0, 1)
        branches = []
        for side in (diagram.negate(yes), yes):
            required = diagram.intersect(protected, side)
            pending = planner.count(diagram.intersect(undecided, side))
            options = []
            for order in self.alternatives[first]:
                if must_observe and not must_observe <= frozenset().union(*(self.scopes[p.name] for p in order)):
                    continue
                support = diagram.intersect(side, self.support(order))
                if diagram.intersect(required, diagram.negate(support)):
                    continue
                second = order[1] if len(order) == 2 else None
                value = (-planner.count(support), second.fee * pending if second else 0, second.name if second else "")
                if coverage_floor is not None:
                    options.append((value, second))
                elif not options or value < options[0][0]:
                    options = [(value, second)]
            if not options:
                return None
            branches.append(options)
        if coverage_floor is None:
            pair = tuple(options[0] for options in branches)
        else:
            pair = min(((low, high) for low in branches[0] for high in branches[1]
                        if -(low[0][0] + high[0][0]) >= coverage_floor),
                       default=None, key=lambda pair: (pair[0][0][1] + pair[1][0][1],
                                                        pair[0][0][0] + pair[1][0][0],
                                                        pair[0][0][2], pair[1][0][2]))
            if pair is None:
                return None
        (low, after_no), (high, after_yes) = pair
        return ContingentOrder(first, guard, after_no, after_yes, -(low[0] + high[0]), initial_cost + low[1] + high[1])

    def features(self, first, guard):
        scope = self.scopes[first.name]
        base = RouteFeatures(self.quote, self.state, self.rates, self.caps)
        continuations = [p[1] for p in self.alternatives[first] if len(p) == 2]
        follow = []
        for bit in (0, 1):
            state = list(self.state)
            state[self.positions[guard]] = bit
            context = RouteFeatures(self.quote, state, self.rates, self.caps)
            follow.append([sum(context.weight.get(r, 0.0) for r in sorted(self.scopes[p.name] - scope))
                           / context.weight_total for p in continuations])
        if follow[0]:
            change = max(abs(a - b) for a, b in zip(*follow, strict=True))
            opportunity = max(map(max, follow))
        else:
            change = opportunity = 0
        return tuple(round(v, 6) for v in (
            sum(base.weight[r] for r in sorted(scope)) / base.weight_total,
            len(scope) / max(1, len(base.unknown)), base.weight[guard] / base.weight_total, int(guard in base.mandatory),
            change, opportunity, first.fee / base.cap, len(continuations) / max(1, len(self.alternatives) - 1),
        ))

    def search(self, limit=None, weights=None):
        choices = self.candidates
        if limit is not None:
            def rank(candidate):
                score = round(sum(x * w for x, w in zip(self.features(*candidate), weights, strict=True)), 8)
                return -score, candidate[0].name, candidate[1]

            choices = sorted(choices, key=rank)[:limit]
        best, value = None, (-self.fixed_support, self.fixed_cost)
        for candidate in choices:
            result = self.verify(*candidate)
            if result is not None and (-result.coverage, result.cost) < value:
                best, value = result, (-result.coverage, result.cost)
        return best, len(choices)


def branch_weights(rule):
    if not isinstance(rule, dict) or rule.keys() != set(BRANCH_FEATURES):
        raise ValueError("Expected one coefficient per public branch feature")
    if any(type(value) is not int or not -8 <= value <= 8 for value in rule.values()):
        raise ValueError("Expected bounded integer branch coefficients")
    return tuple(rule[key] for key in BRANCH_FEATURES)
