"""Compare terminal evidence orders by exact symbolic settlement support."""

from dataclasses import replace
from functools import cache
from itertools import permutations

from financial_choice_aggregate_plan import aggregate_advance
from financial_choice_proof import UNKNOWN, Certificate


class SymbolicBundles:
    """Condition on a paid prefix, then count certified worlds without listing them."""

    def __init__(self, quote, actions, state, *, max_nodes=50000, minimum=False, order=None):
        self.state = state
        self.actions = actions
        self.positions = {role: i for i, role in enumerate(quote.required)}
        self.order = tuple(range(len(state)))
        if order is not None:
            unknown = {role for role, bit in zip(quote.required, state, strict=True) if bit == UNKNOWN}
            if len(order) != len(unknown) or set(order) != unknown:
                raise ValueError("The symbolic order must permute all unknown roles")
            known = tuple(i for i, bit in enumerate(state) if bit != UNKNOWN)
            self.order = (*known, *(self.positions[role] for role in order))
            options = tuple(replace(o, tiers=tuple(replace(t, weights=self.reindex(t.weights)) for t in o.tiers))
                            for o in quote.choices)
            quote = replace(quote, required=self.reindex(quote.required), choices=options)
        conditioned = self.reindex(state)
        self.certificate = Certificate(quote, max_nodes=max_nodes, fixed=conditioned, minimum=minimum)
        self.diagram = self.certificate.diagram
        diagram_positions = {role: i for i, role in enumerate(quote.required)}
        offsets = {variable: i for i, variable in enumerate(i for i, bit in enumerate(conditioned) if bit == UNKNOWN)}
        self.worlds = 1 << len(offsets)

        @cache
        def count(node, start=0):
            if node < 2:
                return node << (len(offsets) - start)
            role, low, high = self.diagram.nodes[node]
            i = offsets[role]
            return (count(low, i + 1) + count(high, i + 1)) << (i - start)

        @cache
        def support(readable):
            visible = {diagram_positions[role] for role in readable}

            @cache
            def project_bad(node):
                if node < 2:
                    return node
                role, low, high = self.diagram.nodes[node]
                left, right = project_bad(low), project_bad(high)
                if role in visible:
                    return self.diagram.node(role, left, right)
                return self.diagram.unite(left, right)

            approved = 0
            for action in self.actions:
                good = self.diagram.negate(project_bad(self.certificate.bad[action]))
                approved = self.diagram.unite(approved, good)
            return approved

        self.count = count
        self.support = support

    def reindex(self, values):
        return tuple(values[i] for i in self.order)

    def selected(self, observed):
        ordered = self.reindex(observed)
        return next((a for a in self.actions if self.certificate.permission(a, ordered) is True), None)

    def route_choices(self, products, caps, rates):
        scopes = {p.name: frozenset(role for role in p.roles if self.state[self.positions[role]] == UNKNOWN)
                  for p in products if p.fee <= min(caps)}
        available = [p for p in products if scopes.get(p.name)]
        reference, remaining, paid_roles = [], list(available), frozenset()
        cash, ordinary, premium = caps
        for _ in range(2):
            fresh = {p.name: scopes[p.name] - paid_roles for p in remaining}
            choice = aggregate_advance(remaining, (), fresh, rates, ordinary, premium, cash, 0)
            if choice is None:
                break
            chosen = choice.product
            reference.append(chosen)
            remaining.remove(chosen)
            paid_roles |= scopes[chosen.name]
            cash, ordinary, premium = cash - chosen.fee, ordinary - chosen.fee, premium - chosen.fee
        plans = [(), *((p,) for p in available)]
        plans.extend((p, q) for p, q in permutations(available, 2)
                     if p.fee + q.fee <= min(caps) and scopes[q.name] - scopes[p.name])
        return tuple(reference), plans, scopes

    def route_value(self, route, scopes, protected, *, must_observe=frozenset()):
        joint_roles = frozenset().union(*(scopes[p.name] for p in route))
        if not must_observe <= joint_roles:
            return None
        support = self.support(joint_roles)
        if self.diagram.intersect(protected, self.diagram.negate(support)):
            return None
        initially_pending = self.worlds if must_observe else self.worlds - self.count(self.support(frozenset()))
        fee = route[0].fee * initially_pending if route else 0
        if len(route) == 2:
            first_scope = scopes[route[0].name]
            pending = self.worlds if not must_observe <= first_scope else self.worlds - self.count(self.support(first_scope))
            fee += route[1].fee * pending
        return -self.count(support), fee, tuple(p.name for p in route)

    def plan(self, products, caps, rates, *, shortlist=None, rank=None):
        reference, plans, scopes = self.route_choices(products, caps, rates)
        self.support(frozenset())
        protected = self.support(frozenset().union(*(scopes[p.name] for p in reference)))
        if shortlist is not None:
            if rank is None or type(shortlist) is not int or shortlist < 1:
                raise ValueError("A route shortlist requires a ranking and a positive size")
            proposed = sorted((p for p in plans if p and p != reference), key=rank)[:shortlist]
            plans = list(dict.fromkeys(((), reference, *proposed)))
        best, best_value = None, None
        for route in plans:
            value = self.route_value(route, scopes, protected)
            if value is None:
                continue
            if best_value is None or value < best_value:
                best, best_value = route, value
        return tuple(reference), best, self.count(protected), -best_value[0]
