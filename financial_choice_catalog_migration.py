"""Transfer a historical settlement commitment between signed evidence catalogues."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations

from financial_choice_branch_policy import BranchOrders, ContingentOrder
from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_proof import UNKNOWN


class MissingHistoricalPrefix(ValueError):
    """Historical observations must be available before a migration is certified."""


class HistoricalSemanticsChanged(ValueError):
    """An archived quote needs an authorized translation to the current meaning."""


def same_semantics(left, right):
    return (left.required, left.skip, left.choices, left.evidence_schema) == (
        right.required, right.skip, right.choices, right.evidence_schema
    )


def validate_role_bridge(source, current, bridge):
    """Map each historical bit to a conjunction of signed current literals."""
    if not isinstance(bridge, dict) or bridge.keys() != set(source.required):
        raise ValueError("A role bridge must define every historical field")
    for clauses in bridge.values():
        if not isinstance(clauses, (list, tuple)) or not clauses or any(
            not isinstance(literal, (list, tuple)) or len(literal) != 2
            or type(literal[0]) is not str or literal[0] not in current.required or type(literal[1]) is not bool
            for literal in clauses
        ):
            raise ValueError("A role bridge must use current fields with explicit polarity")
        if len({role for role, _ in clauses}) != len(clauses):
            raise ValueError("A role bridge cannot repeat a current field in one conjunction")
    return {name: tuple(tuple(literal) for literal in clauses) for name, clauses in bridge.items()}


def product_policy(description, products, cap):
    """Validate the historical plan against the historical catalogue and spending limit."""
    if not isinstance(description, dict):
        raise ValueError("Invalid historical procurement policy")
    if description.keys() == {"fixed"}:
        names = description["fixed"]
        if not isinstance(names, (tuple, list)) or len(names) > 2:
            raise ValueError("Expected a fixed policy with at most two orders")
        paths = (tuple(names),)
        guard = None
    elif description.keys() == {"first", "condition", "no", "yes"}:
        first, guard = description["first"], description["condition"]
        if (type(first) is not str or first not in products or type(guard) is not str
                or guard not in products[first].roles):
            raise ValueError("Historical branch must test a fact bought by its first order")
        paths = tuple((first, description[bit]) if description[bit] is not None else (first,) for bit in ("no", "yes"))
    else:
        raise ValueError("Invalid historical procurement policy")
    for path in paths:
        if any(type(name) is not str or name not in products for name in path):
            raise ValueError("Historical order must be in the historical catalogue")
        if len(set(path)) != len(path) or sum(products[name].fee for name in path) > cap:
            raise ValueError("Historical procurement path exceeds its spending limit")
    return guard, paths


def policy_support(planner, description, products, cap, *, earlier_observations=frozenset()):
    guard, paths = product_policy(description, products, cap)

    def cover(path):
        return planner.support(earlier_observations.union(role for name in path for role in products[name].roles))

    if guard is None:
        return cover(paths[0])
    i = planner.certificate.quote.required.index(guard)
    known = planner.certificate.fixed[i]
    if known != UNKNOWN:
        return cover(paths[known])
    diagram = planner.diagram
    yes = diagram.node(i, 0, 1)
    return diagram.unite(diagram.intersect(diagram.negate(yes), cover(paths[0])),
                         diagram.intersect(yes, cover(paths[1])))


def bridge_support(current, source, actions, catalogue, policies, cap, prefix, bridge, counterfactual_prefix):
    diagram = current.diagram
    quote, state = current.certificate.quote, current.certificate.fixed
    literals = {role: diagram.node(i, 0, 1) if bit == UNKNOWN else bit
                for i, (role, bit) in enumerate(zip(quote.required, state, strict=True))}
    expressions = {}
    for old, clauses in bridge.items():
        root = 1
        for role, positive in clauses:
            value = literals[role]
            root = diagram.intersect(root, value if positive else diagram.negate(value))
        expressions[old] = root
    unpaid = frozenset(role for role in prefix if expressions[role] > 1)
    if unpaid and not counterfactual_prefix:
        raise MissingHistoricalPrefix("The paid current facts do not determine the old prefix")

    old_state = tuple(expressions[role] if role in prefix and role not in unpaid else UNKNOWN
                      for role in source.required)
    past = SymbolicBundles(source, actions, old_state, max_nodes=diagram.max_nodes, minimum=True)
    lookup = {offer.name: offer for offer in catalogue}
    retained = 0
    for policy in policies:
        retained = past.diagram.unite(retained, policy_support(past, policy, lookup, cap, earlier_observations=unpaid))

    @cache
    def transport(node):
        if node < 2:
            return node
        i, low, high = past.diagram.nodes[node]
        feature = expressions[source.required[i]]
        if feature < 2:
            return transport(high if feature else low)
        return diagram.unite(diagram.intersect(diagram.negate(feature), transport(low)),
                             diagram.intersect(feature, transport(high)))

    return transport(retained)


def historical_support(current, catalogue, policies, cap, prefix, *, actions=None, counterfactual_prefix=False,
                       source_quote=None, role_bridge=None):
    """Compute old success on the historical observations and restrict it to this paid state."""
    quote, state = current.certificate.quote, current.certificate.fixed
    historical_actions = current.actions if actions is None else tuple(actions)
    if source_quote is not None:
        if role_bridge is not None:
            return bridge_support(current, source_quote, historical_actions, catalogue, policies, cap, prefix,
                                  role_bridge, counterfactual_prefix)
        if not same_semantics(source_quote, quote):
            raise HistoricalSemanticsChanged("The old quote changed without an authorized role bridge")
    historical_state = tuple(bit if role in prefix else UNKNOWN for role, bit in zip(quote.required, state, strict=True))
    unpaid = frozenset(role for role, bit in zip(quote.required, state, strict=True) if bit == UNKNOWN and role in prefix)
    if unpaid and not counterfactual_prefix:
        raise MissingHistoricalPrefix("The signed historical evidence prefix has not been paid")
    if historical_state == state and set(historical_actions) == set(current.actions):
        past = current
    else:
        past = SymbolicBundles(quote, historical_actions, historical_state, max_nodes=current.diagram.max_nodes, minimum=True)
    products = {offer.name: offer for offer in catalogue}
    protected = 0
    for policy in policies:
        protected = past.diagram.unite(protected, policy_support(past, policy, products, cap, earlier_observations=unpaid))
    if past is current:
        return protected

    @cache
    def condition(node):
        if node < 2:
            return node
        i, low, high = past.diagram.nodes[node]
        if state[i] != UNKNOWN:
            return condition(high if state[i] else low)
        return current.diagram.node(i, condition(low), condition(high))

    return condition(protected)


@dataclass(frozen=True)
class MigrationPlan:
    fixed: tuple
    adaptive: object | None
    coverage: int
    cost: int

    @property
    def description(self):
        if self.adaptive is not None:
            return self.adaptive.description
        return {"fixed": [p.name for p in self.fixed]}


def certify_proposal(planner, offers, caps, protected, proposal):
    """Check a nominated route against only current terms and the old success set."""
    lookup = {offer.name: offer for offer in offers}
    try:
        guard, paths = product_policy(proposal, lookup, min(caps))
    except ValueError:
        return None
    quote = planner.certificate.quote
    known = UNKNOWN if guard is None else planner.certificate.fixed[quote.required.index(guard)]
    paths = tuple(tuple(lookup[name] for name in path) for path in paths)
    scopes = {offer.name: frozenset(offer.roles) for offer in offers}
    if guard is None or known != UNKNOWN:
        order = paths[0] if guard is None else paths[known]
        value = planner.route_value(order, scopes, protected)
        return MigrationPlan(order, None, -value[0], value[1]) if value is not None else None

    diagram = planner.diagram
    first = paths[0][0]
    mask = diagram.node(quote.required.index(guard), 0, 1)
    pending = diagram.negate(planner.support(scopes[first.name]))
    coverage = 0
    cost = first.fee * (planner.worlds - planner.count(planner.support(frozenset())))
    suffixes = []
    for side, order in zip((diagram.negate(mask), mask), paths, strict=True):
        support = diagram.intersect(side, planner.support(frozenset().union(*(scopes[p.name] for p in order))))
        if diagram.intersect(diagram.intersect(protected, side), diagram.negate(support)):
            return None
        second = order[1] if len(order) == 2 else None
        coverage += planner.count(support)
        if second is not None:
            cost += second.fee * planner.count(diagram.intersect(side, pending))
        suffixes.append(second)
    return MigrationPlan((), ContingentOrder(first, guard, *suffixes, coverage, cost), coverage, cost)


def migrate(planner, offers, caps, rates, protected, *, limit=None, weights=None, must_observe=frozenset(),
            coverage_floor=None):
    """Search fixed and contingent policies with a mandatory historical success set."""
    reference, orders, scopes = planner.route_choices(offers, caps, rates)
    tree = BranchOrders(planner, offers, caps, rates, reference)
    best, value = None, None

    def key(covered, cost):
        return (-covered, cost) if coverage_floor is None else (cost, -covered)

    for order in orders:
        score = planner.route_value(order, scopes, protected, must_observe=must_observe)
        if score is None or coverage_floor is not None and -score[0] < coverage_floor:
            continue
        rank = key(-score[0], score[1])
        if value is None or rank < value:
            best, value = MigrationPlan(order, None, -score[0], score[1]), rank
    candidates = tree.candidates
    if limit is not None:
        def rank(candidate):
            score = round(sum(x * w for x, w in zip(tree.features(*candidate), weights, strict=True)), 8)
            return -score, candidate[0].name, candidate[1]
        candidates = sorted(candidates, key=rank)[:limit]
    for candidate in candidates:
        strategy = tree.verify(*candidate, protected=protected, must_observe=must_observe, coverage_floor=coverage_floor)
        if strategy is not None and (value is None or key(strategy.coverage, strategy.cost) < value):
            best = MigrationPlan((), strategy, strategy.coverage, strategy.cost)
            value = key(strategy.coverage, strategy.cost)
    return reference, best, len(candidates)


def least_extra_limit(planner, offers, caps, rates, protected):
    """Return the smallest equal increase to all three limits and its proof."""
    active = min(caps)
    breakpoints = {p.fee for p in offers}
    breakpoints.update(a.fee + b.fee for a, b in combinations(offers, 2))
    for cap in sorted(breakpoints):
        if cap > active:
            delta = cap - active
            _, plan, _ = migrate(planner, offers, tuple(value + delta for value in caps), rates, protected)
            if plan is not None:
                return delta, plan
    return None, None


def diagnose_limit(planner, offers, caps, rates, protected):
    observed = planner.support(frozenset(role for product in offers for role in product.roles))
    missing = planner.count(planner.diagram.intersect(protected, planner.diagram.negate(observed)))
    if missing:
        return {"barrier": "evidence", "additional_limit": None, "missing_worlds": missing}
    delta, plan = least_extra_limit(planner, offers, caps, rates, protected)
    if plan is None:
        return {"barrier": "policy_class", "additional_limit": None, "missing_worlds": 0}
    return {"barrier": "budget", "additional_limit": delta, "missing_worlds": 0, "candidate": plan.description}
