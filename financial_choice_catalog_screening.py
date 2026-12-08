"""Exact procurement with proof-state projection and first-order bounds."""

from collections import Counter
from dataclasses import replace

from financial_choice_branch_policy import BranchOrders
from financial_choice_catalog_migration import MigrationPlan


def proof_roles(planner, protected):
    certificate = planner.certificate
    names = certificate.quote.required
    seen, positions = set(), set()
    pending = [protected, *(certificate.bad[action] for action in planner.actions)]
    while pending:
        node = pending.pop()
        if node > 1 and node not in seen:
            seen.add(node)
            role, low, high = planner.diagram.nodes[node]
            positions.add(role)
            pending.extend((low, high))
    return frozenset(names[i] for i in positions)


def reduce_catalogue(planner, offers, cap, protected):
    relevant = proof_roles(planner, protected)
    cheapest = {}
    for product in offers:
        scope = relevant.intersection(product.roles)
        if not scope or product.fee > cap:
            continue
        prior = cheapest.get(scope)
        if prior is None or (product.fee, product.name) < (prior.fee, prior.name):
            cheapest[scope] = product
    return tuple(replace(product, roles=tuple(role for role in product.roles if role in scope))
                 for scope, product in cheapest.items()
                 if not any(scope < other and alt.fee <= product.fee for other, alt in cheapest.items()))


def objective(plan):
    return (-plan.coverage, plan.cost) if plan is not None else (0, float("inf"))


def restore_plan(plan, originals):
    if plan is None:
        return None
    if plan.adaptive is None:
        return replace(plan, fixed=tuple(originals[p.name] for p in plan.fixed))
    order = plan.adaptive
    return replace(plan, adaptive=replace(order, first=originals[order.first.name],
                                          no=originals[order.no.name] if order.no is not None else None,
                                          yes=originals[order.yes.name] if order.yes is not None else None))


def screen_migration(planner, offers, caps, rates, protected, *, reduce=True, bound=True):
    menu = reduce_catalogue(planner, offers, min(caps), protected) if reduce else offers
    space = planner.route_choices(menu, caps, rates)
    reference, routes, scopes = space
    tree = BranchOrders(planner, menu, caps, rates, reference, route_space=space)
    counts = Counter(products=len(menu), fixed=len(routes), branches=len(tree.candidates))
    best = None
    for route in routes:
        value = planner.route_value(route, scopes, protected)
        if value is not None and (best is None or value[:2] < objective(best)):
            best = MigrationPlan(route, None, -value[0], value[1])

    diagram = planner.diagram
    guard_groups = {}
    for first, guard in tree.candidates:
        guard_groups.setdefault(first, []).append(guard)
    pending = planner.worlds - planner.count(tree.support(()))
    for first, guards in guard_groups.items():
        if bound:
            alternatives = tree.alternatives[first]
            upper = 0
            for route in alternatives:
                upper = diagram.unite(upper, tree.support(route))
            if diagram.intersect(protected, diagram.negate(upper)):
                counts["infeasible_pruned"] += len(guards)
                continue
            remainder = diagram.intersect(upper, diagram.negate(tree.support((first,))))
            followup = min(route[1].fee for route in alternatives if len(route) == 2)
            lower = first.fee * pending + followup * planner.count(remainder)
            if best is not None and (-planner.count(upper), lower) >= objective(best):
                counts["objective_pruned"] += len(guards)
                continue
        for guard in guards:
            counts["checked"] += 1
            strategy = tree.verify(first, guard, protected=protected)
            if strategy is not None and (best is None or (-strategy.coverage, strategy.cost) < objective(best)):
                best = MigrationPlan((), strategy, strategy.coverage, strategy.cost)
    originals = {p.name: p for p in offers}
    return tuple(originals[p.name] for p in reference), restore_plan(best, originals), counts
