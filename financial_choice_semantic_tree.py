"""Optimize a bounded semantic-query tree before making a durable payment."""

from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class SemanticTree:
    coverage: int
    cost: int
    probe: str | None
    branches: dict | None
    solution: tuple | None


def certify_unqueried(probes, names, cash, horizon, world_count, terminal):
    """Bound any paid policy by revealing the true candidate after the cheapest debit."""
    direct = terminal(names, cash)
    if not horizon or not probes:
        return True, direct
    fee = min(probe.fee for probe in probes.values())
    if cash < fee:
        return True, direct
    incumbent = direct[-1]
    floor = incumbent.coverage if incumbent is not None else -1
    coverage = world_count
    for name in names:
        informed = terminal((name,), cash - fee)[-1]
        if informed is None or informed.coverage < floor:
            return True, direct
        coverage = min(coverage, informed.coverage)
    if incumbent is None or coverage > floor:
        return False, direct
    worst_cost = max(terminal((name,), cash - fee, floor)[-1].cost for name in names)
    return fee * world_count + worst_cost >= incumbent.cost, direct


def semantic_tree(probes, names, already_used, cash, horizon, world_count, terminal):
    """Maximize guaranteed coverage, then minimize cost at that common coverage floor."""
    available = tuple(p.name for p in sorted(probes.values(), key=lambda p: (p.fee, p.name))
                      if p.name not in already_used)
    initial = tuple(names), available, cash, horizon

    @cache
    def successors(state):
        names, available, cash, depth = state
        if not depth:
            return ()
        actions = []
        for name in available:
            probe = probes[name]
            if probe.fee > cash:
                break
            remaining = tuple(n for n in available if n != name)
            outcomes = [(answer, probe.possible(answer, names)) for answer in (False, True)]
            # An answer that retains every candidate cannot improve the guaranteed objective.
            if any(group == names for _, group in outcomes):
                continue
            actions.append((name, tuple((answer, (group, remaining, cash - probe.fee, depth - 1))
                                        for answer, group in outcomes if group)))
        return tuple(actions)

    @cache
    def coverage(state):
        names, _, remaining, _ = state
        direct = terminal(names, remaining)[-1]
        best = direct.coverage if direct is not None else -1
        if best == world_count:
            return best
        for _, children in successors(state):
            guaranteed = world_count
            for _, child in children:
                guaranteed = min(guaranteed, coverage(child))
                if guaranteed <= best:
                    break
            best = max(best, guaranteed)
            if best == world_count:
                break
        return best

    maximum = coverage(initial)
    if maximum < 0:
        return None, coverage.cache_info().currsize

    @cache
    def cheapest(state):
        names, _, remaining, _ = state
        direct = terminal(names, remaining, maximum)
        best = None
        if direct[-1] is not None:
            best = SemanticTree(direct[-1].coverage, direct[-1].cost, None, None, direct)
        for name, children in successors(state):
            debit = probes[name].fee * world_count
            if best is not None and debit >= best.cost:
                continue
            if any(coverage(child) < maximum for _, child in children):
                continue
            branches = {answer: cheapest(child) for answer, child in children}
            cost = debit + max(branch.cost for branch in branches.values())
            if best is None or cost < best.cost:
                best = SemanticTree(min(branch.coverage for branch in branches.values()), cost, name, branches, None)
        return best

    result = cheapest(initial)
    return result, coverage.cache_info().currsize
