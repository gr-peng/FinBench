"""Run and price partial shadow executions of two deadline-constrained dispatch policies."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

import vintage_feedback_queue as queue
import vintage_queue_contrast as contrast
from vintage_queue_tariff_microflow import exposure


@dataclass(frozen=True)
class Cursor:
    mask: int
    belief: float
    order: tuple = ()
    policies: tuple = ()


def projection(slot, settlement):
    return contrast.Settlement(settlement.bill, settlement.receipts if slot.exports else (),
                               settlement.likelihood if slot.exports else ())


def coupled_gap(left, right, coupled):
    """Bound the difference across two policy sets and a common hidden job world."""
    if coupled:
        return float(np.min(left.min(axis=0) - right.max(axis=0))), float(np.max(left.max(axis=0) - right.min(axis=0)))
    return float(left.min() - right.max()), float(left.max() - right.min())


class Pair:
    def __init__(self, compiled, slots, rules, cohorts):
        if len(rules) != 2 or any(r.dispatch != "planned" or r.allow_probe for r in rules):
            raise ValueError("The paired executor requires two deterministic dispatchers without extra probes")
        self.compiled, self.slots, self.cohorts = compiled, slots, cohorts
        self.routes = tuple(queue.Queue(compiled.engine, slots, None, rule) for rule in rules)
        self.palette = tuple(range(len(compiled.engine.palette)))
        self.simulate_action = lru_cache(maxsize=2048)(self._action)
        self.geometry = lru_cache(maxsize=2048)(self._geometry)
        self.order_suffix = lru_cache(maxsize=1024)(self._order_suffix)
        self.reach = lru_cache(maxsize=2048)(self._reach)
        self.worlds, self.visible, self.costs = [], [], []
        for slot in slots:
            by_policy = [compiled.trials(slot.task, p) for p in self.palette]
            domain = tuple(by_policy[0])
            self.worlds.append(domain)
            self.visible.append(tuple(tuple(projection(slot, branch[w]) for w in domain) for branch in by_policy))
            self.costs.append(np.array([[branch[w].bill[0] for w in domain] for branch in by_policy]))

    def initial(self):
        roots = tuple(Cursor(plan.all, self.compiled.engine.stationary) for plan in self.routes)
        return roots, tuple(tuple(range(len(worlds))) for worlds in self.worlds)

    def _action(self, arm, mask, belief):
        if not mask:
            return None
        route = self.routes[arm]
        kind, job, policy = route.choose(mask, belief, False, Random(0))
        if kind != "task" or job not in route.eligible(mask):
            raise ValueError("Shadow route attempted an illegal action")
        return job, policy

    def action(self, arm, state):
        return self.simulate_action(arm, state.mask, state.belief)

    def outcomes(self, action, support):
        job, policy = action
        options = {}
        for world in support[job]:
            options.setdefault(self.visible[job][policy][world], []).append(world)
        return options

    def advance(self, cursors, support, arm, output, options):
        state = cursors[arm]
        job, policy = self.action(arm, state)
        learned = tuple(options[output])
        belief = state.belief
        if output.likelihood and self.routes[arm].rule.transfer_logs:
            belief = queue.base.posterior(belief, *output.likelihood)
        new = Cursor(state.mask ^ (1 << job), belief, (*state.order, job), (*state.policies, policy))
        return cursors[:arm] + (new,) + cursors[arm + 1:], support[:job] + (learned,) + support[job + 1:]

    def observe(self, action, read):
        job, policy = action
        slot = self.slots[job]
        planner = self.compiled.engine.planners(slot.task)[0][policy]
        result = read(job, planner, slot.task.cap)
        log = queue.evidence_state(result["history"], len(slot.task.cached))
        likelihood = tuple(queue.base.state_likelihood(
            queue.evidence.likelihoods(slot.task.cached, slot.task.risk, mode), log
        ) for mode in self.compiled.engine.events)
        return projection(slot, contrast.Settlement(contrast.bill(result), contrast.receipt_log(result), likelihood))

    def _order_suffix(self, arm, mask):
        if not mask:
            return ((),)
        return tuple((j, *rest) for j in self.routes[arm].eligible(mask)
                     for rest in self.order_suffix(arm, mask ^ (1 << j)))

    def _geometry(self, arm, mask, order, upcoming):
        future = ((),) if upcoming is None else tuple((upcoming, *tail)
                  for tail in self.order_suffix(arm, mask ^ (1 << upcoming)))
        return tuple(sorted({exposure({job: t for t, job in enumerate(order + suffix, 1)}, self.cohorts)
                             for suffix in future}))

    def _reach(self, arm, mask, belief, support, depth):
        future = [set() for _ in self.slots]
        if not mask:
            return tuple(() for _ in self.slots)
        if not depth:
            return tuple(self.palette if mask & (1 << j) else () for j in range(len(self.slots)))
        j, p = self.simulate_action(arm, mask, belief)
        future[j].add(p)
        laws = {self.visible[j][p][w].likelihood for w in support[j]} if self.routes[arm].rule.transfer_logs else {()}
        for law in sorted(laws):
            following = queue.base.posterior(belief, *law) if law else belief
            choices = self.reach(arm, mask ^ (1 << j), following, support, depth - 1)
            for job, options in enumerate(choices):
                future[job].update(options)
        return tuple(tuple(sorted(values)) for values in future)

    def bound(self, cursors, support, tariffs, *, coupled=True, depth=2):
        arms, delays = [], []
        for arm, state in enumerate(cursors):
            future = self.reach(arm, state.mask, state.belief, support, depth)
            settled = dict(zip(state.order, state.policies, strict=True))
            arms.append(tuple((settled[j],) if j in settled else opts for j, opts in enumerate(future)))
            next_action = self.action(arm, state)
            delays.append(self.geometry(arm, state.mask, state.order, None if next_action is None else next_action[0]))
        lo = hi = 0.0
        for j, worlds in enumerate(support):
            a, b = (self.costs[j][np.ix_(options[j], worlds)] for options in arms)
            low, high = coupled_gap(a, b, coupled)
            lo, hi = lo + low, hi + high
        fees = [(min(f.fee(x) for x in delays[0]) - max(f.fee(y) for y in delays[1]),
                 max(f.fee(x) for x in delays[0]) - min(f.fee(y) for y in delays[1])) for f in tariffs]
        return lo + min(x[0] for x in fees), hi + max(x[1] for x in fees)

    def close(self):
        for route in self.routes:
            route.close()
        for cached in (self.simulate_action, self.geometry, self.order_suffix, self.reach):
            cached.cache_clear()


def intersection(a, b):
    result = max(a[0], b[0]), min(a[1], b[1])
    if result[0] > result[1] + 1e-9:
        raise ValueError("New observations contradicted the maintained cost envelope")
    return result


def width(interval):
    return max(interval[1], 0) - min(interval[0], 0)


def follow(pair, tariffs, read, price, cap, method, coupled=True, max_depth=2, model=None):
    """Try one queued task at a time until there is a paid certificate or no budget."""
    cursors, support = pair.initial()
    paid = actual = 0
    operations, memo = [], {}
    bounds = pair.bound(cursors, support, tariffs, coupled=coupled, depth=max_depth)
    initial = bounds
    halt = "complete"
    fixed = None if not method.startswith("fixed") else int(method.removeprefix("fixed"))
    while any(state.mask for state in cursors):
        available, values = {}, {}
        for arm, state in enumerate(cursors):
            action = pair.action(arm, state)
            if action is None:
                continue
            options = pair.outcomes(action, support)
            quoted = 0 if action in memo or len(options) == 1 else price
            if paid + quoted <= cap + 1e-9:
                available[arm] = action, options, quoted
        if fixed is None and method != "full" and (bounds[0] > paid + 1e-9 or bounds[1] <= paid + 1e-9):
            halt = "certificate"
            break
        if fixed is not None:
            available = {arm: detail for arm, detail in available.items() if len(cursors[arm].order) < fixed}
        if not available:
            halt = "depth" if fixed is not None else "budget"
            break
        if len(available) > 1 and method in ("active", "model"):
            for arm, (action, options, quoted) in available.items():
                choices = []
                for outcome, worlds in options.items():
                    next_cursors, next_support = pair.advance(cursors, support, arm, outcome, options)
                    interval = intersection(bounds, pair.bound(next_cursors, next_support, tariffs, coupled=coupled,
                                                              depth=max_depth))
                    choices.append((interval, len(worlds)))
                regret = [min(max(hi, 0), max(-lo, 0)) for (lo, hi), _ in choices]
                uncertainty = sum(width(remaining) * n for remaining, n in choices) / sum(n for _, n in choices)
                values[arm] = max(regret), uncertainty, quoted
            arm = min(values, key=values.get)
            if method == "model" and not operations:
                suggested = model(bounds, values)
                arm = suggested if suggested in available else arm
        else:
            arm = min(available, key=lambda at: (len(cursors[at].order), at))
        action, options, quoted = available[arm]
        if action in memo:
            output, origin = memo[action], "reuse"
        elif len(options) == 1:
            output, origin = next(iter(options)), "deduced"
        else:
            output, origin = pair.observe(action, read), "paid"
            paid += quoted
            actual += 1
        if output not in options:
            raise ValueError("Shadow settlement disagrees with the replayable task model")
        memo[action] = output
        cursors, support = pair.advance(cursors, support, arm, output, options)
        bounds = intersection(bounds, pair.bound(cursors, support, tariffs, coupled=coupled, depth=max_depth))
        operations.append(dict(arm=arm, job=action[0], policy=action[1], source=origin, task_cost=output.bill[0],
                               charge=quoted, interval=bounds))
    return dict(initial=initial, final=bounds, accept=bounds[0] > paid + 1e-9, paid=paid, executed=actual,
                steps=operations, stop=halt, sizes=[len(x.order) for x in cursors])
