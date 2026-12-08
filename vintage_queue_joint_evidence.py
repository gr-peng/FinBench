"""Jointly price workflow execution and binding quotes for deploying a queue edit."""

from dataclasses import dataclass, replace

import numpy as np

import vintage_queue_paired_stop as paired

EPS = 1e-9


@dataclass(frozen=True)
class Quote:
    order: tuple
    delay: tuple


@dataclass(frozen=True)
class State:
    cursors: tuple
    support: tuple
    tariffs: tuple
    paid: float = 0.0


@dataclass(frozen=True)
class Move:
    arm: int | None
    cost: float
    quote: Quote | None = None


def delay_for(order, cohorts):
    return paired.exposure({job: pos for pos, job in enumerate(order, 1)}, cohorts)


def initial_quotes(pair):
    """Canonical quote requests backed by complete deadline-feasible orders."""
    root, _ = pair.initial()
    catalog = {}
    for order in pair.order_suffix(1, root[1].mask):
        delay = delay_for(order, pair.cohorts)
        catalog.setdefault(delay, Quote(order, delay))
    return tuple(catalog.values())


def by_reply(tariffs, quote):
    result = {}
    for tariff in tariffs:
        result.setdefault(tariff.fee(quote.delay), []).append(tariff)
    return {value: tuple(support) for value, support in result.items()}


class Planner:
    def __init__(self, pair, task_fee, quote_fee, budget, access, sample_count, seed):
        self.pair, self.task_fee, self.quote_fee, self.budget = pair, task_fee, quote_fee, budget
        self.access, self.sample_count = access, sample_count
        self.random = np.random.default_rng(seed)
        self.catalog = initial_quotes(pair) if access == "menu" else ()
        self.world_priors = []
        for slot, states in zip(pair.slots, pair.worlds, strict=True):
            regimes = pair.compiled.engine.planners(slot.task)[1]
            self.world_priors.append(np.array([[law.prior[w] for w in states] for law in regimes]))
        self.initial_mode = np.array([1 - pair.compiled.engine.stationary, pair.compiled.engine.stationary])
        self.bounds, self.task_moves = {}, {}
        self._quote_paths = {}

    def bounds_for(self, state):
        key = (state.cursors, state.support, state.tariffs)
        if key not in self.bounds:
            self.bounds[key] = self.pair.bound(*key, depth=2)
        return self.bounds[key]

    def new(self, tariffs):
        cursors, support = self.pair.initial()
        return State(cursors, support, tariffs)

    def quote_paths(self, state):
        if self.access == "none":
            return ()
        if self.access == "menu":
            return self.catalog
        key = tuple(c.order for c in state.cursors if not c.mask)
        if key not in self._quote_paths:
            self._quote_paths[key] = tuple(dict.fromkeys(Quote(order, delay_for(order, self.pair.cohorts))
                                                         for order in key))
        return self._quote_paths[key]

    def tasks(self, state):
        key = (state.cursors, state.support)
        if key not in self.task_moves:
            available = []
            for arm, cursor in enumerate(state.cursors):
                action = self.pair.action(arm, cursor)
                if action is not None:
                    options = self.pair.outcomes(action, state.support)
                    available.append((Move(arm, self.task_fee if len(options) > 1 else 0.0), action, options))
            self.task_moves[key] = tuple(available)
        return self.task_moves[key]

    def quotes(self, state):
        if len(state.tariffs) < 2 or state.paid + self.quote_fee > self.budget + EPS:
            return ()
        plans = {}
        for quote in self.quote_paths(state):
            parts = by_reply(state.tariffs, quote)
            if len(parts) > 1:
                # Equivalent partitions have the same fee and the same production choices.
                grouping = frozenset(frozenset(group) for group in parts.values())
                plans.setdefault(grouping, Move(None, self.quote_fee, quote))
        return tuple(plans.values())

    def shadow(self, state, task, outcome):
        move, _, options = task
        cursors, support = self.pair.advance(state.cursors, state.support, move.arm, outcome, options)
        return State(cursors, support, state.tariffs, state.paid + move.cost)

    def priced(self, state, move, reply):
        if move.quote not in self.quote_paths(state):
            raise ValueError("Binding quote must refer to an authorized order")
        remaining = by_reply(state.tariffs, move.quote).get(reply)
        if remaining is None:
            raise ValueError("Binding production price excludes the current tariff registry")
        return replace(state, tariffs=remaining, paid=state.paid + move.cost)

    def scenarios(self, state):
        rows = [prior[:, indices] for prior, indices in zip(self.world_priors, state.support, strict=True)]
        masses = [row.sum(axis=1) for row in rows]
        mode_weights = self.initial_mode * np.prod(masses, axis=0)
        if mode_weights.sum() <= 0:
            raise ValueError("Observed workflow is outside the virtual forecast support")
        modes = self.random.choice(len(mode_weights), self.sample_count, p=mode_weights / mode_weights.sum())
        for mode in modes:
            worlds = tuple(int(self.random.choice(options, p=mass[mode] / total[mode]))
                           for options, mass, total in zip(state.support, rows, masses, strict=True))
            yield worlds, state.tariffs[int(self.random.integers(len(state.tariffs)))]

    def virtual_gain(self, state, worlds, tariff):
        totals = []
        for arm, cursor in enumerate(state.cursors):
            cost = sum(self.pair.costs[j][p, worlds[j]] for j, p in zip(cursor.order, cursor.policies, strict=True))
            mask, belief, order = cursor.mask, cursor.belief, cursor.order
            while mask:
                j, p = self.pair.simulate_action(arm, mask, belief)
                outcome = self.pair.visible[j][p][worlds[j]]
                cost += outcome.bill[0]
                if outcome.likelihood and self.pair.routes[arm].rule.transfer_logs:
                    belief = paired.queue.base.posterior(belief, *outcome.likelihood)
                mask ^= 1 << j
                order += (j,)
            totals.append(cost + tariff.fee(delay_for(order, self.pair.cohorts)))
        return float(totals[0] - totals[1])

    def terminal_quote(self, state):
        best, value = None, 0.0
        for move in self.quotes(state):
            # Conditional approval receives the certified gain and all replies incur the quote price.
            score = 0.0
            for amount, group in by_reply(state.tariffs, move.quote).items():
                low, _ = self.bounds_for(self.priced(state, move, amount))
                if low > state.paid + move.cost + EPS:
                    score += len(group) * low / len(state.tariffs)
            if score - move.cost > value + EPS:
                best, value = move, score - move.cost
        return best

    def simulated_tail(self, state, worlds, actual, gain):
        start = state.paid
        # Complete a cheap, deterministic continuation in the simulated world. This is an acquisition
        # forecast, while real deployment still uses the public interval at each evidence node.
        while True:
            available = [task for task in self.tasks(state) if state.paid + task[0].cost <= self.budget + EPS]
            if not available:
                break
            task = min(available, key=lambda t: (t[0].cost, len(state.cursors[t[0].arm].order), t[0].arm))
            _, (job, policy), _ = task
            state = self.shadow(state, task, self.pair.visible[job][policy][worlds[job]])
        if self.bounds_for(state)[0] <= state.paid + EPS:
            quote = self.terminal_quote(state)
            if quote is not None:
                state = self.priced(state, quote, actual.fee(quote.quote.delay))
        return (gain if self.bounds_for(state)[0] > state.paid + EPS else 0.0) - state.paid + start

    def forecast(self, state, moves):
        samples = list(self.scenarios(state))
        gains = [self.virtual_gain(state, *world) for world in samples]
        scored = {}
        for move, task in moves.items():
            rows = []
            for (worlds, actual), gain in zip(samples, gains, strict=True):
                if move.quote is not None:
                    output = actual.fee(move.quote.delay)
                    next_state = self.priced(state, move, output)
                else:
                    _, (job, policy), _ = task
                    output = self.pair.visible[job][policy][worlds[job]]
                    next_state = self.shadow(state, task, output)
                lo, hi = self.bounds_for(next_state)
                if lo > next_state.paid + EPS:
                    rows.append((output, gain, True))
                elif hi <= next_state.paid + EPS:
                    rows.append((output, 0.0, True))
                else:
                    rows.append((output, self.simulated_tail(next_state, worlds, actual, gain), False))
            scored[move] = cross_fitted_value(rows) - move.cost
        return scored


def cross_fitted_value(rows):
    """Estimate the stop/continue value without fitting and scoring a reply on its own sample."""
    groups = {}
    total, count = 0.0, 0
    for reply, value, certified in rows:
        if not certified:
            subtotal, n = groups.get(reply, (0.0, 0))
            groups[reply] = subtotal + value, n + 1
            total, count = total + value, count + 1
    estimate = 0.0
    for reply, value, certified in rows:
        if certified:
            estimate += value
        elif count > 1:
            subtotal, n = groups[reply]
            shrinkage = 2 * (total - value) / (count - 1)
            if subtotal - value + shrinkage > 0:
                estimate += value
    return estimate / len(rows)


def follow(planner, tariffs, read, buy, policy, margin=0.0, model=None):
    state = planner.new(tariffs)
    operations, initial_score = [], None
    while True:
        bound = planner.bounds_for(state)
        if bound[0] > state.paid + EPS or bound[1] <= state.paid + EPS:
            break
        moves = {row[0]: row for row in planner.tasks(state) if state.paid + row[0].cost <= planner.budget + EPS}
        quotes = planner.quotes(state)
        if policy in ("execute", "late"):
            move = min(moves, key=lambda m: (len(state.cursors[m.arm].order), m.arm), default=None)
            if move is None and policy == "late":
                move = planner.terminal_quote(state)
        elif policy == "quote_first":
            move = next(iter(quotes), None)
            if move is None:
                move = min(moves, key=lambda m: (len(state.cursors[m.arm].order), m.arm), default=None)
        else:
            moves.update(dict.fromkeys(quotes))
            scores = planner.forecast(state, moves) if moves else {}
            move = max(scores, key=scores.get, default=None)
            selected_value = scores[move] if move is not None else None
            if initial_score is None:
                initial_score = selected_value
            if model is not None and not operations and scores and selected_value > margin + EPS:
                verdict = model(scores, bound)
                if verdict == -1:
                    break
                if verdict is not None and 0 <= verdict < len(scores):
                    alternative = tuple(scores)[verdict]
                    if scores[alternative] > margin + EPS:
                        move = alternative
            if selected_value is None or selected_value <= (margin if not operations else 0) + EPS:
                move = None
        if move is None:
            break
        if move.quote is not None:
            amount = buy(move.quote)
            state = planner.priced(state, move, amount)
            operations.append(dict(kind="quote", order=move.quote.order, delay=move.quote.delay, reply=amount,
                                   cost=move.cost, programs=len(state.tariffs)))
        else:
            task = moves[move]
            _, action, options = task
            result = planner.pair.observe(action, read) if move.cost else next(iter(options))
            state = planner.shadow(state, task, result)
            operations.append(dict(kind="shadow", arm=move.arm, task=action, cost=move.cost))
    return dict(accept=bound[0] > state.paid + EPS, paid=state.paid, initial_score=initial_score,
                bound=bound, actions=operations)


def complementarity():
    """Certified value of choosing fee observations and execution tests in a four-world example."""
    rows = ((0, 0, 6), (0, 1, -6), (1, 0, -6), (1, 1, -6))
    prices = (.25, .5)

    def value(worlds, options, paid, depth):
        low = min(row[-1] for row in worlds)
        best, action = (low if low > paid else 0.0), None
        if depth:
            for q in options:
                parts = [tuple(row for row in worlds if row[q] == k) for k in (0, 1)]
                expected = sum(len(group) * value(group, tuple(a for a in options if a != q),
                                                  paid + prices[q], depth - 1)[0]
                               for group in parts if group) / len(worlds) - prices[q]
                if expected > best:
                    best, action = expected, q
        return best, action

    return {str(depth): value(rows, (0, 1), 0, depth) for depth in (0, 1, 2)}
