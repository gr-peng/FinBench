"""Substitute scoped primitive receipts for a fully observed shadow settlement."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import log
from random import Random

import vintage_queue_joint_evidence as joint
from vintage_queue_contrast import observation


@dataclass(frozen=True)
class Query:
    field: int
    tool: str


@dataclass(frozen=True)
class Reply:
    scope: tuple
    job: int
    query: Query
    value: int


class ScopeMismatch(ValueError):
    """The paid reply cannot be used for this specified shadow task."""


def admit(reply, scope, job, query, partitions):
    if not isinstance(reply, Reply) or (reply.scope, reply.job, reply.query) != (scope, job, query):
        raise ScopeMismatch("Primitive receipt is for another scope or task")
    if reply.value not in partitions:
        raise ScopeMismatch("Receipt contradicts the current support")
    return partitions[reply.value]


@dataclass(frozen=True)
class Plan:
    query: Query | None
    worst: int
    mean: float


class Compiler:
    def __init__(self, pair, fees):
        self.pair = pair
        self.fees = fees
        self.queries = tuple(tuple(Query(j, tool) for j in range(len(slot.task.cached)) for tool in fees)
                             for slot in pair.slots)
        self.partition = lru_cache(maxsize=16384)(self._partition)
        self.plan = lru_cache(maxsize=32768)(self._plan)
        self.options = lru_cache(maxsize=32768)(self._options)

    def _partition(self, job, support, query):
        groups = {}
        for world in support:
            result = observation(self.pair.worlds[job][world][query.field], query.tool)
            groups.setdefault(result, []).append(world)
        return {value: tuple(indices) for value, indices in groups.items()}

    def output(self, job, policy, support):
        visible = {self.pair.visible[job][policy][world] for world in support}
        return next(iter(visible)) if len(visible) == 1 else None

    def _plan(self, job, policy, support, budget, stamps):
        if self.output(job, policy, support) is not None:
            return Plan(None, 0, 0.)
        options = self.options(job, policy, support, budget, stamps)
        return min(options, key=lambda p: (p.worst, p.mean, p.query.tool, p.query.field), default=None)

    def _options(self, job, policy, support, budget, stamps):
        found = []
        for query in self.queries[job]:
            fee = self.fees[query.tool]
            if fee > budget or (stamps and query.tool != "stamp"):
                continue
            replies = self.partition(job, support, query)
            if len(replies) < 2:
                continue
            children = [self.plan(job, policy, sub, budget - fee, stamps) for sub in replies.values()]
            if any(child is None for child in children):
                continue
            mean = sum(len(sub) * child.mean for sub, child in zip(replies.values(), children, strict=True))
            found.append(Plan(query, fee + max(child.worst for child in children), fee + mean / len(support)))
        return tuple(found)

    def select(self, job, policy, support, budget, method, random, model=None):
        options = self.options(job, policy, support, budget, method == "stamps")
        if method == "random":
            return random.choice(options).query
        if method == "entropy":
            def gain(item):
                weights = [len(s) / len(support) for s in self.partition(job, support, item.query).values()]
                return -sum(p * log(p) for p in weights) / self.fees[item.query.tool]
            return max(options, key=gain).query
        if model is not None and len(options) > 1:
            answer = model(job, policy, options)
            if answer is not None and 0 <= answer < len(options):
                return options[answer].query
        return self.plan(job, policy, support, budget, method == "stamps").query

    def close(self):
        self.plan.cache_clear()
        self.partition.cache_clear()
        self.options.cache_clear()


def canonical_reader(snapshot, scope, drift=False):
    def read(job, query):
        actual = observation(snapshot.worlds[job][query.field], query.tool)
        return Reply((*scope, "previous") if drift else scope, job, query, actual)
    return read


def replace_job(state, job, feasible):
    support = state.support[:job] + (feasible,) + state.support[job + 1:]
    return replace(state, support=support)


def micro_action(planner, compiler, original, task, ticks, clock, method, scope, read, random, model):
    """Resolve one identical exported transition while paying only for receipt results."""
    move, (job, policy), original_groups = task
    state, trail, rejected = original, [], False
    remaining = ticks
    while (output := compiler.output(job, policy, state.support[job])) is None:
        query = compiler.select(job, policy, state.support[job], remaining, method, random, model)
        model = None
        fee = compiler.fees[query.tool]
        reply = read(job, query)
        partitions = compiler.partition(job, state.support[job], query)
        event = dict(kind="receipt", arm=move.arm, job=job, policy=policy,
                     field=query.field, tool=query.tool, charge=fee / clock)
        try:
            feasible = admit(reply, scope, job, query, partitions)
        except ScopeMismatch:
            event["rejected"] = True
            trail.append(event)
            state = replace(state, paid=state.paid + fee / clock)
            return state, trail, True
        event.update(value=reply.value, worlds_before=len(state.support[job]), worlds_after=len(feasible))
        trail.append(event)
        state = replace_job(state, job, feasible)
        state = replace(state, paid=state.paid + fee / clock)
        remaining -= fee
    if method == "outcome_only":
        state = replace(original, paid=state.paid)
        groups = original_groups
    else:
        groups = planner.pair.outcomes((job, policy), state.support)
    planner_task = (joint.Move(move.arm, 0.), (job, policy), groups)
    state = planner.shadow(state, planner_task, output)
    trail.append(dict(kind="reconstructed", arm=move.arm, job=job, policy=policy, charge=0, settled=output.bill,
                      export=output.receipts, likelihood=output.likelihood))
    return state, trail, rejected


def execute(planner, compiler, state, accurate, buy, read, scope, cap, ticks, clock, method, seed, model=None):
    random = Random(seed)
    bought = []
    quote = next(iter(planner.quotes(state)), None)
    if quote is not None:
        amount = buy(quote.quote)
        state = planner.priced(state, quote, amount)
        bought.append(dict(kind="binding_quote", charge=quote.cost, amount=amount, exposure=quote.quote.delay))
    turn = 0
    interval = planner.bounds_for(state)
    while True:
        interval = joint.paired.intersection(interval, planner.bounds_for(state))
        if interval[0] > state.paid + joint.EPS or interval[1] <= state.paid + joint.EPS:
            break
        available = []
        before = cap - state.paid
        quote_budget = min(ticks - 1, round(before * clock))
        for task in planner.tasks(state):
            move, (job, policy), _ = task
            proof = None
            if method != "full" and move.cost and quote_budget > 0:
                proof = compiler.plan(job, policy, state.support[job], quote_budget, method == "stamps")
            if move.cost <= before + joint.EPS or proof is not None:
                available.append((task, proof))
        if not available:
            break
        task, route = min(available, key=lambda row: (row[0][0].cost,
                          len(state.cursors[row[0][0].arm].order), row[0][0].arm))
        move, action, outcomes = task
        if route is not None:
            # Cap the price of reconstruction before asking for its first receipt.
            state, trail, rejected = micro_action(planner, compiler, state, task, quote_budget, clock, method,
                                                  scope, read, random, model)
            bought.extend(trail)
            if not rejected:
                turn += 1
                continue
            method = "full"
            if state.paid + move.cost > cap + joint.EPS:
                break
            task = (move, action, planner.pair.outcomes(action, state.support))
            outcomes = task[2]
        reply = planner.pair.observe(action, accurate) if move.cost else next(iter(outcomes))
        if reply not in outcomes:
            raise ValueError("Shadow settlement fell outside the authenticated world set")
        state = planner.shadow(state, task, reply)
        turn += 1
        bought.append(dict(kind="full" if move.cost else "deduced", arm=move.arm, job=action[0],
                           policy=action[1], charge=move.cost, settled=reply.bill,
                           export=reply.receipts, likelihood=reply.likelihood))
    if state.paid > cap + joint.EPS:
        raise ValueError("Reconstruction exceeded its contracted budget")
    return dict(accept=interval[0] > state.paid + joint.EPS, paid=state.paid, steps=bought,
                bound=interval, shadows=turn)
