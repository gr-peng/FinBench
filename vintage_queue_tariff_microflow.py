"""Run deadline-feasible billing pilots and update a scope-aware fee model."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

import vintage_feedback_queue as queue
import vintage_queue_tariff_set_decision as sets


@dataclass(frozen=True)
class Flow:
    order: tuple
    delay: tuple


def exposure(positions, cohorts):
    return tuple(sum(max(0, positions[job] - target)
                     for target, job in enumerate(cohort, 1)) for cohort in cohorts)


def legal_flows(deadlines, cohorts):
    """Keep the cheapest executable schedule for each observable exposure."""
    focus = set().union(*cohorts)
    choices = {}
    job_sets = [tuple(sorted(focus))]
    job_sets.extend(tuple(sorted(focus | {job})) for job in range(len(deadlines)) if job not in focus)
    for jobs in job_sets:
        for order in permutations(jobs):
            positions = {job: i for i, job in enumerate(order, 1)}
            if any(position > deadlines[job] for job, position in positions.items()):
                continue
            delay = exposure(positions, cohorts)
            if delay in sets.INDEX:
                choices.setdefault(delay, Flow(order, delay))
    return tuple(choices.values())


@dataclass(frozen=True)
class Pricing:
    setup: float
    task: float
    rate: float

    def charge(self, n, bill):
        return self.setup + self.task * n + self.rate * bill


def execute(engine, batch, slots, cohorts, flow, tariff, waiver, pricing, seed):
    order = flow.order
    focus = set().union(*cohorts)
    if len(set(order)) != len(order) or not focus.issubset(order) or not all(
        0 <= job < len(slots) and rank <= slots[job].deadline for rank, job in enumerate(order, 1)
    ):
        raise ValueError("Pilot violates its mandatory jobs or original deadlines")
    result = queue.run_queue(engine, tuple(slots[i] for i in order), tuple(batch.worlds[i] for i in order),
                             batch.probe[:2], batch.probe[2], queue.Rule("cost", 0, False), seed)
    positions = {order[row["index"]]: row["time"] for row in result["tasks"]}
    delay = exposure(positions, cohorts)
    if delay != flow.delay:
        raise ValueError("Executed pilot does not match its advertised exposure")
    bill = max(0, tariff.fee(delay) - waiver)
    return dict(order=order, delay=delay, bill=bill, charge=pricing.charge(len(order), bill),
                task_objective=float(result["objective"]),
                verified=sum(int(row["result"]["verified"]) for row in result["tasks"]))


@dataclass(frozen=True)
class Query:
    source: str
    delay: tuple
    order: tuple = ()


def replies(query, tables, waivers):
    amounts = tables[:, sets.INDEX[query.delay]]
    return np.maximum(0, amounts - waivers) if query.source == "pilot" else amounts


def reconcile(ordinary, joint, restriction, source):
    """Use production evidence as the independent anchor for rolling back pilot transfer."""
    if source == "history":
        ordinary = ordinary & restriction
    updated = joint & restriction
    rollback = bool(np.any(ordinary) and not np.any(updated))
    return ordinary, ordinary.copy() if rollback else updated, rollback


def choose(costs):
    scores = sets.worst_regret(costs)
    action = int(np.argmin(scores))
    return action, float(scores[action])


def evaluate(query, costs, tables, waivers, price, copy_fee, charge_cap):
    """Compute the residual deployment regret and total paid loss for each possible reply."""
    quoted = replies(query, tables, waivers)
    outcomes = []
    for value in np.unique(quoted):
        _, residual = choose(costs[:, quoted == value])
        paid = price.charge(len(query.order), int(value)) if query.source == "pilot" else copy_fee
        outcomes.append(dict(bill=int(value), regret=residual, paid=paid))
    if max(x["paid"] for x in outcomes) > charge_cap:
        return None
    return outcomes


def menu(costs, tables, waivers, queries, price, copy_fee, charge_cap):
    planned = {}
    for query in queries:
        outcomes = evaluate(query, costs, tables, waivers, price, copy_fee, charge_cap)
        if outcomes is None or len(outcomes) == 1:
            continue
        objective = max(x["regret"] + x["paid"] for x in outcomes)
        planned[query] = (objective, outcomes)
    return planned


def pick(planned, stop):
    query = min(planned, key=lambda x: planned[x][0], default=None)
    return query if query is not None and planned[query][0] + 1e-9 < stop else None
