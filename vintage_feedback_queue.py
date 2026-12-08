"""Order mandatory, deadline-constrained tasks to learn from their paid receipts."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import log, prod
from random import Random

import numpy as np

from vintage_endogenous_feedback import base, belief_branches, evidence, evidence_state


@dataclass(frozen=True)
class Slot:
    task: base.Task
    deadline: int
    exports: bool


@dataclass(frozen=True)
class Rule:
    dispatch: str
    advance: int
    allow_probe: bool
    credit_logs: bool = True
    transfer_logs: bool = True


class Queue:
    def __init__(self, engine, slots, probe, rule):
        self.engine, self.slots, self.probe, self.rule = engine, slots, probe, rule
        self.all = (1 << len(slots)) - 1
        self.actions = lru_cache(maxsize=None)(self._actions)
        self.value = lru_cache(maxsize=None)(self._value)
        self.observations = lru_cache(maxsize=None)(self._observations)
        if not self.feasible(self.all):
            raise ValueError("The mandatory queue is infeasible")

    def indices(self, mask):
        return [i for i in range(len(self.slots)) if mask & (1 << i)]

    def feasible(self, mask):
        done = len(self.slots) - mask.bit_count()
        deadlines = sorted(self.slots[i].deadline for i in self.indices(mask))
        return all(done + rank <= due for rank, due in enumerate(deadlines, 1))

    def eligible(self, mask):
        now = len(self.slots) - mask.bit_count() + 1
        return tuple(i for i in self.indices(mask)[:self.rule.advance + 1]
                     if now <= self.slots[i].deadline and self.feasible(mask ^ (1 << i)))

    def _observations(self, task, use_log):
        priors = self.engine.grid[:, None]
        return tuple(
            (base.mixture(self.engine.grid, *cost), *belief_branches(priors, law)) if use_log
            else (base.mixture(self.engine.grid, *cost), None, None)
            for cost, law in self.engine.kernel(task)
        )

    def probe_laws(self):
        cached, risk = self.probe
        laws = [evidence.likelihoods((cached,), (risk,), mode)[0] for mode in self.engine.events]
        return {"stamp": np.array([(x[0], x[1] + x[2]) for x in laws]), "quote": np.array(laws)}

    def _actions(self, mask, probe_available):
        result = {}
        for i in self.eligible(mask):
            slot = self.slots[i]
            future = self.value(mask ^ (1 << i), probe_available)
            for policy, (cost, weights, posterior) in enumerate(
                self.observations(slot.task, slot.exports and self.rule.credit_logs)
            ):
                continuation = future if weights is None else (
                    weights * np.interp(posterior, self.engine.grid, future)
                ).sum(axis=1)
                result["task", i, policy] = cost + continuation
        if not result:
            raise ValueError("No action can preserve all remaining deadlines")
        if probe_available:
            future = self.value(mask, False)
            for tool, rates in self.probe_laws().items():
                weights, posterior = belief_branches(self.engine.grid[:, None], rates)
                later = (weights * np.interp(posterior, self.engine.grid, future)).sum(axis=1)
                result["probe", tool, -1] = self.engine.fees[tool] + later
        return result

    def _value(self, mask, probe_available):
        if not mask:
            return np.zeros_like(self.engine.grid)
        return np.minimum.reduce(list(self.actions(mask, probe_available).values()))

    def choose(self, mask, p, probe_available, rng):
        if self.rule.dispatch == "planned":
            if not probe_available and (not self.rule.credit_logs or not any(
                self.slots[i].exports for i in self.indices(mask)
            )):
                first = self.eligible(mask)[0]
                return "task", first, self.engine.choose(self.slots[first].task, p)[1]
            values = self.actions(mask, probe_available)
            scores = {a: np.interp(p, self.engine.grid, v) for a, v in values.items()}
            best = min(scores.values())
            return next(a for a, value in scores.items() if value < best + 1e-9)
        eligible = self.eligible(mask)
        if self.rule.dispatch == "random":
            index = rng.choice(eligible)
            return "task", index, self.engine.choose(self.slots[index].task, p)[1]
        choices = []
        for i in eligible:
            slot = self.slots[i]
            cost, policy = self.engine.choose(slot.task, p)
            if self.rule.dispatch == "entropy" and slot.exports:
                _, law = self.engine.kernel(slot.task)[policy]
                weight, after = belief_branches(p, law)
                cost = sum(float(w) * base.entropy(float(q)) for w, q in zip(weight, after, strict=True))
            elif self.rule.dispatch == "entropy":
                cost = base.entropy(p)
            choices.append((cost, i, policy))
        _, index, policy = min(choices)
        return "task", index, policy

    def close(self):
        self.value.cache_clear()
        self.actions.cache_clear()
        self.observations.cache_clear()


def run_queue(engine, slots, worlds, probe, probe_world, rule, seed):
    queue = Queue(engine, slots, probe, rule)
    p, mask, time, bought = engine.stationary, queue.all, 0, None
    armed = rule.allow_probe
    results, rng = [], Random(seed)
    while mask:
        kind, selected, policy = queue.choose(mask, p, armed, rng)
        before = p
        if kind == "probe":
            if not armed:
                raise ValueError("Queue attempted to purchase a second probe")
            rates = queue.probe_laws()[selected]
            index = int(probe_world != evidence.MATCH) if selected == "stamp" else probe_world
            p = base.posterior(p, *rates[:, index])
            observed = evidence.STALE if selected == "stamp" and index else probe_world
            bought = dict(time=time, tool=selected, observed=observed, fee=engine.fees[selected], prior=before, after=p,
                          likelihood=rates[:, index].tolist())
            armed = False
            continue
        slot = slots[selected]
        if selected not in queue.eligible(mask):
            raise ValueError("Queue consumed an unavailable task")
        policy_engine = engine.planners(slot.task)[0][policy]
        settlement = evidence.execute(policy_engine, worlds[selected], slot.task.cap, policy_engine.exact)
        rates = None
        if slot.exports:
            observed = evidence_state(settlement["history"], len(slot.task.cached))
            rates = tuple(base.state_likelihood(evidence.likelihoods(slot.task.cached, slot.task.risk, mode), observed)
                          for mode in engine.events)
            if rule.transfer_logs:
                p = base.posterior(p, *rates)
        mask ^= 1 << selected
        time += 1
        results.append(dict(index=selected, slot=asdict(slot), time=time, policy=engine.palette[policy],
                            prior=before, after=p, result=settlement, likelihood=rates))
    queue.close()
    fee = bought["fee"] if bought is not None else 0
    return dict(tasks=results, probe=bought, audit_fee=fee,
                objective=fee + sum(r["result"]["objective"] for r in results))

def shared_log_evidence(batch, stationary):
    """Log predictive likelihood ratio of a shared regime against independent regimes."""
    logs = [t["likelihood"] for t in batch["tasks"] if t["likelihood"] is not None]
    if batch["probe"] is not None:
        logs.append(batch["probe"]["likelihood"])
    if len(logs) < 2:
        return 0.0
    normal, stress = (prod(r[i] for r in logs) for i in (0, 1))
    return log(base.mixture(stationary, normal, stress)) - sum(log(base.mixture(stationary, *r)) for r in logs)
