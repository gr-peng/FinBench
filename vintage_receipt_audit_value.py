"""Decide whether to buy post-task evidence that could improve later settlements."""

from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import log2, prod

import vintage_active_action_evidence as evidence


@dataclass(frozen=True)
class Task:
    cached: tuple
    risk: tuple
    threshold: int
    cap: int


@dataclass(frozen=True)
class Rule:
    signal: str
    horizon: int
    retention: float


def mixture(p, normal, stress):
    return (1 - p) * normal + p * stress


def posterior(p, normal, stress):
    return p * stress / mixture(p, normal, stress)


def forecast(p, stationary, retention, steps):
    return stationary + (p - stationary) * retention ** steps


def entropy(p):
    return -sum(q * log2(q) for q in (p, 1 - p) if q > 0)


def information_value(p, branches, loss):
    """One paid observation, with a fresh decision under each posterior."""
    return max(0, loss(p) - sum(w * loss(after) for w, after in branches))


def state_likelihood(rows, state):
    return prod(
        1 if seen == evidence.UNKNOWN else
        prob[evidence.NO] + prob[evidence.YES] if seen == evidence.STALE else prob[seen]
        for prob, seen in zip(rows, state, strict=True)
    )


def outcomes(rows, state, action):
    i, tool = action
    rates = rows[i]
    if tool == "stamp":
        return {evidence.MATCH: rates[0], evidence.STALE: rates[1] + rates[2]}
    if state[i] == evidence.STALE:
        return {j: rates[j] / (rates[1] + rates[2]) for j in (evidence.NO, evidence.YES)}
    return dict(zip(evidence.REPORTS, rates, strict=True))


class Controller:
    def __init__(self, fees, events, palette, stationary):
        self.fees, self.events, self.palette, self.stationary = fees, events, palette, stationary
        self.planners = lru_cache(maxsize=768)(self._planners)
        self.loss_table = lru_cache(maxsize=4096)(self._loss_table)

    def _planners(self, task):
        def planner(p):
            events = tuple(dict(event, weight=weight)
                           for event, weight in zip(self.events, (1 - p, p), strict=True))
            return evidence.Planner(task.cached, task.risk, task.threshold, self.fees, events, correlated=True)
        return tuple(planner(p) for p in self.palette), (planner(0), planner(1))

    def _loss_table(self, task):
        policies, regimes = self.planners(task)
        start = (evidence.UNKNOWN,) * len(task.cached)

        def evaluate(policy, regime):
            @lru_cache(maxsize=None)
            def loss(state, budget):
                if evidence.certificate(state, task.cached, task.threshold):
                    return self.fees["commit"]
                action = policy.exact(state, budget)
                if action is None:
                    return self.fees["no_decision"]
                fee = self.fees[action[1]]
                return fee + sum(w * loss(s, budget - fee) for s, w in regime.branches(state, action).items())
            value = loss(start, task.cap)
            loss.cache_clear()
            return value

        return tuple(tuple(evaluate(policy, regime) for regime in regimes) for policy in policies)

    def choose(self, task, p):
        row = self.loss_table(task)
        return min((mixture(p, *pair), i) for i, pair in enumerate(row))

    def audit(self, task, state, p, templates, max_spend, rule):
        """Price unused evidence conditional on the ordinary path already observed."""
        if not templates or max_spend <= 0:
            return ()
        rows = tuple(evidence.likelihoods(task.cached, task.risk, event) for event in self.events)
        planner = self.planners(task)[0][0]
        tables = tuple(self.loss_table(q) for q in templates)

        @lru_cache(maxsize=None)
        def forecast_loss(probability):
            result = 0.0
            for step in range(1, rule.horizon + 1):
                next_p = forecast(probability, self.stationary, rule.retention, step)
                result += sum(min(mixture(next_p, *row) for row in table) for table in tables) / len(tables)
            return result

        offers = []
        for action in planner.options(state, max_spend):
            r0, r1 = (outcomes(laws, state, action) for laws in rows)
            branches = tuple((mixture(p, r0[y], r1[y]), posterior(p, r0[y], r1[y])) for y in r0)
            gross = information_value(p, branches, forecast_loss)
            info = information_value(p, branches, entropy)
            fee = self.fees[action[1]]
            offers.append(dict(action=action, fee=fee, value=gross, bits=info, net=gross - fee))
        forecast_loss.cache_clear()
        return tuple(offers)

    def stream(self, blocks, rule, *, spend_per_release, memory, fixed=False, free=False):
        p, past, count = self.stationary, deque(maxlen=memory), 0
        frames = []
        for block in blocks:
            remaining, frame = spend_per_release, []
            for task, world in block:
                p = forecast(p, self.stationary, rule.retention, 1)
                _, policy = self.choose(task, self.stationary if fixed else p)
                planner = self.planners(task)[0][policy]
                result = evidence.execute(planner, world, task.cap, planner.exact)
                state = [evidence.UNKNOWN] * len(task.cached)
                for observation in result["history"]:
                    state[observation["i"]] = observation["observed"]
                state = tuple(state)
                rows = tuple(evidence.likelihoods(task.cached, task.risk, event) for event in self.events)
                learned = posterior(p, *(state_likelihood(laws, state) for laws in rows))
                past.append(task)
                offers = self.audit(task, state, learned, tuple(past), remaining, rule)
                buy = select(offers, rule, count, free=free)
                after = learned
                result.update(audits=0, audit_fees=0)
                if buy is not None:
                    action = buy["action"]
                    received = evidence.observe(state, action, world[action[0]])[action[0]]
                    after = posterior(learned, *(outcomes(laws, state, action)[received] for laws in rows))
                    remaining -= buy["fee"]
                    fee = 0 if free else buy["fee"]
                    buy = dict(buy, received=received)
                    result.update(audits=1, audit_fees=fee, fees=result["fees"] + fee,
                                  objective=result["objective"] + fee)
                frame.append(dict(task=asdict(task), prior=p, after_task=learned, after_audit=after, policy=self.palette[policy],
                                  offers=list(offers), purchase=buy, result=result))
                p, count = after, count + 1
            frames.append(frame)
        return frames


def select(offers, rule, count, *, free=False):
    if not offers or rule.signal == "none":
        return None
    if rule.signal == "periodic":
        return next((x for x in offers if x["action"][1] == "stamp"), None) if count % 4 == 3 else None
    if rule.signal == "entropy":
        return max(offers, key=lambda x: x["bits"] / x["fee"]) if count % 4 == 3 else None
    score = "value" if free else "net"
    best = max(offers, key=lambda x: x[score])
    return best if best[score] > 1e-9 else None
