"""Project delay exposures without changing the queue executor or the receipt tape."""

from collections import defaultdict
from dataclasses import dataclass
from math import isclose

import vintage_queue_contract_learning as learn
from vintage_queue_decision_gate_direct import Projection, gate


@dataclass(frozen=True)
class Forecast:
    site: tuple
    q: float
    fee: float
    arms: tuple

    def statistics(self, rate, width):
        return tuple(tuple(arm.statistics(rate, width) for arm in conditional) for conditional in self.arms)


class ContractProjection(Projection):
    def __init__(self, receiver, i, cohorts):
        super().__init__(receiver, i)
        self.positions = tuple(dict((j, rank) for rank, j in enumerate(group, 1)) for group in cohorts)

    def _suffix(self, arm, mask, belief, mode, reading):
        if mask == 0:
            return 0.0, {(0, 0): 1.0}
        job, policy = self.dispatch(arm, mask, belief)
        step = len(self.slots) - mask.bit_count() + 1
        now = tuple(max(0, step - roles.get(job, step)) for roles in self.positions)
        rest = mask ^ (1 << job)
        remaining = reading if rest & (1 << self.position) else None
        cost, distribution = 0.0, defaultdict(float)
        transitions = self.transitions(job, policy, mode, reading if job == self.position else None)
        for likelihood, weight, expense in transitions:
            after = gate.base.posterior(belief, *likelihood) if likelihood else belief
            future, outcomes = self.suffix(arm, rest, after, mode, remaining)
            cost += expense + weight * future
            for (a, b), mass in outcomes.items():
                distribution[a + now[0], b + now[1]] += weight * mass
        return cost, dict(distribution)

    def forecast(self, public_score):
        p = self.engine.stationary
        task = self.slots[self.position].task
        laws = gate.report_law(
            self.engine.events, task.cached[self.receipt], task.risk[self.receipt], "stamp",
        )
        q, conditional = 0.0, []
        for seen, calm, stress in laws:
            mass = gate.base.mixture(p, calm, stress)
            if seen != gate.evidence.MATCH:
                q = mass
            posterior = gate.base.posterior(p, calm, stress)
            forecasts = []
            for arm in range(2):
                totals = [self.suffix(arm, self.plans[arm].all, p, mode, ("stamp", seen))
                          for mode in range(2)]
                cost = gate.base.mixture(posterior, totals[0][0], totals[1][0])
                combined = defaultdict(float)
                for weight, (_, outcomes) in zip((1 - posterior, posterior), totals, strict=True):
                    for delays, chance in outcomes.items():
                        combined[delays] += weight * chance
                if not isclose(sum(combined.values()), 1, abs_tol=1e-7):
                    raise ValueError("Conditional settlement forecast does not conserve probability")
                forecasts.append(learn.Arm(cost, tuple(sorted(combined.items()))))
            conditional.append(tuple(forecasts))
        reproduced = learn.mixture(q, *(a.base - b.base for a, b in conditional))
        if not isclose(reproduced, public_score, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Settlement projection changed the original base-cost contrast")
        return Forecast((self.position, self.receipt), q, self.engine.fees["stamp"], tuple(conditional))
