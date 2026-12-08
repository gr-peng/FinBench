"""Roll out a public reference trade, optionally mixing in optimized execution."""

import numpy as np

from financial_choice_release_factorial_market_policy import PendingMarketForecast, Procurement, PublishedMarketForecast

REFERENCE = "reference-rollout"
MIX = "mixed-rollout"


def ordered_actions(baseline, actions):
    return (baseline, *(action for action in actions if action != baseline)) if baseline in actions else tuple(actions)


def projected_value(scores, baseline, weight, *, actions=None):
    """Use the first admissible reference action and retain infeasible states."""
    menu = tuple(range(scores.shape[0])) if actions is None else tuple(actions)
    if weight == 1:
        return np.max(scores[list(menu)], axis=0)
    reference = np.full(scores.shape[1:], -np.inf)
    for action in ordered_actions(baseline, menu):
        np.copyto(reference, scores[action], where=(~np.isfinite(reference) & np.isfinite(scores[action])))
    if weight == 0:
        return reference
    optimal = np.max(scores[list(menu)], axis=0)
    return reference * (1 - weight) + optimal * weight


class ReferenceActions:
    def __init__(self, *args, greedy_weight, **kwargs):
        self.greedy_weight = greedy_weight
        super().__init__(*args, **kwargs)

    def _action_max(self, belief, wallet, baseline, debit, turns, probes):
        continuation = self.value(belief, turns, probes)
        scores = self.scores(belief, wallet, baseline, debit, continuation, rate=self.rate(turns))
        return projected_value(scores, baseline, self.greedy_weight)


class PendingReferenceForecast(ReferenceActions, PendingMarketForecast):
    pass


class PublishedReferenceForecast(ReferenceActions, PublishedMarketForecast):
    pass


class ReferenceProcurement(Procurement):
    pending_type = PendingReferenceForecast
    published_type = PublishedReferenceForecast

    def __init__(self, *args, greedy_weight, **kwargs):
        if not 0 <= greedy_weight <= 1:
            raise ValueError("The probability of optimized execution must be between zero and one")
        self.greedy_weight = greedy_weight
        super().__init__(*args, **kwargs)

    def rollout_options(self):
        return {"greedy_weight": self.greedy_weight}

    def wait_choice(self, scores, cell, actions, baseline):
        if self.greedy_weight == 1:
            return super().wait_choice(scores, cell, actions, baseline)
        action = ordered_actions(baseline, actions)[0]
        return action, float(projected_value(scores[(slice(None), *cell)], baseline, self.greedy_weight, actions=actions))


class RolloutScorer:
    def __init__(self, planner):
        self.planner = planner
        self.rows, self.usage = [], []

    def select(self, _planner, state, _delegate):
        return state.select(self.planner, adaptive=True)

    def check_action(self, _event, _action):
        pass
