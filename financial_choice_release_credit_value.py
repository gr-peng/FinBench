"""Project spendable coverage from the agent's own future settlement receipts."""

from functools import lru_cache

import numpy as np

from financial_choice_release_leases import TARGET
from financial_choice_release_partial import PAIRS
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_value import Forecast, NEXT


class ReplenishingForecast(Forecast):
    """Use integer credit and update it after each predicted own-side settlement."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.units = np.arange(self.horizon * TARGET.numerator + 1)
        self.zero = self.zero[:1]
        self.sale_capacity = tuple(turns if self.sale_window is None else
                                   sum(step >= self.horizon - turns for step in self.sale_window)
                                   for turns in range(self.horizon + 1))
        cached_value = lru_cache(maxsize=192)(self._value)
        cached_action = lru_cache(maxsize=96)(self._action_max)
        self.value = lambda belief, turns, probes: cached_value(belief, turns, min(probes, self.sale_capacity[turns]))
        self.action_max = lambda belief, wallet, baseline, debit, turns, probes: cached_action(
            belief, wallet, baseline, debit, turns, min(probes, self.sale_capacity[turns]))
        self.success = lru_cache(maxsize=128)(self._success)
        self.neutral_peer = self

    def conditioned(self, belief):
        if all(self._weights.get(rule, 1) == 1 for rule in belief):
            return self.neutral_peer
        return self

    def credit_cell(self, credit, turns=None):
        return min(credit, TARGET.numerator * (self.horizon if turns is None else turns))

    def credit_axis(self, continuation):
        # No suffix can owe more than one worst-case debit per remaining round.
        return self.units[:len(continuation) + TARGET.numerator]

    def projected_debit(self, pairs):
        return TARGET.numerator if pairs == PAIRS else 0

    def _success(self, wallet):
        def vector(terms):
            return np.array([self.evidence.prediction(terms, wallet, a)[1] for a in range(ABSTAIN + 1)])

        return vector(self.good), vector(self.bad), np.mean([vector(terms) for terms in self.announced], axis=0)

    def subsequent(self, continuation, wallet, action, move, remaining, favorable, rate):
        good, bad, announced = self.success(wallet)
        p = (1 - rate) * announced[action] + rate * (favorable * good[action] + (1 - favorable) * bad[action])
        # A successful own settlement certifies +1 even with the reference result censored.
        units = self.units[:len(remaining)]
        limit = len(continuation) - 1
        success = continuation[np.minimum(units + TARGET.denominator - TARGET.numerator, limit)[:, None], NEXT[move]]
        failed = continuation[np.clip(remaining, 0, limit)[:, None], NEXT[move]]
        with np.errstate(invalid="ignore"):
            blended = p * success + (1 - p) * failed
        return np.where(p == 0, failed, np.where(p == 1, success, blended))

    def _action_max(self, belief, wallet, baseline, debit, turns, probes):
        continuation = self.value(belief, turns, probes)
        return np.max(self.scores(belief, wallet, baseline, debit, continuation, rate=self.rate(turns)), axis=0)
