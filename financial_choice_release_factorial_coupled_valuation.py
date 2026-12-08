"""Value a receipt under the execution rule used after certification."""

from functools import lru_cache

import numpy as np

from financial_choice_release_belief import simulation
from financial_choice_release_factorial_market_policy import PendingMarketForecast, PublishedMarketForecast
from financial_choice_release_factorial_reference_rollout import ReferenceProcurement, projected_value
from financial_choice_release_value import OWN, REF

COUPLED = "coupled-valuation"


def value_with_delegation(scores, before, compatible, baseline):
    reference = projected_value(scores, baseline, 0)
    admissible = np.isfinite(scores)
    newly_admissible = admissible & ~before
    best_new = np.max(np.where(newly_admissible, scores, -np.inf), axis=0)
    best_old = np.max(np.where(before, scores, -np.inf), axis=0)
    # A replacement has to improve both the proposed fallback and the old certified menu.
    improving = compatible & (best_new > reference + 1e-9) & (best_new > best_old + 1e-9)
    return np.where(improving, best_new, reference)


class DelegatedActions:
    def __init__(self, *args, initial_belief, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_belief = initial_belief
        orders = tuple(simulation(rule, self.ranking) for rule in initial_belief)
        self.initial_history = np.array([all((int(a), int(b)) in order for order in orders)
                                         for a, b in zip(OWN, REF, strict=True)])
        self.prior_menu = lru_cache(maxsize=32)(self.prior_menu)

    def prior_menu(self, wallet, baseline, debit, credit_rows):
        # Legality depends on funded credit and the certificate, independently of the predicted reward law.
        continuation = np.zeros((credit_rows, len(OWN)))
        return np.isfinite(self.scores(self.initial_belief, wallet, baseline, debit, continuation, rate=0))

    def _action_max(self, belief, wallet, baseline, debit, turns, probes):
        continuation = self.value(belief, turns, probes)
        rate = self.rate(turns)
        scores = self.scores(belief, wallet, baseline, debit, continuation, rate=rate)
        if belief == self.initial_belief:
            return projected_value(scores, baseline, 0)
        before = self.prior_menu(wallet, baseline, debit, len(continuation))
        return value_with_delegation(scores, before, self.initial_history, baseline)


class DelegatedPendingForecast(DelegatedActions, PendingMarketForecast):
    pass


class DelegatedPublishedForecast(DelegatedActions, PublishedMarketForecast):
    pass


class CoupledProcurement(ReferenceProcurement):
    """Price a buy with the certified execution rule and a forecast of the unassisted reference policy."""

    pending_type = DelegatedPendingForecast
    published_type = DelegatedPublishedForecast

    def __init__(self, *args, initial_belief):
        self.initial_belief = initial_belief
        super().__init__(*args, greedy_weight=0)

    def rollout_options(self):
        return {"initial_belief": self.initial_belief}
