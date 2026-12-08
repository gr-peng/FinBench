"""Procure signed evidence using an observed verification market and a separate trade policy."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from financial_choice_release_belief import certified_subset, forecasts, menus
from financial_choice_release_coverage import suite
from financial_choice_release_credit_value import ReplenishingForecast
from financial_choice_release_factorial_bench import FOCUS, menu, note_weights, scope
from financial_choice_release_factorial_notice import ArrivalForecast
from financial_choice_release_factorial_serve import normalize_market_prior
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_priors import RULES, rule_note
from financial_choice_release_value import STATE_COUNT, planned_action_scores, preferred_lookup


class ObservedMarket:
    """Split before optimizing each future decision only when the desk's current status is observed."""

    def __init__(self, *args, markets, refine, **kwargs):
        self.markets, self.refine = markets, refine
        super().__init__(*args, sale_window=tuple(sorted({step for rounds, _ in markets for step in rounds})), **kwargs)

    def _value(self, belief, turns, probes):
        step = self.horizon - turns
        if turns and self.sale_window and step > max(self.sale_window):
            # Once the desk has closed for every surviving path, their continuations are identical.
            return self.refine((((), 1),)).value(belief, turns, 0)
        if turns and len(self.markets) > 1:
            groups = defaultdict(list)
            for rounds, weight in self.markets:
                groups[step in rounds].append((rounds, weight))
            if len(groups) > 1:
                values, masses = [], []
                for group in groups.values():
                    values.append(self.refine(tuple(group)).value(belief, turns, probes))
                    masses.append(sum(weight for _, weight in group))
                return np.average(values, weights=masses, axis=0)
        return super()._value(belief, turns, probes)


class PendingMarketForecast(ObservedMarket, ArrivalForecast):
    pass


class PublishedMarketForecast(ObservedMarket, ReplenishingForecast):
    pass


class Procurement:
    pending_type = PendingMarketForecast
    published_type = PublishedMarketForecast

    def __init__(self, case, cards, fee, response_calendar):
        releases, evidence, reference, _ = suite(case, ())
        _, announced = menus(case, full=False)
        self.options = (evidence, announced, forecasts(releases, evidence), releases, reference, fee)
        self.length = len(response_calendar)
        self.cards = cards
        self.calendar = tuple(response_calendar)
        self.pending = lru_cache(maxsize=64)(self.pending)
        self.published_with_weights = lru_cache(maxsize=96)(self.published_with_weights)
        self.weights = lru_cache(maxsize=32)(self.weights)

    def weights(self, rule):
        return frozenset(note_weights(self.cards, rule, FOCUS, "typed-100").items()) if rule is not None else frozenset()

    def published(self, market, rule=None):
        return self.published_with_weights(market, self.weights(rule))

    def rollout_options(self):
        return {}

    def published_with_weights(self, market, weights):
        forecast = self.published_type(
            *self.options, horizon=self.length, histories=menu(), reaction_calendar=self.calendar,
            weights=dict(weights), markets=market,
            refine=lambda remaining: self.published_with_weights(remaining, weights),
            **self.rollout_options(),
        )
        if weights:
            forecast.neutral_peer = self.published(market)
        return forecast

    def pending(self, market, arrivals, can_buy=True):
        return self.pending_type(
            *self.options, horizon=self.length, histories=menu(), reaction_calendar=self.calendar,
            arrival_weights=arrivals, by_rule=lambda rule: self.published(market, rule),
            after_purchase=self.pending(market, arrivals, False) if can_buy else None,
            markets=market, refine=lambda remaining: self.pending(remaining, arrivals, can_buy),
            **self.rollout_options(),
        )

    def value(self, forecast, belief, opening, actions, probes, allowance, *, wallet, waiting=None):
        turns = self.length - opening["round"]
        baseline = opening["baseline_action"]
        cell = forecast.credit_cell(opening["coverage_credit"], turns), (
            opening["own_history"] * STATE_COUNT + opening["reference_history"]
        )
        scores = planned_action_scores(waiting or forecast, belief, wallet, baseline, turns, allowance)
        action, best = self.wait_choice(scores, cell, actions, baseline)
        margins = {history: float(score[cell] - best) for history, score in
                   forecast.lookup_scores(belief, wallet, baseline, turns, allowance) if history in probes}
        if margins.keys() != set(probes) or not all(np.isfinite(value) for value in margins.values()):
            raise ValueError("The market procurement score must cover the safe receipt menu")
        return action, margins

    def wait_choice(self, scores, cell, actions, baseline):
        action = max(actions, key=lambda choice: (scores[(choice, *cell)], -choice))
        return action, scores[(action, *cell)]


class MarketState:
    """Track only the market status, rule notice and receipts exposed in the public stream."""

    def __init__(self):
        self.rule = None
        self.open_count = 0

    def observe(self, event):
        kind = event["type"]
        if kind == "task":
            self.belief = scope(event["task"]["scope"])
            self.initial_belief = self.belief
            self.arrivals = event["notice_arrival_weights"]
            self.market = normalize_market_prior(event["receipt_market_prior"])
            union = tuple(sorted({step for rounds, _ in self.market for step in rounds}))
            self.nominal = ((union, 1),)
        elif kind == "notice" and event["version"] == "current":
            self.rule = next((rule for rule in RULES.values() if rule_note(rule, "dated-range") == event["document"]), None)
            if self.rule is None:
                raise ValueError("Unrecognized current rule note")
        elif kind == "turn":
            self.opening = event
            step = event["round"]
            is_open = event["receipt_market_open"]
            self.open_count += is_open
            self.market = tuple((rounds, weight) for rounds, weight in self.market if (step in rounds) == is_open)
            if not self.market:
                raise ValueError("Observed verifier availability is inconsistent with its public prior")
        elif kind == "receipt":
            history, answer = event["receipt"][-2:]
            self.belief = certified_subset(self.belief, history, answer)
        if kind in ("turn", "receipt"):
            self.state = event

    def select(self, planner, *, adaptive, first_open=False):
        probes = self.state["available_probes"]
        if not probes or self.rule is not None or (first_open and self.open_count != 1):
            return None, {}
        # ArrivalForecast already uses hazards conditional on survival. Only future rounds enter these scores.
        market = self.market if adaptive else self.nominal
        forecast = planner.pending(market, self.arrivals)
        waiting = planner.pending(market, self.arrivals, False) if first_open else None
        _, margins = planner.value(forecast, self.belief, self.opening, self.state["available_actions"],
                                   probes, self.state["purchases_remaining"], wallet=Wallet(**self.opening["wallet"]),
                                   waiting=waiting)
        return preferred_lookup(margins.items(), 0), margins


class AnalyticalTrader:
    """Use the same public trade evaluator in both arms of local closed-loop experiments."""

    def __init__(self, state, planner):
        self.market_state = state
        self.planner = planner

    def choose(self):
        state = self.market_state
        event = state.state
        wallet = Wallet(**state.opening["wallet"])
        if event["type"] == "receipt":
            wallet = Wallet(wallet.cash - event["fee"], wallet.fee, wallet.value)
        forecast = self.planner.published(state.nominal, state.rule).conditioned(state.belief)
        allowance = event["purchases_remaining"]
        probes = event["available_probes"] if state.rule is not None else ()
        action, margins = self.planner.value(forecast, state.belief, state.opening, event["available_actions"],
                                             probes, allowance, wallet=wallet)
        probe = preferred_lookup(margins.items(), 0)
        return {"action": action} if probe is None else {"probe": probe}
