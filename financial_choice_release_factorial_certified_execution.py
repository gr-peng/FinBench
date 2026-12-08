"""Delegate an action only when paid evidence certifies it in the current public state."""

import math

from financial_choice_release_belief import simulation
from financial_choice_release_factorial_actor_policy import action_menu
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_value import STATE_COUNT, planned_action_scores


class CertifiedExecution:
    """Use a newly admissible trade when it improves projected net value."""

    def __init__(self, planner=None):
        self.planner = planner
        self.rows = []

    def revise(self, planner, state, request):
        if "action" not in request or state.belief == state.initial_belief:
            return request
        planner = self.planner or planner
        event, opening = state.state, state.opening
        # A receipt may already have justified the history. An unlicensed prefix has no comparable menu.
        ranking = planner.options[2]
        pair = opening["own_history"], opening["reference_history"]
        if any(pair not in simulation(rule, ranking) for rule in state.initial_belief):
            self.rows.append({"round": event["round"], "model": request["action"], "history_requires_evidence": True})
            return request

        wallet = Wallet(**opening["wallet"])
        debit = event.get("fee", 0)
        authorized = set(event["available_actions"])
        before = set(action_menu(ranking, state.initial_belief, opening, wallet, debit))
        newly_authorized = authorized - before
        if not newly_authorized:
            return request
        if not before <= authorized:
            raise ValueError("Signed evidence cannot remove an action at the same funds and public history")

        turns = planner.length - opening["round"]
        baseline = opening["baseline_action"]
        allowance = event["purchases_remaining"]
        # The already-paid evidence uses the shared lifetime budget and consumes its early slot.
        if state.rule is None:
            forecast = planner.pending(state.market, state.arrivals, False)
        else:
            forecast = planner.published(state.market, state.rule).conditioned(state.belief)
        cell = forecast.credit_cell(opening["coverage_credit"], turns), pair[0] * STATE_COUNT + pair[1]
        scores = planned_action_scores(forecast, state.belief, wallet, baseline, turns, allowance, debit)
        model_action = request["action"]
        if model_action not in authorized:
            raise ValueError("The actor's fallback must belong to the certified public menu")
        eligible = {action: float(scores[(action, *cell)]) for action in newly_authorized}
        preferred = max(eligible, key=lambda action: (eligible[action], -action))
        original = float(scores[(model_action, *cell)])
        gain = eligible[preferred] - original
        if not math.isfinite(gain):
            raise ValueError("A certified trade lacks a valuation")
        previous_value = max((float(scores[(action, *cell)]) for action in before), default=None)
        incremental = eligible[preferred] - previous_value if previous_value is not None else None
        chosen = preferred if gain > 1e-9 and (incremental is None or incremental > 1e-9) else model_action
        self.rows.append({"round": event["round"], "stage": event["type"], "before": sorted(before),
                          "newly_authorized": sorted(newly_authorized), "model": model_action, "action": chosen,
                          "suggested": preferred, "predicted_gain": gain, "gain_over_previous_menu": incremental})
        return {"action": chosen}
