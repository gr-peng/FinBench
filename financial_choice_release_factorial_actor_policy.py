"""Price a currently available receipt using the trader's contingent actions."""

from copy import copy

import numpy as np

from financial_choice_release_belief import action_relations
from financial_choice_release_information_oracle import margin
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_value import STATE_COUNT, planned_action_scores, preferred_lookup

VETO = "executor-veto"
CONDITIONAL = "executor-conditional"


def action_menu(ranking, belief, opening, wallet, debit):
    pairs = action_relations(belief, ranking, opening["own_history"], opening["reference_history"],
                             opening["baseline_action"], wallet, debit)
    return [action for action, outcomes in pairs if opening["coverage_credit"] + margin(outcomes) >= 0]


def preview(delegate, event, *, receipt=False):
    """Reuse the exact actor prompt without adding a hypothetical event to the real stream."""
    branch = copy(delegate)
    branch.decisions, branch.usage = [], []
    branch.history = list(delegate.history)
    branch.observed_bits = list(delegate.observed_bits)
    if receipt:
        branch.observe(event)
    else:
        branch.state = event
    decision = branch.choose()
    return decision["action"], branch.decisions[0]["valid"], branch.usage


class ActorScorer:
    """Adjust the structural score at the first trade, retaining its continuation."""

    def __init__(self, mode):
        if mode not in (VETO, CONDITIONAL):
            raise ValueError("Choose a symmetric executor score or the one-sided purchase veto")
        self.mode = mode
        self.rows, self.usage = [], []
        self.expected = None

    def select(self, planner, state, delegate):
        event = state.state
        wallet = Wallet(**state.opening["wallet"])
        forecast = planner.pending(state.market, state.arrivals)
        allowance = event["purchases_remaining"]
        probes = event["available_probes"]
        _, structural = planner.value(forecast, state.belief, state.opening, event["available_actions"],
                                      probes, allowance, wallet=wallet)
        candidate = max(structural, key=structural.__getitem__)
        if self.mode == VETO and structural[candidate] <= 1e-9:
            return None, structural

        turns = planner.length - event["round"]
        baseline = event["baseline_action"]
        cell = (forecast.credit_cell(event["coverage_credit"], turns),
                event["own_history"] * STATE_COUNT + event["reference_history"])
        wait = planned_action_scores(forecast, state.belief, wallet, baseline, turns, allowance)
        structural_wait = max(wait[(action, *cell)] for action in event["available_actions"])
        action, valid, used = preview(delegate, {**event, "available_probes": ()})
        self.usage.extend(used)
        actual_wait = wait[(action, *cell)]

        _, no, yes = next(p for p in forecast.query_partitions(state.belief, turns, allowance) if p[0] == candidate)
        branches = {}
        expected, ideal = 0.0, 0.0
        for answer, belief in ((False, no), (True, yes)):
            options = action_menu(forecast.ranking, belief, state.opening, wallet, forecast.fee)
            hypothetical = {"type": "receipt", "round": event["round"], "receipt": (candidate, answer),
                            "fee": forecast.fee, "available_actions": options, "available_probes": (),
                            "purchases_remaining": allowance - 1}
            picked, valid_receipt, used = preview(delegate, hypothetical, receipt=True)
            self.usage.extend(used)
            table = planned_action_scores(forecast.after_lookup(belief, turns), belief, wallet, baseline, turns,
                                          allowance - 1, forecast.fee)
            realized = table[(picked, *cell)]
            optimal = max(table[(allowed, *cell)] for allowed in options)
            probability = forecast.mass(belief) / forecast.mass(state.belief)
            branches[answer] = {"action": picked, "valid": valid_receipt, "menu": options, "mass": probability,
                                "structural": float(optimal), "executor": float(realized)}
            expected += probability * realized
            ideal += probability * optimal

        if not np.isfinite([expected, ideal, structural_wait, actual_wait]).all():
            raise ValueError("The public actor selected an action outside the admissible value table")
        if not np.isclose(ideal - structural_wait, structural[candidate], rtol=0, atol=1e-8):
            raise ValueError("Counterfactual branch values did not reconstruct the structural baseline")
        wait_value = structural_wait if self.mode == VETO else actual_wait
        margins = {candidate: float(expected - wait_value)}
        selected = preferred_lookup(margins.items(), 0)
        if self.mode == VETO and margins[candidate] > structural[candidate] + 1e-8:
            raise ValueError("Constraining the purchased branch cannot raise its structural value")
        row = {"round": event["round"], "candidate": candidate, "selected": selected,
               "structural_margin": structural[candidate], "veto_margin": float(expected - structural_wait),
               "conditional_margin": float(expected - actual_wait),
               "wait": {"action": action, "valid": valid, "structural": float(structural_wait), "executor": float(actual_wait)},
               "branches": [{"answer": answer, **value} for answer, value in branches.items()]}
        self.rows.append(row)
        self.expected = row, branches
        return selected, margins

    def check_action(self, event, request):
        if self.expected is None:
            return
        row, branches = self.expected
        if row["round"] != event["round"]:
            raise ValueError("The receipt forecast did not match the current round")
        chosen = row["selected"]
        if event["type"] == "turn" and chosen is not None:
            if request != {"probe": chosen}:
                raise ValueError("The tool did not execute the planned purchase")
            return
        if event["type"] == "receipt":
            history, result = event["receipt"][-2:]
            expected = branches[result]
            if chosen != history or event["available_actions"] != expected["menu"]:
                raise ValueError("The actual signed receipt produced a different legal menu from its forecast")
        else:
            expected = row["wait"]
        if request != {"action": expected["action"]}:
            raise ValueError("The realized actor response did not match the frozen branch prediction")
        self.expected = None
