from types import SimpleNamespace

import numpy as np
import pytest

from financial_choice_release_factorial_certified_execution import CertifiedExecution
import financial_choice_release_factorial_certified_execution as execution
import financial_choice_release_factorial_execution_eval as factorial
from financial_choice_release_factorial_execution_eval import paired_effects
from financial_choice_release_factorial_coupled_valuation import value_with_delegation


@pytest.mark.parametrize(("scores", "expected"), [((0, 2, 5), 2), ((0, 7, 5), 0)])
def test_delegation_requires_a_profitable_new_right(monkeypatch, scores, expected):
    monkeypatch.setattr(execution, "simulation", lambda *_: {(0, 0)})
    monkeypatch.setattr(execution, "action_menu", lambda *_: [0, 1])
    monkeypatch.setattr(execution, "planned_action_scores", lambda *_: np.asarray(scores).reshape(3, 1, 1))
    forecast = SimpleNamespace(credit_cell=lambda *_: 0)
    planner = SimpleNamespace(options=(None, None, ()), length=4, pending=lambda *_: forecast)
    opening = {"round": 1, "wallet": {"cash": 4, "fee": 1, "value": 21},
               "baseline_action": 0, "own_history": 0, "reference_history": 0, "coverage_credit": 0}
    event = {"type": "receipt", "round": 1, "available_actions": [0, 1, 2], "purchases_remaining": 1, "fee": 1}
    state = SimpleNamespace(opening=opening, state=event, belief=("known",), initial_belief=("known", "other"),
                            rule=None, market=(), arrivals=())
    actuator = CertifiedExecution()
    assert actuator.revise(planner, state, {"action": 0}) == {"action": expected}
    assert actuator.rows[0]["newly_authorized"] == [2]


def test_only_real_evidence_can_trigger_delegation():
    state = SimpleNamespace(belief=("same",), initial_belief=("same",))
    actuator = CertifiedExecution()
    assert actuator.revise(None, state, {"action": 3}) == {"action": 3}
    assert actuator.rows == []


def test_factorial_contrast_subtracts_shared_treatment_effects():
    trials = {arm: {"result": {"net": value}} for arm, value in zip(
        ("wait-model", "early-model", "wait-delegate", "early-delegate"), (10, 9, 11, 15), strict=True)}
    assert paired_effects(trials) == {"early_with_model": -1, "early_with_delegation": 4,
                                     "delegation_without_early": 1, "delegation_with_early": 6, "interaction": 5}


def test_coupled_value_uses_the_same_evidence_rule_at_future_decisions():
    scores = np.array([[[1, 1, 1, -np.inf]], [[4, 8, 4, -np.inf]], [[7, 7, 7, -np.inf]]])
    before = np.array([[[True, True, True, False]], [[True, True, True, False]], [[False] * 4]])
    compatible = np.array([True, True, False, False])
    np.testing.assert_allclose(value_with_delegation(scores, before, compatible, 0), [[7, 1, 1, -np.inf]])


def test_retry_only_resubmits_transient_gateway_faults(monkeypatch):
    statuses = iter((502, 200, 401))
    pauses = []

    def complete(*_, **__):
        status = next(statuses)
        if status != 200:
            raise factorial.CampusHTTPError(status)
        return {"text": "ok"}

    monkeypatch.setattr(factorial.Campus, "complete", complete)
    monkeypatch.setattr(factorial, "sleep", pauses.append)
    client = object.__new__(factorial.RetryingCampus)
    assert client.complete("prompt", "case") == {"text": "ok"}
    with pytest.raises(factorial.CampusHTTPError, match="401"):
        client.complete("prompt", "case")
    assert pauses == [1]
