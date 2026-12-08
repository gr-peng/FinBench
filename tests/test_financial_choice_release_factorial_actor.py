from types import SimpleNamespace

import numpy as np

import financial_choice_release_factorial_actor_policy as actor
from financial_choice_release_factorial_reference_rollout import projected_value


def test_actor_scores_identify_regret_on_both_sides(monkeypatch):
    def action_scores(forecast, belief, wallet, baseline, turns, allowance, debit=0):
        values = {("all",): (3, 4.5), ("false",): (6, 5), ("true",): (4, 2)}
        return np.asarray(values[belief]).reshape(2, 1, 1)

    monkeypatch.setattr(actor, "planned_action_scores", action_scores)
    monkeypatch.setattr(actor, "action_menu", lambda *_: [0, 1])
    monkeypatch.setattr(actor, "preview", lambda _delegate, _event, receipt=False: (int(receipt), True, []))
    forecast = SimpleNamespace(
        credit_cell=lambda *_: 0, ranking=(), fee=1,
        query_partitions=lambda *_: ((0, ("false",), ("true",)),),
        mass=lambda belief: 2 if belief == ("all",) else 1, after_lookup=lambda *_: None,
    )
    planner = SimpleNamespace(length=8, pending=lambda *_: forecast, value=lambda *_, **__: (1, {0: 0.5}))
    opening = {"type": "turn", "round": 0, "wallet": {"cash": 4, "fee": 1, "value": 21},
               "baseline_action": 0, "own_history": 0, "reference_history": 0, "coverage_credit": 0,
               "purchases_remaining": 2, "available_actions": [0, 1], "available_probes": (0,)}
    state = SimpleNamespace(market=(), arrivals=(), opening=opening, state=opening, belief=("all",))
    veto = actor.ActorScorer(actor.VETO)
    conditioned = actor.ActorScorer(actor.CONDITIONAL)

    assert veto.select(planner, state, None) == (None, {0: -1.0})
    veto.check_action(opening, {"action": 0})
    assert conditioned.select(planner, state, None) == (0, {0: 0.5})
    conditioned.check_action(opening, {"probe": 0})
    conditioned.check_action({"type": "receipt", "round": 0, "receipt": (0, True), "available_actions": [0, 1]},
                             {"action": 1})
    assert veto.expected is None and conditioned.expected is None


def test_receipt_preview_does_not_mutate_the_live_trader():
    class Trader:
        def __init__(self):
            self.state = {"type": "turn"}
            self.decisions, self.usage, self.history, self.observed_bits = [], [], [], []

        def observe(self, event):
            self.state = event
            self.history.append(event)
            self.observed_bits.append(event["receipt"][-2:])

        def choose(self):
            self.decisions.append({"valid": True})
            self.usage.append({"id": "test"})
            return {"action": int(self.state["type"] == "receipt")}

    live = Trader()
    assert actor.preview(live, {"type": "receipt", "receipt": (0, True)}, receipt=True) == (1, True, [{"id": "test"}])
    assert live.state == {"type": "turn"}
    assert not any((live.decisions, live.usage, live.history, live.observed_bits))


def test_projected_trade_uses_the_reference_action_and_only_falls_back_when_infeasible():
    scores = np.asarray([[4, 1, -np.inf], [2, -np.inf, -np.inf], [9, 5, -np.inf]])

    np.testing.assert_allclose(projected_value(scores, 1, 0), [2, 1, -np.inf])
    np.testing.assert_allclose(projected_value(scores, 1, 0.25), [3.75, 2, -np.inf])
    np.testing.assert_allclose(projected_value(scores, 1, 1), [9, 5, -np.inf])
