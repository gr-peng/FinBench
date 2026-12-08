import json

from financial_choice_release_factorial_arrival_flash import CompactPolicy
from financial_choice_release_factorial_serve import BALANCED_ARRIVAL


def test_model_only_gets_the_arrival_prior_updated_by_observed_absence():
    model = CompactPolicy("fixture", None)
    payloads = []

    def answer(prompt, limit):
        payloads.append(json.loads(prompt.splitlines()[-1]))
        return {"text": '{"action":0}'}

    model.request = answer
    model.observe({"type": "task", "notice_arrival_weights": BALANCED_ARRIVAL,
                   "task": {"response_calendar": (0, 0, 0, 0, 1), "scope": "full", "fee": 1}})
    model.observe({"type": "catalogues"})
    model.observe({"type": "notice", "version": "archived", "document": "prior"})
    common = {"type": "turn", "baseline_action": 0, "wallet": {"cash": 3, "fee": 1, "value": 6},
              "coverage_credit": 0, "own_history": 0, "reference_history": 0,
              "available_actions": [0], "available_probes": [1], "purchases_remaining": 2}
    for round in (2, 3):
        model.observe({**common, "round": round})
        assert model.choose() == {"action": 0}
    model.observe({"type": "notice", "version": "current", "document": "effective"})
    model.observe({**common, "round": 4, "available_actions": [0, 1], "available_probes": []})
    assert model.choose() == {"action": 0}

    assert payloads[0]["pending_arrival_weights"] == [[3, 1], [4, 1]]
    assert payloads[1]["pending_arrival_weights"] == [[4, 1]]
    assert payloads[1]["current_notice"] is None
    assert payloads[2]["pending_arrival_weights"] == []
    assert payloads[2]["current_notice"] == "effective"
