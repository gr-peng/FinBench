from financial_choice_release_factorial_receipt_residual import SUPPORT
from financial_choice_release_factorial_receipt_residual_policy import acquisition, decide, menu, policy_scores


def test_outside_training_coverage_preserves_the_structured_receipt_scores():
    features = {0: {**dict.fromkeys(SUPPORT, 0), "structured_margin": 1.0, "rounds_to_notice": 3}}
    model = {"rounds": [0, 1], "leads": [1, 2], "max_adjustment": 2.0,
             "support": {"center": [0] * len(SUPPORT), "scale": [1] * len(SUPPORT),
                         "points": [[0] * len(SUPPORT)], "radius": 0.5}}

    scores, reason = policy_scores(features, model, 0, "time-supported")
    assert reason == "timing" and scores == {0: 1.0} and decide(scores) == 0

    features[0]["rounds_to_notice"] = 2
    scores, reason = policy_scores(features, model, 0, "state-supported")
    assert reason == "state" and scores == {0: 1.0} and decide(scores) == 0


def test_a_purchase_threshold_can_delay_booking_while_preserving_probe_order():
    first, second = menu()[:2]
    options = {first: {"structured_margin": 2.0, "rounds_to_notice": 2},
               second: {"structured_margin": 1.0, "rounds_to_notice": 2}}
    fold = {"rounds": [0], "leads": [2], "thresholds": {"threshold": 1.5, "stable-threshold": 2.5}}

    assert acquisition(options, fold, 0, "threshold") == (first, "covered")
    assert acquisition(options, fold, 0, "stable-threshold") == (None, "covered")
    assert acquisition(options, fold, 1, "stable-threshold") == (first, "timing")
