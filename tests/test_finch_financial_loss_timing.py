from finch_financial_loss_timing import feedback_witness, verify_signed_bounds


def test_routine_signed_feedback_can_make_timing_adaptive_with_a_fixed_market():
    without_feedback = feedback_witness(False)
    with_feedback = feedback_witness(True)
    deterministic = without_feedback.bounds()
    adaptive = with_feedback.bounds()

    assert deterministic["adaptive"] == deterministic["fixed"] == 1678
    assert adaptive["adaptive"] == 1656 < adaptive["fixed"] == 1658
    verified = verify_signed_bounds(with_feedback, adaptive)
    assert verified["signed_costs"]["adaptive"] == adaptive["adaptive"]
    assert len(verified["adaptive_purchase_rounds"]) >= 2
