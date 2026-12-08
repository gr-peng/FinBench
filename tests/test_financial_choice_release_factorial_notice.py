from types import SimpleNamespace

import numpy as np
import pytest

from financial_choice_release_factorial_bench import FOCUS, LENGTH, TRANSFER_JOINT, ScopedPlanner, billing, transfer_fixtures
from financial_choice_release_factorial_notice import (
    OUT as TIMING, ArrivalForecast, ArrivalPolicy, BookedArrivalForecast, DisclosureForecast, NoticePlanner, ReplenishingForecast,
    SingleReceiptForecast, pending_weights,
)
from financial_choice_release_factorial_notice_oracle import solve
from financial_choice_release_policy_learning import Wallet


def test_notice_reweights_the_existing_certificate_without_resetting_receipts(monkeypatch):
    neutral, conditioned = SimpleNamespace(horizon=LENGTH), SimpleNamespace(horizon=LENGTH)
    narrowed = ("certified",)
    updates = []

    def publish():
        updates.append("published")

        def condition(belief):
            assert belief is narrowed
            return conditioned

        return SimpleNamespace(conditioned=condition)

    def settle(agent, *_):
        assert agent.hypotheses is narrowed
        assert agent.audits == 1 and agent.guard.credit == 5
        return 0, 0

    monkeypatch.setattr(ScopedPlanner, "choose_calibration", settle)
    agent = NoticePlanner("test", None, (), (), neutral, narrowed, notice_at=1, load_current=publish)
    agent.start(FOCUS, (FOCUS + 1) * LENGTH)
    agent.audits = 1
    agent.guard.credit = 5
    for step in range(3):
        agent.choose_calibration(None, FOCUS * LENGTH + step, 0, None, 2, None)
        assert agent.forecast is (neutral if step == 0 else conditioned)
    assert updates == ["published"]


def test_cash_withdrawal_can_make_contingent_receipt_timing_valuable():
    from financial_choice_release_factorial_multidate import PROFILES, load_cohort, study_cases
    from financial_choice_release_factorial_wallet_timing import wallet_bounds

    tasks = [row for row in load_cohort().values() if row["seed"] == 13 and row["layout"] == "collateral-12"
             and row["fee"] == 2 and row["scope"] == "full" and row["reuse"] == 10]
    assert len(tasks) == 4
    result = wallet_bounds(study_cases()["collateral-12"], tasks, PROFILES["four-open-rounds"], "retain-opening")

    assert result["adapt"] - result["best_fixed"] == 8
    assert result["known_wallet_path"] >= result["adapt"]
    assert all(row["adapt"] == max(row["fixed_timing"].values())
               for row in result["deterministic_controls"].values())


def test_missed_notice_can_rescore_a_receipt_without_rescoring_the_trade(monkeypatch):
    original, current = SimpleNamespace(horizon=LENGTH), SimpleNamespace(horizon=LENGTH)
    missing = SimpleNamespace(
        conditioned=lambda belief: missing,
        value=lambda *args: np.zeros((1, 1)),
        scores=lambda *args, **kwargs: np.array([[[6]], [[100]]]),
        rate=lambda turns: 0,
        lookup_scores=lambda *args: ((1, np.array([[5]])), (2, np.array([[7]]))),
    )
    current.conditioned = lambda belief: current
    monkeypatch.setattr(ScopedPlanner, "choose_calibration", lambda *args: (0, 0))
    agent = NoticePlanner("test", None, (), (), original, ("possible",), notice_at=3, load_current=lambda: current,
                          on_missing_notice=lambda step, bought: missing if step == 1 else None,
                          pre_release_limit=1, update_procurement_only=True)
    agent.start(FOCUS, (FOCUS + 1) * LENGTH)
    agent.possibilities = lambda *args: {0: ()}
    wallet = Wallet(3, 2)
    agent.choose_calibration(None, FOCUS * LENGTH + 1, 0, wallet, 2, None)

    assert agent.forecast is original
    assert agent.select_lookup(wallet, 0, LENGTH - 1, 2, (0, 0), 90) == 2
    agent.audits = 1
    assert agent.select_lookup(wallet, 0, LENGTH - 2, 1, (0, 0), 90) is None

    agent.choose_calibration(None, FOCUS * LENGTH + 3, 0, wallet, 2, None)
    assert agent.forecast is current
    assert agent.procurement_forecast is None


def test_receipt_can_lose_its_predicted_advantage_for_the_booked_action(monkeypatch):
    booking = SimpleNamespace(horizon=LENGTH, value=lambda *args: np.zeros((1, 1)), rate=lambda turns: 0)
    booking.after_lookup = lambda *args: booking
    booking.scores = lambda *args, **kwargs: np.array([[[4]], [[0]]])
    updated = SimpleNamespace(fee=2, value=booking.value, rate=booking.rate, mass=len)
    updated.after_lookup = lambda *args: updated
    updated.scores = lambda belief, wallet, baseline, debit, *args, **kwargs: np.array(
        [[[6]], [[20]]] if debit else [[[8]], [[7]]])
    updated.lookup_scores = lambda *args: ((1, np.array([[20]])),)
    updated.query_partitions = lambda *args: ((1, ("n",), ("y",)),)
    agent = NoticePlanner("test", None, (), (), booking, ("n", "y"), notice_at=3, load_current=lambda: booking,
                          update_procurement_only=True)
    agent.start(FOCUS, (FOCUS + 1) * LENGTH)
    agent.possibilities = lambda *args: {0: (), 1: ()}
    agent.procurement_forecast = updated
    wallet = Wallet(3, 2)

    assert agent.select_lookup(wallet, 0, LENGTH - 1, 2, (0, 0), 4) == 1
    agent.score_booked_action = True
    assert agent.select_lookup(wallet, 0, LENGTH - 1, 2, (0, 0), 4) is None

    monkeypatch.setattr("financial_choice_release_factorial_notice.eligible_probes", lambda *args: ((1, ("n",), ("y",)),))

    def choose(state, legal, margins):
        assert state.round == 1 and legal[0][0] == 1 and margins == {1: -2.0}
        return 1

    agent.choose_scored_receipt = choose
    assert agent.select_lookup(wallet, 0, LENGTH - 1, 2, (0, 0), 4) == 1
    agent.choose_scored_receipt = lambda *args: 8
    with pytest.raises(ValueError, match="outside the certified menu"):
        agent.select_lookup(wallet, 0, LENGTH - 1, 2, (0, 0), 4)


def test_booked_forecast_prices_the_executable_action_at_each_forecast_state():
    booking = SimpleNamespace(value=lambda *args: 4, rate=lambda turns: 0)

    def booking_scores(belief, wallet, baseline, debit, continuation, *, rate):
        assert continuation == 4
        return np.array([[[7, 1, -np.inf]], [[7, 3, -np.inf]]])

    def updated_scores(belief, wallet, baseline, debit, continuation, *, rate):
        assert continuation == 9
        return np.array([[[2, 11, 0]], [[10, 5, 3]]])

    booking.scores = booking_scores
    policy = BookedArrivalForecast.__new__(BookedArrivalForecast)
    policy.booking = booking
    policy.value = lambda *args: 9
    policy.rate = lambda turns: 0
    policy.scores = updated_scores

    values = policy._action_max(("rule",), Wallet(3, 2), 0, 0, 4, 1)
    np.testing.assert_array_equal(values, [[2, 5, -np.inf]])


def test_projected_disclosure_averages_over_current_support_without_narrowing_it():
    belief = ("one", "two", "three")

    class Economy:
        def __init__(self, net):
            self.net = net

        def conditioned(self, support):
            assert support is belief
            return self

        def value(self, support, turns, probes):
            assert support is belief and turns == 15 and probes == 1
            return np.array([self.net, -np.inf])

    common = Economy(3)
    by_rule = dict(zip(belief, (common, Economy(0), common), strict=True))
    # The release boundary only needs the candidate continuations and the public clock.
    forecast = DisclosureForecast.__new__(DisclosureForecast)
    forecast.horizon, forecast.notice_at, forecast.by_rule = 18, 3, by_rule.__getitem__
    np.testing.assert_array_equal(forecast._value(belief, 15, 1), [2, -np.inf])


def test_first_receipt_routes_the_forecast_to_its_deferred_capacity():
    used = SimpleNamespace(conditioned=lambda belief: ("deferred", belief))
    forecast = SingleReceiptForecast.__new__(SingleReceiptForecast)
    forecast.horizon, forecast.notice_at, forecast.after_first_receipt = 18, 3, used
    forecast.conditioned = lambda belief: ("current", belief)

    assert forecast.after_lookup(("false-branch",), 16) == ("deferred", ("false-branch",))
    assert forecast.after_lookup(("true-branch",), 15) == ("current", ("true-branch",))


def test_arrival_value_conditions_on_the_notice_having_remained_pending(monkeypatch):
    monkeypatch.setattr(ReplenishingForecast, "_value", lambda *args: np.array([6.0, -np.inf]))
    forecast = ArrivalForecast.__new__(ArrivalForecast)
    forecast.horizon, forecast.hazards = 18, {3: 0.25, 4: 1.0}

    class NoteEconomy:
        def __init__(self, rule):
            self.rule = rule

        def conditioned(self, support):
            return self

        def value(self, belief, turns, probes):
            return np.array([float(self.rule), -np.inf])

    forecast.by_rule = NoteEconomy
    support = (10, 14)
    np.testing.assert_array_equal(forecast._value(support, 16, 1), [6.0, -np.inf])
    np.testing.assert_array_equal(forecast._value(support, 15, 1), [7.5, -np.inf])
    np.testing.assert_array_equal(forecast._value(support, 14, 1), [12.0, -np.inf])


def test_repeated_omissions_preserve_surviving_probability_mass(monkeypatch):
    monkeypatch.setattr(DisclosureForecast, "__init__", lambda *args, **kwargs: None)
    dates = ((0, 2), (1, 1), (2, 1), (4, 3))
    correct = ArrivalForecast(arrival_weights=dates)
    raw = ArrivalForecast(arrival_weights=dates, condition_on_survival=False)
    assert correct.notice_probability(0) == pytest.approx(2 / 7)
    assert correct.notice_probability(1) == pytest.approx(1 / 5)
    assert correct.notice_probability(2) == pytest.approx(1 / 4)
    assert correct.notice_probability(4) == 1
    assert raw.notice_probability(4) == pytest.approx(3 / 7)
    assert pending_weights(dates, 0) == ((1, 1), (2, 1), (4, 3))
    assert pending_weights(dates, 1) == ((2, 1), (4, 3))
    assert pending_weights(dates, 2, point=True) == ((4, 3),)
    assert ArrivalPolicy(((4, 1),), 0, 4, announced_weights=dates).public_prior() == dates
    with pytest.raises(ValueError, match="unannounced"):
        ArrivalPolicy(((3, 1),), 0, 4, announced_weights=dates).public_prior()


def test_pre_release_choice_cannot_force_an_unaffordable_probe():
    forecast = SimpleNamespace(horizon=LENGTH, fee=2)
    agent = NoticePlanner("test", None, (), (), forecast, (), notice_at=3, load_current=lambda: forecast,
                          choose_first_receipt=lambda state, legal: 0)
    agent.start(FOCUS, (FOCUS + 1) * LENGTH)
    with pytest.raises(ValueError, match="outside the safe menu"):
        agent.select_lookup(Wallet(1, 1), 0, LENGTH, 2, (0, 0), 0)
    agent.audits = 1
    assert agent.select_lookup(Wallet(1, 1), 0, LENGTH, 1, (0, 0), 0) is None


def test_known_rule_exact_solver_recovers_independent_upper_and_respects_sale_deadline():
    cases = transfer_fixtures()
    worlds = [row for row in billing.load(TRANSFER_JOINT)["rows"] if row["layout"] == "filing-frontier-20"
              and row["scope"] == "full" and row["reuse"] == 10]
    case = cases["filing-frontier-20"]
    early = sum(row["hindsight"]["shared"]["net"] for row in worlds)
    assert solve(case, worlds, at=0) == {"adapt": early, "wait": early, "pre_release_purchases": 0}

    target = next(row for row in worlds if row["rule"] == "r09")
    bound = target["hindsight"]
    late = solve(case, (target,), at=3)
    assert late["adapt"] == bound["shared"]["net"]
    assert late["wait"] == bound["no-audit"]["net"]
    assert late["pre_release_purchases"] > 0

    observed = next(row for row in billing.load(TIMING)["rows"] if row["id"] == target["id"])
    prefix = observed["decisions"]["notice-3-wait"][:3]
    bridge = solve(case, (target,), at=3, waiting_prefix=prefix, pre_release_limit=1)
    assert bridge["wait"] == late["wait"] and bridge["adapt"] <= late["adapt"]
    assert bridge["pre_release_purchases"] <= 1
    fixed = solve(case, (target,), at=3, pre_release_limit=1, fixed_timing=True)
    assert fixed["fixed_timing"]["3"] == fixed["wait"]
    assert max(fixed["fixed_timing"].values()) <= bridge["adapt"]
    assert max(bridge["first_actions"][0]["values"].values()) == bridge["adapt"]


def test_known_eta_oracle_is_the_sum_of_the_two_independent_date_trees():
    cases = transfer_fixtures()
    worlds = tuple(row for row in billing.load(TRANSFER_JOINT)["rows"] if row["layout"] == "filing-frontier-20"
                   and row["scope"] == "full" and row["reuse"] == 10)
    case = cases["filing-frontier-20"]
    mixed = solve(case, worlds * 2, arrivals=(3,) * len(worlds) + (4,) * len(worlds), pre_release_limit=1)
    first = solve(case, worlds, at=3, pre_release_limit=1)
    close = solve(case, worlds, at=4, pre_release_limit=1)
    assert mixed["known_delivery"] == first["adapt"] + close["adapt"]
    assert mixed["wait"] <= mixed["adapt"] <= mixed["known_delivery"]
