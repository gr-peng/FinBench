from types import SimpleNamespace

import numpy as np

from financial_choice_release_factorial_bench import billing
from financial_choice_release_factorial_market import MANIFEST, PUBLIC, market_bounds, market_layouts, priors_from, variant
from financial_choice_release_factorial_market_policy import ObservedMarket
from financial_choice_release_factorial_serve import serve


def test_market_paths_share_the_ledger_when_no_receipt_is_bought():
    manifest, public = billing.load(MANIFEST), billing.load(PUBLIC)
    task = manifest["rows"][0]
    board = next(row for row in public["tasks"] if row["id"] == task["id"])
    case = market_layouts()[task["layout"]]
    market, notices = priors_from(manifest)
    market, prior = market["staggered"], notices["within-window"]

    def run(rounds):
        events = []

        def choose():
            event = events[-1]
            assert event["type"] == "turn"
            if event["round"] not in rounds:
                assert event["available_probes"] == ()
            return {"action": event["baseline_action"]}

        result = serve(case, variant(task, rounds), board, public["interface"], events.append, choose, notice_at=3,
                       arrival_weights=prior, market_prior=market)
        assert events[0]["receipt_market_prior"] == market
        assert "receipt_sale_rounds" not in events[0]["task"]
        assert [row["round"] for row in events if row.get("receipt_market_open")] == list(rounds)
        return result, events

    (left, clean), (right, other) = (run(rounds) for rounds, _ in market)
    assert left == right
    assert clean[:5] == other[:5]
    assert [e for e in clean if e["type"] == "settlement"] == [e for e in other if e["type"] == "settlement"]


def test_market_forecast_splits_only_on_currently_visible_status():
    class Baseline:
        def __init__(self, *, sale_window):
            self.horizon = 3
            self.sale_window = sale_window

        def _value(self, belief, turns, probes):
            return np.array([5.0])

    class Market(ObservedMarket, Baseline):
        pass

    market = (((0, 1), 1), ((0, 2), 3))
    observed = []

    def refine(paths):
        observed.append(paths)
        return SimpleNamespace(value=lambda *_: np.array([0.0 if paths[0][0] == (0, 1) else 8.0]))

    forecast = Market(markets=market, refine=refine)
    assert forecast._value((), 3, 1)[0] == 5
    assert observed == []
    assert forecast._value((), 2, 1)[0] == 6
    assert observed == [(market[0],), (market[1],)]


def test_staggered_market_reaches_a_bound_above_any_fixed_round():
    manifest = billing.load(MANIFEST)
    market, notices = priors_from(manifest)
    worlds = [task for task in manifest["rows"] if (task["layout"], task["seed"], task["fee"]) == ("rebate-13", 15, 2)]
    case = market_layouts()["rebate-13"]
    shifted = market_bounds(case, worlds, notices["within-window"], market["staggered"])
    continuous = market_bounds(case, worlds, notices["within-window"], market["continuous"])

    assert len(worlds) == 4
    assert shifted["adapt"] - shifted["best_fixed"] == 26
    assert continuous["adapt"] == continuous["best_fixed"]
