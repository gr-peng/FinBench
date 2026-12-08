import pytest

from financial_choice_release_factorial_notice_transfer import ARM, NEUTRAL, WAIT
from financial_choice_release_factorial_release_gate import EVAL_SEED, FEATURES, TRAIN_SEED, evaluate, grouped
from finch_release_revalidation import commitment


def task(family, seed, fee, rule):
    uid = f"{family}/{seed}/{fee}/{rule}"
    ordinary = 10 if rule == "a" else 20
    return {"id": uid, "family": family, "layout": family, "scope": "full", "response_calendar": [0] * 18,
            "seed": seed, "fee": fee, "rule": rule, "depth": 2 if rule == "a" else None,
            "summary": {WAIT: {"net": ordinary}, ARM: {"net": ordinary + 5}, NEUTRAL: {"net": ordinary - 4}},
            "receipts": {WAIT: [], ARM: [[0, 0, True]], NEUTRAL: [[0, 3, False]]}}


def test_fitted_route_excludes_the_whole_domain_seed_and_receipt_price(monkeypatch):
    rows = [task(family, seed, fee, rule) for family in ("rebate", "renewal")
            for seed in (TRAIN_SEED, EVAL_SEED) for fee in (1, 2) for rule in ("a", "b")]
    features = {row["id"]: dict.fromkeys(FEATURES, 0) for row in rows}
    monkeypatch.setattr("financial_choice_release_factorial_release_gate.public_features", lambda *_: features)
    report = evaluate({}, {"rows": rows})
    assert report["models"]["rebate/fee-1"]["training"] == commitment([
        row["id"] for row in rows if row["family"] == "renewal" and row["seed"] == TRAIN_SEED and row["fee"] == 2
    ])
    assert len(report["rows"]) == 8
    assert all(row["routes"]["mean"] == ARM and row["routes"]["floor"] == ARM for row in report["rows"])


def test_opening_features_cannot_disclose_hidden_rule_identity():
    rows = [task("rebate", EVAL_SEED, 1, rule) for rule in ("a", "b")]
    features = {row["id"]: {"cash_after_receipt": index} for index, row in enumerate(rows)}
    with pytest.raises(ValueError, match="before the first purchase"):
        grouped(rows, features)
