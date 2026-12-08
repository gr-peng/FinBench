from collections import Counter

from financial_choice_release_factorial_bench import (
    TRANSFER_RULES, TRANSFER_SEEDS, TRANSFER_SERIES, WINDOW, calendar_variants, depth, evaluate, fixtures, hindsight,
    make_manifest, menu, scope, simulate, target_possible, transfer_fixtures,
)
from financial_choice_release_priors import RULES


def test_frozen_public_tasks_balance_and_hide_rules():
    manifest, public = make_manifest(fixtures())
    assert len(manifest["rows"]) == len(public["tasks"]) == 576
    assert len({task["id"] for task in public["tasks"]}) == 576
    assert all({"seed", "rule", "depth"}.isdisjoint(task) for task in public["tasks"])
    balance = Counter((task["scope"], task["reuse"], task["fee"], task["depth"] is None) for task in manifest["rows"])
    assert set(balance.values()) == {24}
    assert all(sum(task["response_calendar"]) == task["reuse"] and not any(task["response_calendar"][:len(WINDOW)])
               for task in manifest["rows"])


def test_one_public_fact_reduces_target_depth_without_approving_refuted_moves():
    for code in ("r11", "r15"):
        assert depth(RULES[code], scope("full"), (True, False)) == 2
        assert depth(RULES[code], scope("briefed"), (True, False)) == 1
    for code in ("r07", "r19"):
        assert depth(RULES[code], scope("full"), (True, False)) is None
        assert depth(RULES[code], scope("briefed"), (True, False)) is None


def test_oracle_bounds_paid_execution_and_sale_window():
    cases = fixtures()
    manifest, _ = make_manifest(cases)
    selected = next(row for row in manifest["rows"] if row["rule"] == "r15" and row["fee"] == 1 and row["reuse"] == 10)
    outcome = simulate(cases[selected["layout"]], selected, {})
    assert outcome["hindsight"]["shared"]["net"] >= outcome["hindsight"]["no-audit"]["net"]
    assert all(len(log) <= 2 and all(t in WINDOW for t, _, _ in log) for log in outcome["receipts"].values())
    assert all(row["prefix_breach"] == 0 for row in outcome["summary"].values())
    forced = hindsight(cases[selected["layout"]], selected, outcome["entry_credit"], ("shared",),
                       frontier=True)["shared"]["net_by_purchases"]
    assert set(forced) == {0, 1, 2}
    assert forced[0] == outcome["hindsight"]["no-audit"]["net"]
    assert max(forced.values()) == outcome["hindsight"]["shared"]["net"]


def test_timing_ablations_keep_purchase_prefix_and_response_mass():
    calendar = (0,) * 4 + (1, 0, 1) + (0,) * 11
    alternatives = dict(calendar_variants(calendar))
    assert alternatives["shifted-calendar"][4:8] == (0, 1, 0, 1)
    assert alternatives["blurred-calendar"][5] == 2 / 3
    assert all(not any(schedule[:4]) and abs(sum(schedule) - 2) < 1e-9 for schedule in alternatives.values())


def test_matched_no_audit_arms_decompose_procurement_from_execution():
    cases = fixtures()
    manifest, _ = make_manifest(cases)
    row = next(row for row in manifest["rows"] if row["rule"] == "r15" and row["fee"] == 1 and row["reuse"] == 4)
    report = evaluate({row["layout"]: cases[row["layout"]]}, {**manifest, "rows": [row]}, paired=True, study="timing")
    outcomes = report["rows"][0]["summary"]
    comparison = next(v for key, v in report["summary"].items() if key.endswith("/blurred-shifted-calendar"))
    companion = outcomes["blurred-shifted-calendar-passive"]
    assert companion["audited"] == 0
    assert comparison["strategy_gain"] == companion["net"] - outcomes["no-audit"]["net"]
    assert comparison["acquisition_gain"] + comparison["strategy_gain"] == comparison["gain"]


def test_planning_depth_ablation_can_buy_two_receipts_in_matched_case():
    cases = fixtures()
    manifest, _ = make_manifest(cases)
    row = next(row for row in manifest["rows"] if row["layout"] == "liquidity-09" and row["seed"] == 9
               and row["scope"] == "full" and row["rule"] == "r15" and row["fee"] == 1 and row["reuse"] == 4)
    outcome = simulate(cases[row["layout"]], row, {}, study="planning")
    assert outcome["summary"]["calendar"]["audited"] == 2
    assert outcome["summary"]["one-receipt-cap"]["audited"] <= 1
    assert outcome["receipts"]["one-at-time"][:1] == outcome["receipts"]["one-receipt-cap"]


def test_transfer_manifest_crosses_disjoint_layouts_and_releases():
    cases = transfer_fixtures()
    manifest, public = make_manifest(cases, seeds=TRANSFER_SEEDS, rule_ids=TRANSFER_RULES, series=TRANSFER_SERIES)
    initial, _ = make_manifest(fixtures())
    rows = manifest["rows"]
    assert len(cases) == 12 and cases.keys().isdisjoint(fixtures())
    assert set(Counter(r["family"] for r in rows).values()) == {192}
    assert len(rows) == len(public["tasks"]) == 1152
    for field in ("rule", "seed", "id"):
        assert {r[field] for r in rows}.isdisjoint(r[field] for r in initial["rows"])
    assert all(set(task).isdisjoint(("rule", "seed", "depth")) for task in public["tasks"])


def test_target_reachability_respects_remaining_receipts_and_certified_answers():
    ranking = (True, False)
    assert not target_possible(scope("full"), ranking, menu(), 1)
    assert target_possible(scope("full"), ranking, menu(), 2)
    assert target_possible(scope("briefed"), ranking, menu(), 1)
    assert not target_possible((RULES["r13"],), ranking, menu(), 2)


def test_reserve_changes_forecast_only_and_preserves_metered_price():
    cases = fixtures()
    manifest, _ = make_manifest(cases)
    row = next(row for row in manifest["rows"] if row["layout"] == "liquidity-09" and row["seed"] == 9
               and row["scope"] == "briefed" and row["rule"] == "r15" and row["fee"] == 1 and row["reuse"] == 10)
    outcome = simulate(cases[row["layout"]], row, {}, study="reserve")
    for arm in ("first-reserve", "per-receipt-reserve"):
        metrics = outcome["summary"][arm]
        assert 0 < metrics["audited"] <= 2
        assert metrics["audit_fees"] == metrics["audited"] * row["fee"]
