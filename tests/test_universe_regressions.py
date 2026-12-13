"""Offline checks for route-specific limits and the evidence used to score B."""
import math

import pytest

from jq_universe import evaluate
from test_universe_engine import candidate


@pytest.mark.parametrize("regime,rule", [
    ("neutral", "B_MAX_MA200_DISTANCE"),
    ("risk_off", "B_RISK_OFF_MAX_MA200_DISTANCE"),
])
@pytest.mark.parametrize("state", ["above_ma200_near", "ma200_reclaim"])
def test_b_cap_applies_even_below_legacy_overheating_threshold(regime, rule, state):
    row = candidate(market_regime=regime, ma200_state=state, distance_from_ma200=.12)
    result = evaluate(row, {rule: .10})
    assert result["registration_a_status"] == "eligible"
    assert result["registration_b_status"] == "hold"
    assert result["registration_b_price_state"] == "overheated_wait"
    assert "price_condition:overheated_wait" in result["registration_b_price_warnings"]


def test_b_accepts_exact_ma200_limit_despite_float_roundoff():
    row = candidate(ma200_state="above_ma200_extended", above_ma200_extended=True,
                    distance_from_ma200=130 / 100 - 1)
    assert evaluate(row)["registration_b_eligible"] is True
    assert evaluate({**row, "distance_from_ma200": .300001})["registration_b_status"] == "hold"


def test_b_oneoff_review_uses_same_growth_boundary_as_growth_gate():
    row = candidate(peg_warnings=["eps_growth_too_high_oneoff_risk"], accrual_ratio=.02,
                    op_income_yoy_pct=35., forward_op_change=115 / 100 - 1)
    assert evaluate(row)["registration_b_eligible"] is True
    assert evaluate({**row, "forward_op_change": .149999})["registration_b_status"] == "hold"


def _cross_trade(std_shares):
    row = candidate(margin_short=500_000, margin_short_neg=500_000 - std_shares,
                    margin_short_std=std_shares, margin_general_short_pct=100 * (1 - std_shares / 500_000),
                    margin_short_to_volume_20bd=2., margin_std_short_to_volume_20bd=std_shares / 250_000,
                    margin_short_change_20bd_pct=150., margin_std_short_change_20bd_pct=-100. if not std_shares else 10.)
    for key in ("margin_short_neg", "margin_short_std", "margin_general_short_pct",
                "margin_std_short_to_volume_20bd", "margin_std_short_change_20bd_pct"):
        row["margin_metric_states"][key] = "available"
    return row


@pytest.mark.parametrize("shares,eligible,reference", [
    (0, False, False), (10_000, False, True), (50_000, True, False),
])
def test_yutai_uses_standardized_balance_for_b_and_references(shares, eligible, reference):
    result = evaluate(_cross_trade(shares))
    evidence = result["registration_supply_evidence"]
    assert evidence["short_balance"] == shares
    assert evidence["total_short_balance"] == 500_000
    assert result["registration_b_eligible"] is eligible
    assert result["registration_b_reference_candidate"] is reference
    if not shares:
        assert "short_balance_not_positive" in result["registration_b_reference_blockers"]


@pytest.mark.parametrize("key", ["margin_short_std", "margin_std_short_to_volume_20bd"])
def test_yutai_missing_standardized_evidence_never_uses_total(key):
    row = _cross_trade(50_000)
    row["margin_metric_states"][key] = "unavailable"
    result = evaluate(row)
    assert result["registration_b_status"] == "hold"
    assert result["registration_b_components"]["supply"] is None
    assert result["registration_b_reference_candidate"] is False


@pytest.mark.parametrize("neg_shares", [449_999, 500_001])
def test_contradictory_short_breakdown_blocks_only_b(neg_shares):
    row = _cross_trade(50_000)
    row["margin_short_neg"] = neg_shares
    result = evaluate(row)
    assert result["registration_a_eligible"] is True
    assert result["registration_b_status"] == "hold"
    assert result["registration_b_components"]["supply"] is None
    assert "margin_short_breakdown_mismatch" in result["registration_b_reference_blockers"]


def test_reported_breakdown_error_blocks_b_even_if_raw_counts_are_absent():
    row = candidate()
    row["margin_metric_reasons"]["margin_general_short_pct"] = "general_short_exceeds_total"
    result = evaluate(row)
    assert result["registration_b_status"] == "hold"
    assert result["registration_b_reference_candidate"] is False


@pytest.mark.parametrize("regime,ratio,bonus", [
    ("neutral", None, 0.), ("neutral", 0., 0.), ("neutral", .005, .15),
    ("risk_on", .05, 1.5), ("risk_off", .05, 0.), ("risk_off", 0., 0.),
])
def test_b_supply_base_is_independent_of_institutional_bonus(regime, ratio, bonus):
    row = candidate(market_regime=regime, margin_short_to_volume_20bd=.5,
                    margin_short_change_20bd_pct=25., short_report_observed_ratio_sum=ratio)
    assert evaluate(row)["registration_b_components"]["supply"] == pytest.approx(4.25 + bonus)


def test_verified_five_percent_short_sum_holds_a_despite_float_roundoff():
    row = candidate(market_regime="risk_off", short_report_status="complete", short_report_coverage_complete=True,
                    short_report_observed_ratio_sum=math.nextafter(.05, 0.))
    assert "high_institutional_short_risk_off_wait" in evaluate(row)["registration_a_reasons"]
    assert evaluate({**row, "short_report_observed_ratio_sum": .049999})["registration_a_eligible"] is True


@pytest.mark.parametrize("coverage", [
    {"short_report_status": "partial_daily_only"},
    {"short_report_status": None},
    {"short_report_status": "complete"},
    {"short_report_status": "complete", "short_report_coverage_complete": False},
    {"short_report_coverage_complete": False},
])
def test_unverified_institutional_data_neither_adds_bonus_nor_blocks_a(coverage):
    row = candidate(**coverage, short_report_observed_ratio_sum=.06)
    for regime in ("risk_on", "risk_off"):
        result = evaluate({**row, "market_regime": regime})
        assert result["registration_supply_evidence"]["institutional_short_ratio_sum"] is None
        assert result["registration_b_components"]["supply"] == pytest.approx(6.1)
        assert result["registration_a_eligible"] is True
        assert result["registration_b_eligible"] is True
        for route in ("a", "b"):
            warnings = result[f"registration_{route}_warnings"]
            assert "institutional_short_coverage_incomplete" in warnings
            assert not any(w.startswith("high_institutional_short") for w in warnings)


def test_growth_evidence_identifies_revision_and_interim_inputs_actually_scored():
    row = candidate(forecast_op_revision_rate=0., forecast_revision_rate=.2, interim_op_income_yoy_pct=15.)
    evidence = evaluate(row)["registration_growth_a_evidence"]
    assert evidence["revision_basis"] == "forecast_op_revision_rate"
    assert evidence["revision_rate"] == 0.
    assert evidence["interim_op_income_yoy_pct"] == 15.
    fallback = evaluate({**row, "forecast_op_revision_rate": None})["registration_growth_b_evidence"]
    assert fallback["revision_basis"] == "forecast_revision_rate"
    assert fallback["revision_rate"] == .2
    missing = evaluate({**row, "sales_cagr": None})["registration_growth_a_evidence"]
    assert missing["revision_basis"] is missing["revision_rate"] is missing["interim_op_income_yoy_pct"] is None
