"""No credit for absent A inputs and no hidden coupling to optional diagnostics."""
import copy
import math

import pytest

from jq_universe import evaluate
from test_universe_engine import candidate


def _full(**changes):
    row = candidate(pbr=1.5, fcf_yield=.03, vol_annual_20d=.40, atr_14_pct=.037,
                    max_drawdown=-.35, equity_ratio=.45)
    row.update(changes)
    return row


def _history(*flows):
    return [{"currency": "JPY", "operating_cash_flow": 90, "investing_cash_flow": amount - 90}
            for amount in flows]


@pytest.mark.parametrize("missing,bad", [
    ("pbr", 3.), ("fcf_yield", -.02), ("vol_annual_20d", .65), ("atr_14_pct", .062),
    ("max_drawdown", -.60), ("equity_ratio", .20),
])
def test_removing_a_low_observation_cannot_improve_a_or_change_b(missing, bad):
    measured = evaluate(_full(**{missing: bad}))
    incomplete = evaluate(_full(**{missing: None}))
    assert incomplete["registration_a_eligible"] and incomplete["registration_b_eligible"]
    assert incomplete["registration_a_score"] == pytest.approx(measured["registration_a_score"])
    assert incomplete["registration_a_score_previous"] > incomplete["registration_a_score"]
    assert incomplete["registration_b_components"] == measured["registration_b_components"]
    assert incomplete["registration_a_score_missing_inputs"] == [missing]
    points = 4.5 if missing in ("pbr", "fcf_yield") else 2.5
    assert incomplete["registration_a_score_available_max"] == pytest.approx(100 - points)
    assert incomplete["registration_a_score_upper_bound"] == pytest.approx(incomplete["registration_a_score"] + points)


def test_a_optional_inputs_keep_fixed_shares_and_old_scoring_is_comparable():
    row = _full(pbr=None, fcf_yield=.08, vol_annual_20d=.15, atr_14_pct=None,
                max_drawdown=None, equity_ratio=None)
    result = evaluate(row)
    base = .40 * (1 / row["per"] / .12) + .35 * (1 - row["ps_vs_sector"] / 2) + .25 * (1 - row["ps"] / 2)
    assert result["registration_a_components"]["valuation"] == pytest.approx((.70 * base + .15) * 30)
    assert result["registration_a_components"]["defense"] == pytest.approx(2.5)
    assert result["registration_a_score_previous"] == pytest.approx(result["registration_a_score"] + 4.5 + 7.5)
    assert "valuation_pbr_unavailable" in result["registration_a_warnings"]
    assert "defense_inputs_unverified" in result["registration_a_warnings"]
    complete = evaluate(_full())
    assert complete["registration_a_score_previous"] == pytest.approx(complete["registration_a_score"])
    assert complete["registration_a_score_upper_bound"] == pytest.approx(complete["registration_a_score"])
    assert complete["registration_a_score_missing_inputs"] == []


def test_missing_all_optional_components_does_not_create_neutral_points_or_change_eligibility():
    result = evaluate(candidate(), {"A_WEIGHT_VALUATION": 20., "A_WEIGHT_DEFENSE": 20.})
    assert result["registration_a_components"]["defense"] == 0
    assert result["registration_a_score_available_max"] == pytest.approx(74.)
    assert result["registration_a_scoring_fcf_basis"] == "missing"
    assert result["registration_a_scoring_fcf_yield"] is None
    assert "valuation_fcf_unavailable" in result["registration_a_warnings"]
    assert result["registration_a_eligible"] is True
    blocked = evaluate(candidate(ps_vs_sector=None))
    assert blocked["registration_a_status"] == "hold"
    assert blocked["registration_b_eligible"] is True
    for key in ("score", "score_previous", "score_available_max", "score_upper_bound"):
        assert blocked[f"registration_a_{key}"] is None


@pytest.mark.parametrize("latest", [-500, 500])
def test_only_median_of_three_audited_fy_flows_drives_the_a_fcf_score(latest):
    row = _full(market_regime="risk_off", market_cap=1000, fcf_yield=latest / 1000,
                financial_history_audit=_history(latest, 30, 30, 9000))
    before = copy.deepcopy(row)
    result = evaluate(row)
    neutral = evaluate(_full(market_regime="risk_off", fcf_yield=.03))
    single = evaluate(_full(market_regime="risk_off", fcf_yield=latest / 1000))
    assert row == before
    assert result["registration_a_scoring_fcf_yield"] == pytest.approx(.03)
    assert result["registration_a_scoring_fcf_basis"] == "median_3y"
    assert result["registration_a_score"] == pytest.approx(neutral["registration_a_score"])
    assert result["registration_a_score_previous"] == pytest.approx(single["registration_a_score"])
    assert result["registration_b_score"] == neutral["registration_b_score"]
    assert ("negative_fcf_in_risk_off" in result["registration_a_warnings"]) == (latest < 0)


def test_negative_years_are_included_in_median_instead_of_discarded():
    result = evaluate(_full(market_cap=1000, fcf_yield=.09, financial_history_audit=_history(90, -10, -40)))
    assert result["registration_a_scoring_fcf_basis"] == "median_3y"
    assert result["registration_a_scoring_fcf_yield"] == pytest.approx(-.01)
    assert result["registration_a_score"] < result["registration_a_score_previous"]


@pytest.mark.parametrize("changes", [
    {"financial_history_audit": _history(10, 20)},
    {"financial_history_audit": [*_history(10, 20), {"currency": "JPY", "operating_cash_flow": 20}]},
    {"financial_history_audit": [*_history(10, 20), dict(_history(30)[0], currency="USD")]},
    {"financial_history_audit": _history(10, 20, math.nan)},
    {"financial_history_audit": None}, {"annual_comparable": False}, {"market_cap": 0},
])
def test_incomplete_audited_fcf_history_never_uses_a_single_year_for_credit(changes):
    row = _full(market_cap=1000, financial_history_audit=_history(10, 20, 30), fcf_yield=.01)
    row.update(changes)
    result = evaluate(row)
    assert result["registration_a_scoring_fcf_basis"] == "missing"
    assert result["registration_a_scoring_fcf_yield"] is None
    assert "valuation_fcf_unavailable" in result["registration_a_warnings"]
    assert result["registration_a_score_missing_inputs"] == ["fcf_yield"]
    assert result["registration_a_score_available_max"] == 95.5
    assert result["registration_a_score_upper_bound"] == pytest.approx(result["registration_a_score"] + 4.5)
    assert result["registration_a_score"] < result["registration_a_score_previous"]


def test_losing_a_prior_year_cannot_promote_a_latest_fcf_spike():
    row = _full(market_cap=1000, financial_history_audit=_history(100, 10, -40), fcf_yield=.10)
    full = evaluate(row)
    row["financial_history_audit"][2]["investing_cash_flow"] = None
    partial = evaluate(row)
    assert full["registration_a_scoring_fcf_basis"] == "median_3y"
    assert partial["registration_a_scoring_fcf_basis"] == "missing"
    assert partial["registration_a_score"] < full["registration_a_score"]
    assert partial["registration_a_score_previous"] == full["registration_a_score_previous"]
    assert partial["registration_b_score"] == full["registration_b_score"]
    assert full["registration_overlap"] and partial["registration_overlap"]
    row.pop("financial_history_audit")
    legacy = evaluate(row)
    assert legacy["registration_a_scoring_fcf_basis"] == "latest"
    assert legacy["registration_a_scoring_fcf_yield"] == .10
    assert "valuation_fcf_latest_only" in legacy["registration_a_warnings"]
    assert legacy["registration_a_score"] == pytest.approx(legacy["registration_a_score_previous"])


def test_missing_history_does_not_hide_latest_negative_fcf_warning():
    result = evaluate(_full(market_regime="risk_off", financial_history_audit=[], fcf_yield=-.05))
    assert result["registration_a_scoring_fcf_basis"] == "missing"
    assert "negative_fcf_in_risk_off" in result["registration_a_warnings"]
    assert result["registration_a_eligible"] is True


def test_dividends_dcf_and_sector_name_do_not_affect_identical_a_b_registration_inputs():
    original = _full(S33="5250", sector="情報・通信業", dividend_status="無配", dividend_profile="none")
    changed = {**original, "S33": "3050", "sector": "食料品", "dividend_status": "増配", "dividend_profile": "increasing",
               "forward_dividend_yield": .08, "ddm_price": 4500., "ddm_status": "ok",
               "reverse_dcf_status": "ok", "reverse_dcf_implied_growth": .35}
    assert evaluate(original) == evaluate(changed)


def test_floating_point_gap_of_exactly_30_points_is_not_special_profit():
    row = _full(forward_np_change=.40, forward_op_change=.10, forecast_net_income=120, forecast_operating_income=100)
    boundary = evaluate(row)
    assert boundary["registration_forecast_special_profit_distorted"] is False
    assert boundary["registration_b_eligible"] is True
    above = evaluate({**row, "forward_np_change": .400001})
    assert above["registration_forecast_special_profit_distorted"] is True
    assert above["registration_b_status"] == "excluded"


@pytest.mark.parametrize("np_change", [-.30, math.nextafter(-.30, 0.), -.31])
def test_severe_decline_cannot_use_operating_profit_to_pass_either_route(np_change):
    row = _full(forward_np_change=np_change, forward_op_change=.20)
    result = evaluate(row)
    for route in ("a", "b"):
        assert result[f"registration_{route}_status"] == "excluded"
        assert result[f"registration_growth_{route}_state"] == "contradicted"
    assert result["registration_b_reference_candidate"] is False
    assert evaluate({**row, "forward_np_change": -.299999})["registration_overlap"] is True
