"""Offline dividend scenarios from the same annual evidence as the screener."""
import copy
import datetime as dt

import pandas as pd
import pytest

import JQuamtsScreeningBot as bot
import jq_dividend_model as ddm
from test_recommendation_score import action_frame, annual_raw, statements_and_history


def stock(dps=(60., 60., 60.), **changes):
    history = [
        {"currency": "JPY", "dps_adjusted": d, "dps_basis_status": "verified",
         "dividend_per_share": d, "dividend_total": d * 1e6, "net_income": 150e6}
        for d in dps
    ]
    return {"instrument_type": "stock", "model_scope": "nonfinancial", "price": 1000.,
            "annual_comparable": True, "annual_stale": False, "financial_history_audit": history,
            "financial_asof": "2026-03-31", "price_asof_date": "2026-06-30",
            "information_cutoff": "2026-06-30T19:00:00+09:00", **changes}


def guidance(forecast):
    return dict(guidance_status="valid", guidance_target="2027-03-31",
                forward_guidance_disclosed="2026-06-30T10:00:00Z",
                forward_dividend_yield_basis="verified_event_free",
                forecast_dividend_per_share=forecast)


def diagnose(row, **changes):
    assumptions = {"equity_cost": .08, "terminal_growth": .01, "years": 5, **changes}
    before = copy.deepcopy(row)
    result = ddm.diagnose(row, **assumptions)
    assert row == before
    assert set(result) == set(ddm.COLUMNS)
    if result["ddm_status"] != "ok":
        assert result["ddm_price"] is None
    return result


def present_value(path, rate, terminal):
    flows = sum(payment / (1 + rate) ** year for year, payment in enumerate(path, 1))
    return flows + path[-1] * (1 + terminal) / (rate - terminal) / (1 + rate) ** len(path)


@pytest.mark.parametrize("scope", ["financial", "nonfinancial"])
@pytest.mark.parametrize("years", [1, 5, 30])
def test_stable_zero_growth_is_a_perpetuity_for_financials_too(scope, years):
    result = diagnose(stock((60, 60, 55), model_scope=scope, **guidance(70)), years=years)
    assert result["dividend_profile"] == "stable"
    assert result["ddm_method"] == "zero_growth"
    assert result["ddm_price"] == pytest.approx(60 / .08)
    assert result["ddm_growth"] == result["ddm_terminal_growth"] == 0.
    assert result["ddm_dividends"] == [60.] * years


@pytest.mark.parametrize("history,forecast,expected", [
    ((60, 50, 40), {}, .05),
    ((60, 51, 50), {}, .02),
    ((51, 50, 45), {}, .02),
    ((60, 50, 40), guidance(60.6), .01),
    ((60, 50, 40), guidance(60.), 0.),
])
def test_two_stage_uses_the_lowest_observed_and_permitted_growth(history, forecast, expected):
    result = diagnose(stock(history, **forecast), terminal_growth=.025)
    path = [history[0] * (1 + expected) ** year for year in range(1, 6)]
    terminal = min(.025, expected)
    assert result["dividend_profile"] == "increasing" and result["ddm_method"] == "two_stage"
    assert result["ddm_growth"] == pytest.approx(expected)
    assert result["ddm_terminal_growth"] == pytest.approx(terminal)
    assert result["ddm_dividends"] == pytest.approx(path)
    assert result["ddm_price"] == pytest.approx(present_value(path, .08, terminal))


@pytest.mark.parametrize("forecast", [0., 30.])
def test_confirmed_dividend_cut_blocks_automatic_extrapolation(forecast):
    result = diagnose(stock(**guidance(forecast)))
    assert result["ddm_status"] == "forecast_cut"
    assert result["ddm_forecast_dps"] == forecast


@pytest.mark.parametrize("change", [
    {"forward_guidance_disclosed": "2026-06-30T19:00:01+09:00"},
    {"forward_guidance_disclosed": None}, {"guidance_target": "2026-03-31"},
    {"forward_dividend_yield_basis": "corporate_action_or_basis_unverified"},
    {"guidance_status": "ambiguous"},
])
def test_unverified_forecast_cannot_change_the_history_based_scenario(change):
    record = stock((60, 50, 40), **guidance(0.))
    record.update(change)
    assert diagnose(record) == diagnose(stock((60, 50, 40)))


def test_corporate_action_needs_separate_dps_verification():
    rows = [annual_raw(2026, dps=68), annual_raw(2025, dps=63), annual_raw(2024, dps=120)]
    _, history = statements_and_history(rows)
    frame = action_frame()
    frame.loc[pd.Timestamp("2024-03-29"), ["AdjFactor", "ExRT"]] = [.5, "1"]
    asof = dt.date(2026, 6, 30)
    bot.adjust_financial_shares(history, frame, asof, bot.Config(), "9999")
    blocked = diagnose(stock(financial_history_audit=bot.clean(history)))
    assert blocked["ddm_status"] == "unverified_dps"
    assert blocked["dividend_profile"] == "unknown"

    override = {"source": "synthetic", "asof": str(asof), "dps_factor_to_asof": .5}
    cfg = bot.Config(per_share_basis_overrides={"9999": {"2024-03-31": override}})
    bot.adjust_financial_shares(history, frame, asof, cfg, "9999")
    result = diagnose(stock(financial_history_audit=bot.clean(history)))
    assert result["dividend_profile"] == "increasing"
    assert result["ddm_latest_dps"] == 68
    assert result["ddm_growth"] == pytest.approx(.05)


@pytest.mark.parametrize("change,reason", [
    ({"dividend_total": None}, "missing_payout"), ({"net_income": None}, "missing_payout"),
    ({"net_income": 0}, "unsustainable_payout"), ({"net_income": -1e6}, "unsustainable_payout"),
    ({"dividend_total": 151e6}, "unsustainable_payout"), ({"currency": "USD"}, "currency_unverified"),
    ({"dps_basis_status": "per_share_basis_unverified"}, "unverified_dps"),
    ({"dps_adjusted": None}, "unverified_dps"), ({"dps_adjusted": 0.}, "unverified_dps"),
])
def test_a_problem_in_an_earlier_period_cannot_be_skipped(change, reason):
    record = stock()
    record["financial_history_audit"][1].update(change)
    assert diagnose(record)["ddm_status"] == reason


@pytest.mark.parametrize("change,reason", [
    ({"instrument_type": "non_stock"}, "out_of_scope"),
    ({"price": 0}, "missing_price"), ({"price": float("inf")}, "missing_price"),
    ({"annual_stale": True}, "stale_financials"),
    ({"annual_stale": None}, "stale_financials"),
    ({"common_issues": ["financial_collection_stale"]}, "stale_financials"),
    ({"annual_comparable": False}, "incomparable_history"),
    ({"financial_history_audit": []}, "incomparable_history"),
    ({"financial_history_audit": [None]}, "invalid_inputs"),
])
def test_unavailable_inputs_keep_their_reason(change, reason):
    assert diagnose(stock(**change))["ddm_status"] == reason


@pytest.mark.parametrize("dps", [(45, 60, 60), (60, 0, 0), (55, 50, 60)])
def test_cuts_and_intermittent_payments_are_not_stable(dps):
    result = diagnose(stock(dps))
    assert result["ddm_status"] == "variable_dividend"
    assert result["dividend_profile"] == "variable"


def test_no_dividend_is_distinct_from_missing_even_without_a_split_factor():
    row = stock(annual_comparable=None, financial_history_audit=[{"dividend_per_share": 0.}])
    result = diagnose(row)
    assert result["dividend_profile"] == "none" and result["ddm_status"] == "no_dividend"
    row["financial_history_audit"][0]["dividend_per_share"] = None
    assert diagnose(row)["dividend_profile"] == "unknown"


@pytest.mark.parametrize("history,profile", [([], "unknown"), ([{"dividend_per_share": 0}], "none")])
def test_explicit_path_can_include_a_first_or_resumed_dividend(history, profile):
    row = stock(financial_history_audit=history, annual_comparable=None)
    path = [0., 0., 10., 12.]
    result = diagnose(row, years=4, dividends=path)
    assert result["dividend_profile"] == profile
    assert result["ddm_method"] == "explicit" and result["ddm_first_dps"] == 0.
    assert result["ddm_price"] == pytest.approx(present_value(path, .08, .01))
    path[0] = 123.
    assert result["ddm_dividends"][0] == 0.


@pytest.mark.parametrize("options", [
    {"years": True}, {"years": 0}, {"years": 31}, {"terminal_growth": .08},
    {"equity_cost": 0.}, {"equity_cost": float("nan")}, {"terminal_growth": -1},
    {"equity_cost": .07 - .01, "terminal_growth": .06},
    *[{"dividends": value} for value in ([], [0, 1], [0, 1, 2, 3, 0], [1, 2, -1, 4, 5],
                                         [1, 2, 3, 4, True], [1, 2, 3, 4, float("inf")], [1.e308] * 5)],
])
def test_invalid_inputs_do_not_produce_a_finite_looking_estimate(options):
    assert diagnose(stock(), **options)["ddm_status"] == "invalid_inputs"
