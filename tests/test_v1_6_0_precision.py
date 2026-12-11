"""Offline regression tests covering v1.6.0 risk-off & precision upgrades."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

import JQuamtsScreeningBot as bot
import backtest_ic as backtest
import jq_universe
import jq_universe_report
from test_universe_engine import candidate


def test_market_regime_prevents_ma200_chattering_and_detects_early_selloff():
    sessions = pd.bdate_range("2025-01-06", periods=220)
    # 1) Chattering case: TOPIX slightly above MA200 (+1%) while 25d slope is steeply negative (-4%)
    closes = [3900.0] * 170 + [4100.0] * 25 + [3820.0] * 24 + [3960.0]
    rows = [{"Date": str(d.date()), "C": c} for d, c in zip(sessions, closes)]
    rg = bot.market_regime(rows, sessions, sessions[-1].date())
    assert rg["regime_d200"] > 0
    assert rg["regime_slope25"] <= -0.025
    assert rg["market_regime"] == "risk_off"

    # 2) Early selloff from highs: still > +2% above MA200, but broke below MA50 with -8% 21d drop
    closes_early = [3000.0] * 150 + [3800.0] * 48 + [3800.0 - i * 18.0 for i in range(22)]
    rows_early = [{"Date": str(d.date()), "C": c} for d, c in zip(sessions, closes_early)]
    rg_early = bot.market_regime(rows_early, sessions, sessions[-1].date())
    assert rg_early["regime_d200"] > 0.02
    assert rg_early["regime_d50"] < 0
    assert rg_early["return_topix_21d"] <= -0.06
    assert rg_early["market_regime"] == "risk_off"

    # 3) Clean uptrend stays risk_on
    closes_up = [3000.0 + i * 3.0 for i in range(220)]
    rows_up = [{"Date": str(d.date()), "C": c} for d, c in zip(sessions, closes_up)]
    rg_up = bot.market_regime(rows_up, sessions, sessions[-1].date())
    assert rg_up["market_regime"] == "risk_on"


def test_forecast_special_profit_distortion_uses_core_op_and_actual_per():
    # 7239-style one-off special profit: FNP 30.9B vs FOP 14.1B (ratio 2.19), fwdPER 2.60 vs actPER 8.63
    distorted = candidate(
        per=8.63, per_actual=8.63, per_forward=2.60, per_selected_basis="actual",
        forecast_net_income=30_900_000_000, forecast_operating_income=14_100_000_000,
        forward_np_change=2.324, forward_op_change=0.215,
        forecast_revision_rate=2.593, forecast_op_revision_rate=None,
    )
    res = jq_universe.evaluate(distorted)
    assert res["registration_forecast_special_profit_distorted"] is True
    assert res["registration_eval_per"] == pytest.approx(8.63)
    assert res["registration_eval_per_basis"] == "actual"
    assert res["registration_growth_a_evidence"]["forward_growth_basis"] == "forward_op_change_special_profit_adjusted"
    assert res["registration_growth_a_evidence"]["values"]["forward_np_change"] == pytest.approx(0.215)
    assert "forecast_special_profit_distortion" in res["registration_a_warnings"]

    # Steady equity-method firm (actual PER ~= forward PER, FNP/FOP = 1.6) must NOT be falsely flagged
    steady = candidate(
        per=10.8, per_actual=10.7, per_forward=10.8, per_selected_basis="forecast",
        forecast_net_income=16_000_000_000, forecast_operating_income=10_000_000_000,
        forward_np_change=0.10, forward_op_change=0.09,
    )
    res_steady = jq_universe.evaluate(steady)
    assert res_steady["registration_forecast_special_profit_distorted"] is False
    assert res_steady["registration_eval_per"] == pytest.approx(10.8)


def test_risk_off_guards_hold_route_b_high_per_overextended_and_suppress_inst_short_bonus():
    # High-PER, extended B stock (3397-style) passes in neutral, but is HELD in risk_off
    base = candidate(
        ma200_state="above_ma200_extended", above_ma200_extended=True, distance_from_ma200=0.22,
        per=199.0, per_actual=199.0, per_forward=65.7,
        short_report_observed_ratio_sum=0.057,
    )
    res_neutral = jq_universe.evaluate({**base, "market_regime": "neutral"})
    assert res_neutral["registration_b_status"] == "eligible"

    res_off = jq_universe.evaluate({**base, "market_regime": "risk_off"})
    assert res_off["registration_b_status"] == "hold"
    assert "b_high_valuation_risk_off_wait" in res_off["registration_b_reasons"]
    assert "price_condition:overheated_wait" in res_off["registration_b_reasons"]
    assert "high_institutional_short_in_risk_off" in res_off["registration_b_warnings"]
    # Institutional short no longer boosts B supply score during risk_off
    assert res_off["registration_b_components"]["supply"] < res_neutral["registration_b_components"]["supply"]


def test_risk_off_guards_for_route_a_inst_short_sector_ps_sma50_exit_and_neg_fcf():
    # High institutional short (>=5%) held in risk_off, warned in risk_on
    shorted = candidate(short_report_observed_ratio_sum=0.06)
    res_on = jq_universe.evaluate({**shorted, "market_regime": "risk_on"})
    assert res_on["registration_a_status"] == "eligible"
    assert "high_institutional_short_observed" in res_on["registration_a_warnings"]
    res_off = jq_universe.evaluate({**shorted, "market_regime": "risk_off"})
    assert res_off["registration_a_status"] == "hold"
    assert "high_institutional_short_risk_off_wait" in res_off["registration_a_reasons"]

    # Sector-rich PS (>2.5x) or high PER (>20x) held in risk_off
    rich = candidate(market_regime="risk_off", ps_vs_sector=2.80)
    res_rich = jq_universe.evaluate(rich)
    assert res_rich["registration_a_status"] == "hold"
    assert "sector_valuation_rich_risk_off_wait" in res_rich["registration_a_reasons"]

    high_per = candidate(market_regime="risk_off", per=25.0, per_forward=25.0)
    res_hiper = jq_universe.evaluate(high_per)
    assert res_hiper["registration_a_status"] == "hold"
    assert "a_high_valuation_risk_off_wait" in res_hiper["registration_a_reasons"]

    # External bot 2-day SMA50 EXIT held during risk_off (prevents 2782-style drawdowns)
    exiting = candidate(market_regime="risk_off", sma50_exit_2d=True)
    res_exit = jq_universe.evaluate(exiting)
    assert res_exit["registration_a_status"] == "hold"
    assert res_exit["registration_b_status"] == "hold"
    assert "sma50_exit_2d_risk_off_wait" in res_exit["registration_a_reasons"]

    # Negative FCF gets explicit warning in risk_off (without hard excluding capex-heavy firms)
    neg_fcf = candidate(market_regime="risk_off", fcf_yield=-0.05)
    res_fcf = jq_universe.evaluate(neg_fcf)
    assert res_fcf["registration_a_status"] == "eligible"
    assert "negative_fcf_in_risk_off" in res_fcf["registration_a_warnings"]


def test_report_renders_v1_6_0_japanese_labels_and_yutai_std_short_note():
    row = candidate(
        code="3197", market_regime="risk_off", fcf_yield=-0.03,
        margin_short_to_volume_20bd=1.18, margin_std_short_to_volume_20bd=0.21,
        margin_general_short_pct=82.3, margin_short_change_20bd_pct=235.9,
        margin_std_short_change_20bd_pct=11.2,
    )
    row["margin_metric_states"].update({
        "margin_std_short_to_volume_20bd": "available",
        "margin_general_short_pct": "available",
        "margin_std_short_change_20bd_pct": "available",
    })
    evaluated = {**row, **jq_universe.evaluate(row)}
    meta = {"run_id": "r_160", "run_status": "complete", "price_asof_date": "2026-12-08",
            "information_cutoff": "2026-12-08T21:00:00+09:00",
            "registration_logic_version": jq_universe.UNIVERSE_LOGIC_VERSION,
            "legacy_logic_version": bot.LOGIC_VERSION}
    md = jq_universe_report.markdown_report([evaluated], meta, top=10)
    assert "フリーキャッシュフロー赤字" in md
    assert "（制度売 0.21）" in md


def test_backtest_ic_shared_price_cache_avoids_redundant_loads(tmp_path, monkeypatch):
    store = bot.Store(tmp_path / "cache")
    days = pd.bdate_range("2026-08-01", periods=30)
    calendar = [{"Date": str(d.date()), "HolDiv": "1"} for d in days]
    prices = [{"Date": str(d.date()), "Code": "12340", "O": 100.0 + i, "H": 100.0 + i,
               "L": 100.0 + i, "C": 100.0 + i, "Vo": 10000, "Va": 1_000_000.0,
               "AdjFactor": 1.0, "ExRT": "0"} for i, d in enumerate(days)]
    snap = {"schema": bot.CACHE_SCHEMA, "snapshot_id": "bt_cache", "price_asof_date": str(days[-1].date()),
            "globals": {"calendar": store.put({"status": "complete", "rows": calendar})},
            "symbols": {"1234": {"prices": store.put({"status": "complete", "rows": prices})}}}
    store.save_snapshot(snap, promote=True)
    m1, m2 = tmp_path / "s1.csv", tmp_path / "s2.csv"
    pd.DataFrame([{"code": "1234", "price_asof_date": str(days[10].date()), "registration_a_score": 80.0, "registration_a_eligible": True}]).to_csv(m1, index=False)
    pd.DataFrame([{"code": "1234", "price_asof_date": str(days[11].date()), "registration_a_score": 81.0, "registration_a_eligible": True}]).to_csv(m2, index=False)

    load_calls = 0
    orig = backtest._load_standard_prices
    def counted(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig(*args, **kwargs)
    monkeypatch.setattr(backtest, "_load_standard_prices", counted)

    cache = {}
    backtest.run_single_snapshot(m1, None, [5], ["registration_a_score"], "registration", price_store=store, price_snapshot=snap, price_cache=cache)
    backtest.run_single_snapshot(m2, None, [5], ["registration_a_score"], "registration", price_store=store, price_snapshot=snap, price_cache=cache)
    assert load_calls == 1
