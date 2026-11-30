"""Offline regression tests covering all v1.5.0 alpha, bugfix, and operational upgrades."""
from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

import JQuamtsScreeningBot as bot
import backtest_ic as backtest
import generate_detailed_report as detail_report
import jq_margin
import jq_margin_workflow
import jq_screening_workflow
import jq_universe
from test_recommendation_score import action_frame, annual_raw, interim, statements_and_history
from test_universe_engine import candidate


def test_2q_only_revision_does_not_destroy_full_year_forecast_revision_rate():
    """Regression for 6101-style 2Q-only EarnForecastRevision leaving FNP blank."""
    fy = {**annual_raw(2026), "OP": 20000, "NP": 15000,
          "NxFSales": 150000, "NxFOP": 25000, "NxFNp": 17000, "NxFEPS": 370.0,
          "NxtFYSt": "2026-04-01", "NxtFYEn": "2027-03-31"}
    q1 = interim(2026, 1, "2026-07-30", "q1", FSales=150000, FOP=25000, FNP=17000, FEPS=370.0)
    rev_2q_only = {
        "Code": "99990", "DiscDate": "2026-10-20", "DiscTime": "13:00:00", "DiscNo": "rev2q",
        "DocType": "EarnForecastRevision", "CurPerType": "2Q", "CurPerSt": "2026-04-01",
        "CurPerEn": "2026-09-30", "CurFYSt": "2026-04-01", "CurFYEn": "2027-03-31",
        "FSales2Q": "81200", "FOP2Q": "25200", "FNP2Q": "12300", "FEPS2Q": "268.13",
        "FDivAnn": "110.0",
    }
    q2 = interim(2026, 2, "2026-11-12", "q2", FSales=180000, FOP=32000, FNP=22500, FEPS=492.66)

    # At 2026-10-25 (after 2Q-only revision, before 2Q statement): full-year guidance remains valid!
    stmts_mid, hist_mid = statements_and_history([fy, q1, rev_2q_only])
    g_mid = bot.guidance(stmts_mid, hist_mid)
    assert g_mid["guidance_status"] == "valid"
    assert g_mid["forecast_net_income"] == 17000
    assert g_mid["forecast_operating_income"] == 25000

    # At 2026-11-15 (after 2Q statement): revision rate compares 22500 vs 17000 (+32.4%) and OP 32000 vs 25000 (+28%)
    stmts, hist = statements_and_history([fy, q1, rev_2q_only, q2])
    g = bot.guidance(stmts, hist)
    assert g["guidance_status"] == "valid"
    assert g["forecast_net_income"] == 22500
    assert g["forecast_operating_income"] == 32000
    assert g["forecast_sales"] == 180000
    assert g["forecast_revision_rate"] == pytest.approx(22500 / 17000 - 1)
    assert g["forecast_op_revision_rate"] == pytest.approx(32000 / 25000 - 1)
    assert g["forward_op_change"] == pytest.approx(32000 / 20000 - 1)


def test_q6_uses_treasury_excluded_net_shares_non_increasing():
    rows = [
        {**annual_raw(2026, shares=100_000_000), "TrShFY": 10_000_000},
        {**annual_raw(2025, shares=100_000_000), "TrShFY": 5_000_000},
    ]
    _, history = statements_and_history(rows)
    bot.adjust_financial_shares(history, action_frame(), dt.date(2026, 6, 30), bot.Config(), "9999")
    assert history[0]["net_shares_adjusted"] == 90_000_000
    assert history[1]["net_shares_adjusted"] == 95_000_000
    sq = bot.summary_quality(history)
    assert sq["Q6"] is True
    assert sq["share_count_strictly_decreased"] is True

    # Flat net shares (no dilution) still passes Q6, strict decrease is False
    rows[0]["TrShFY"] = 5_000_000
    _, history_flat = statements_and_history(rows)
    bot.adjust_financial_shares(history_flat, action_frame(), dt.date(2026, 6, 30), bot.Config(), "9999")
    sq_flat = bot.summary_quality(history_flat)
    assert sq_flat["Q6"] is True
    assert sq_flat["share_count_strictly_decreased"] is False

    # Net dilution fails Q6
    rows[0]["TrShFY"] = 0
    _, history_dil = statements_and_history(rows)
    bot.adjust_financial_shares(history_dil, action_frame(), dt.date(2026, 6, 30), bot.Config(), "9999")
    assert bot.summary_quality(history_dil)["Q6"] is False


def test_earnings_quality_two_tier_caution_vs_watch():
    # Mild bridge outlier (NP/OdP = 0.96) WITH strong cash backing -> caution (allowed with warning)
    mild = [{**annual_raw(2026), "OdP": 100, "NP": 96, "CFO": 120, "TA": 1000}]
    _, h_mild = statements_and_history(mild)
    eq_mild = bot.earnings_quality(h_mild, 5000)
    assert eq_mild["earnings_quality_flag"] == "caution"
    res_mild = jq_universe.evaluate(candidate(earnings_quality_flag="caution"))
    assert res_mild["registration_a_status"] == "eligible"
    assert "earnings_quality_mild_caution" in res_mild["registration_a_warnings"]

    # Extreme bridge outlier (NP/OdP = 1.40) or high accrual -> watch (still hard hold)
    extreme = [{**annual_raw(2026), "OdP": 100, "NP": 140, "CFO": 150, "TA": 1000}]
    _, h_ext = statements_and_history(extreme)
    assert bot.earnings_quality(h_ext, 5000)["earnings_quality_flag"] == "watch"
    res_watch = jq_universe.evaluate(candidate(earnings_quality_flag="watch"))
    assert res_watch["registration_a_status"] == "hold"


def test_high_margin_ps_relief_and_risk_off_volatility_guard_on_route_a():
    # High-margin profitable firm (OPM 22%, PS 3.2, FwdPER 16) is rescued on route A
    hm = candidate(ps=3.2, per=20., per_forward=16., operating_margin=0.22, pbr=1.5, fcf_yield=0.06)
    res = jq_universe.evaluate(hm)
    assert res["registration_a_status"] == "eligible"
    assert "high_margin_ps_relief_applied" in res["registration_a_warnings"]

    # Low-margin firm with PS 3.2 is still excluded on route A
    lm = candidate(ps=3.2, per=20., per_forward=16., operating_margin=0.05)
    assert jq_universe.evaluate(lm)["registration_a_status"] == "excluded"

    # Risk-off extreme volatility holds route A
    hi_vol = candidate(market_regime="risk_off", atr_14_pct=0.065, vol_annual_20d=0.80)
    res_vol = jq_universe.evaluate(hi_vol)
    assert res_vol["registration_a_status"] == "hold"
    assert "high_volatility_risk_off_wait" in res_vol["registration_a_reasons"]


def test_route_b_yutai_cross_filter_and_momentum_extension_and_op_verified_growth():
    # Yutai cross-trade suspected: general short dominates (90%), huge spike (+500%),
    # while standardized short is tiny (0.04 < 0.15) -> excluded on B with warning!
    yutai = candidate(
        margin_short_to_volume_20bd=3.0,
        margin_std_short_to_volume_20bd=0.04,
        margin_general_short_pct=90.0,
        margin_short_change_20bd_pct=500.0,
        margin_std_short_change_20bd_pct=2.0,
    )
    yutai["margin_metric_states"]["margin_std_short_to_volume_20bd"] = "available"
    yutai["margin_metric_states"]["margin_general_short_pct"] = "available"
    yutai["margin_metric_states"]["margin_std_short_change_20bd_pct"] = "available"
    res_y = jq_universe.evaluate(yutai)
    assert res_y["registration_b_status"] == "excluded"
    assert "yutai_cross_suspected_general_short_dominant" in res_y["registration_supply_warnings"]
    assert res_y["registration_supply_evidence"]["short_basis"] == "standardized_margin_short_yutai_filtered"

    # Route B allows MA200 extension up to 30% while A holds at >15%
    ext = candidate(ma200_state="above_ma200_extended", above_ma200_extended=True, distance_from_ma200=0.22)
    res_ext = jq_universe.evaluate(ext)
    assert res_ext["registration_a_status"] == "hold"
    assert res_ext["registration_b_status"] == "eligible"
    assert "momentum_extended_within_b_band" in res_ext["registration_b_warnings"]

    # Route B accepts high EPS growth (>80%) when core OP growth & CFO back it up
    hyper = candidate(peg_warnings=["eps_growth_too_high_oneoff_risk"], op_income_yoy_pct=110.0,
                      accrual_ratio=-0.02, forward_op_change=0.50)
    res_hyper = jq_universe.evaluate(hyper)
    assert res_hyper["registration_a_status"] == "hold"
    assert res_hyper["registration_b_status"] == "eligible"
    assert "high_growth_op_verified_oneoff_caution" in res_hyper["registration_b_warnings"]


def test_technicals_compute_sma50_atr14_and_external_bot_reference_flags():
    sessions = pd.bdate_range("2025-01-06", periods=230)
    # Rising series then sharp drop below SMA50 for last 2 sessions
    closes = [100.0 + i * 0.5 for i in range(228)] + [150.0, 148.0]
    rows = [{"Code": "12340", "Date": str(d.date()), "O": c, "H": c * 1.02, "L": c * 0.98,
             "C": c, "Vo": 100000, "Va": c * 100000, "AdjFactor": 1.0, "ExRT": "0"}
            for d, c in zip(sessions, closes)]
    frame = bot.price_frame(rows, "12340", sessions, sessions[-1].date())
    tech = bot.technicals(frame, sessions[-1].date(), bot.Config())
    assert tech["ma_50"] is not None
    assert tech["atr_14_pct"] is not None and tech["atr_14_pct"] > 0.03
    assert tech["sma50_exit_2d"] is True
    assert tech["sma50_200_long_2d"] is False


def test_store_sharded_layout_reads_legacy_flat_and_gc_safely_prunes(tmp_path):
    store = bot.Store(tmp_path / "cache")
    store.ensure()
    # Write one legacy flat object manually
    legacy_obj = {"legacy": True}
    payload = bot.encoded(legacy_obj)
    import hashlib
    legacy_hash = hashlib.sha256(payload).hexdigest()
    legacy_path = store.root / "objects" / (legacy_hash + ".json.gz")
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_bytes(gzip.compress(payload, mtime=0))
    assert store.get(legacy_hash) == legacy_obj

    # New object goes into 2-char sharded subdir
    new_hash = store.put({"sharded": True})
    assert (store.root / "objects" / new_hash[:2] / (new_hash + ".json.gz")).is_file()
    assert store.get(new_hash) == {"sharded": True}

    # Reference only new_hash in a snapshot; legacy_hash is unreferenced
    snap = {"schema": bot.CACHE_SCHEMA, "snapshot_id": "s_test", "status": "complete",
            "globals": {"master": new_hash}, "symbols": {}}
    store.save_snapshot(snap, promote=True)

    dry = bot.gc_unreferenced_objects(store, dry_run=True)
    assert dry["unreferenced_objects"] == 1
    assert dry["deleted_objects"] == 0
    assert legacy_path.is_file()

    applied = bot.gc_unreferenced_objects(store, dry_run=False)
    assert applied["deleted_objects"] == 1
    assert not legacy_path.is_file()
    assert store.get(new_hash) == {"sharded": True}


def test_margin_published_date_daily_diff_fast_path(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "now_jst", lambda: dt.datetime(2026, 10, 27, 19, 0, tzinfo=bot.JST))
    store = bot.Store(tmp_path / "cache")
    cal_days = [{"Date": str(d.date()), "HolDiv": "1" if d.weekday() < 5 else "0"}
                for d in pd.date_range("2026-07-01", "2026-11-30")]
    master_rows = [{"Date": "2026-10-27", "Code": "86970", "CoName": "JPX", "Mkt": "0111", "ProdCat": "011", "S33": "7200"}]
    source = {
        "schema": bot.CACHE_SCHEMA, "snapshot_id": "src_1", "status": "complete",
        "price_asof_date": "2026-10-27", "information_cutoff": "2026-10-27T18:30:00+09:00",
        "globals": {"calendar": store.put({"status": "complete", "rows": cal_days}),
                    "master": store.put({"status": "complete", "rows": master_rows})},
        "symbols": {"8697": {"complete": True}},
    }
    store.save_snapshot(source, promote=True)
    base_row = {"Code": "86970", "Date": "2026-10-23", "PubDate": "2026-10-26", "IssType": "2",
                "LongVol": 1000, "ShrtVol": 200, "LongNegVol": 400, "LongStdVol": 600,
                "ShrtNegVol": 50, "ShrtStdVol": 150, "LongVal": 1, "ShrtVal": 1,
                "LongNegVal": 1, "LongStdVal": 1, "ShrtNegVal": 1, "ShrtStdVal": 1}
    new_row = {**base_row, "Date": "2026-10-26", "PubDate": "2026-10-27", "ShrtVol": 260, "ShrtStdVol": 210}
    prev_adapted = jq_margin.adapt_margin_bundle({"status": "complete", "rows": [base_row], "collected_at": "2026-10-26T19:00:00+09:00"}, "86970")
    prev_ref = store.put(prev_adapted)
    prev_snap = {
        "schema": jq_margin_workflow.MARGIN_SNAPSHOT_SCHEMA, "snapshot_id": "ms_prev",
        "status": "complete", "source_snapshot_id": "src_1", "source_price_asof_date": "2026-10-26",
        "price_asof_date": "2026-10-26", "source_information_cutoff": "2026-10-26T18:30:00+09:00",
        "information_cutoff": "2026-10-26T19:00:00+09:00", "window_from": "2026-07-29", "window_to": "2026-10-26",
        "targets": {"8697": {"code": "8697", "api_code": "86970", "name": "JPX"}},
        "selected_codes": ["8697"], "pending_codes": [], "terminal_failed_codes": [],
        "calendar_ref": source["globals"]["calendar"], "calendar_status": "complete",
        "symbols": {"8697": {"api_code": "86970", "last_attempt_status": "complete", "margin_ref": prev_ref, "last_success_ref": prev_ref}},
    }
    jq_margin_workflow._save_snapshot(bot, store, prev_snap)

    calls = []
    class DiffClient:
        def __init__(self):
            self.store = store
        def fetch(self, endpoint, params):
            calls.append((endpoint, dict(params)))
            assert endpoint == "markets/margin-interest" and "published_date" in params
            rows = [new_row] if params["published_date"] == "2026-10-27" else []
            return {"status": "complete", "endpoint": endpoint, "params": params, "rows": rows,
                    "collected_at": "2026-10-27T19:00:00+09:00"}

    snap = jq_margin_workflow.margin_refresh(bot, DiffClient(), source_snapshot_id="src_1", prefer_daily_diff=True)
    assert snap["status"] == "complete"
    assert snap["collection_mode"] == "published_date_daily_diff"
    assert all("published_date" in p for _, p in calls)
    merged = store.get(snap["symbols"]["8697"]["margin_ref"])
    assert len(merged["rows"]) == 2
    assert {r["Date"] for r in merged["rows"]} == {"2026-10-23", "2026-10-26"}


def test_backtest_ic_excess_return_mae_mfe_universe_ic_and_dedup(tmp_path):
    store = bot.Store(tmp_path / "cache")
    days = pd.bdate_range("2026-08-01", periods=60)
    calendar = [{"Date": str(d.date()), "HolDiv": "1"} for d in days]
    topix = [{"Date": str(d.date()), "C": 2500.0 + i * 2.0} for i, d in enumerate(days)]
    symbols = {}
    master_rows = []
    for idx in range(1, 12):
        code = f"{1000 + idx}"
        # Higher score -> higher return with a dip in the middle for MAE testing
        prices = []
        for i, d in enumerate(days):
            base = 100.0 + i * (0.1 * idx)
            if i == 55:
                base *= 0.90  # dip for MAE
            prices.append({"Date": str(d.date()), "Code": code + "0", "O": base, "H": base, "L": base,
                           "C": base, "Vo": 10000, "Va": base * 10000, "AdjFactor": 1.0, "ExRT": "0"})
        symbols[code] = {"prices": store.put({"status": "complete", "rows": prices})}
        master_rows.append({"code": code, "price_asof_date": str(days[52].date()),
                            "registration_a_score": float(idx * 8),
                            "registration_a_eligible": idx >= 8,
                            "registration_b_score": float(idx * 7),
                            "registration_b_eligible": False})
    snap = {"schema": bot.CACHE_SCHEMA, "snapshot_id": "bt_snap", "price_asof_date": str(days[-1].date()),
            "globals": {"calendar": store.put({"status": "complete", "rows": calendar}),
                        "topix": store.put({"status": "complete", "rows": topix})},
            "symbols": symbols}
    store.save_snapshot(snap, promote=True)
    m1 = tmp_path / "screening_offline_1.csv"
    m2 = tmp_path / "screening_offline_2.csv"
    pd.DataFrame(master_rows).to_csv(m1, index=False)
    pd.DataFrame([{**r, "price_asof_date": str(days[53].date())} for r in master_rows]).to_csv(m2, index=False)

    fwd1, ic1, lane1 = backtest.run_single_snapshot(m1, None, [5], backtest.DEFAULT_SCORE_COLUMNS, "registration",
                                                    price_store=store, price_snapshot=snap)
    assert fwd1["fwd_excess_5d"].notna().all()
    assert fwd1["fwd_mae_5d"].notna().all() and (fwd1["fwd_mae_5d"] < 0).any()
    assert fwd1["bot_sma50_exit_ret_5d"].notna().all()

    uic = backtest.compute_universe_ic(fwd1, ["registration_a_score"], [5])
    assert uic.iloc[0]["n"] == 11 and uic.iloc[0]["ic_spearman"] > 0.8
    qstats = backtest.compute_quintile_stats(fwd1, ["registration_a_score"], [5])
    assert not qstats.empty and qstats[qstats["quintile"] == 5]["mean_return"].iloc[0] > qstats[qstats["quintile"] == 1]["mean_return"].iloc[0]

    fwd2, _, _ = backtest.run_single_snapshot(m2, None, [5], backtest.DEFAULT_SCORE_COLUMNS, "registration",
                                              price_store=store, price_snapshot=snap)
    combined = pd.concat([fwd1, fwd2], ignore_index=True)
    dedup = backtest.deduplicate_events(combined, "registration", [5], dedup_calendar_days=28)
    assert dedup.loc[dedup["lane"] == "a", "target_count"].iloc[0] == 4  # deduplicated from 8 down to 4 unique stocks


def test_generic_detailed_report_has_no_hardcoded_company_text(tmp_path):
    csv_path = tmp_path / "screening_offline.csv"
    pd.DataFrame([{"code": "7947", "name": "テスト商事", "sector": "化学", "S33": "3200",
                   "price": 3000, "market_cap": 120_000_000_000, "ps": 1.1, "per_actual": 15.0,
                   "per_forward": 13.0, "pbr": 1.2, "roe": 0.11, "fcf_yield": 0.05,
                   "summary_quality_score": 6, "summary_quality_available": 7, "Q1": True, "Q6": True}]).to_csv(csv_path, index=False)
    md = detail_report.generate_detailed_report_from_csv(str(csv_path), code="7947")
    assert "テスト商事" in md
    assert "マツキヨ" not in md and "Monex" not in md


def test_staggered_refresh_days_stay_within_20_to_30_days():
    days = {jq_screening_workflow._symbol_refresh_days(f"{1000 + i}0") for i in range(100)}
    assert min(days) >= jq_screening_workflow.FULL_REFRESH_MIN_DAYS
    assert max(days) <= jq_screening_workflow.FULL_REFRESH_DAYS
    assert len(days) > 5
