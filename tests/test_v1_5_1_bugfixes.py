"""Offline regression tests covering all v1.5.1 bug fixes."""
from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import JQuamtsScreeningBot as bot
import backtest_ic as backtest
import jq_margin
import jq_margin_workflow
import jq_universe
import jq_universe_report
import runner
from test_recommendation_score import action_frame, annual_raw, interim, statements_and_history
from test_universe_engine import candidate


def test_earnings_context_historical_conflict_does_not_block_newer_schedule():
    sessions = pd.bdate_range("2026-11-01", "2027-06-01")
    cutoff = dt.datetime(2026, 12, 1, 12, 0, tzinfo=bot.JST)
    next_trade = dt.date(2026, 12, 2)
    rows = [
        # Old 2021 conflict in the same (1Q, 0630) stream (3097-style)
        {"Code": "30970", "FQName": "1Q", "FYE": "0630", "PubDate": "2021-12-29", "SchDate": "2022-11-09"},
        {"Code": "30970", "FQName": "1Q", "FYE": "0630", "PubDate": "2021-12-29", "SchDate": ""},
        # Superseded by clean 2026 schedule
        {"Code": "30970", "FQName": "1Q", "FYE": "0630", "PubDate": "2026-09-30", "SchDate": "2026-11-13"},
        {"Code": "30970", "FQName": "2Q", "FYE": "0630", "PubDate": "2026-09-30", "SchDate": "2026-12-03"},
    ]
    ctx = bot.earnings_context(rows, "30970", cutoff, sessions, next_trade, bot.Config())
    assert ctx["earnings_status"] == "known"
    assert ctx["earnings_scheduled_date"] == "2026-12-03"
    assert ctx["earnings_blackout"] is True

    # A conflict at the LATEST publication still flags conflicting_latest_schedule
    rows_latest_conflict = [
        {"Code": "30970", "FQName": "2Q", "FYE": "0630", "PubDate": "2026-11-30", "SchDate": "2026-12-03"},
        {"Code": "30970", "FQName": "2Q", "FYE": "0630", "PubDate": "2026-11-30", "SchDate": "2026-12-10"},
    ]
    ctx_bad = bot.earnings_context(rows_latest_conflict, "30970", cutoff, sessions, next_trade, bot.Config())
    assert ctx_bad["earnings_status"] == "unknown"
    assert ctx_bad["earnings_reason"] == "conflicting_latest_schedule"


def test_q6_and_eps_proxy_require_matched_treasury_share_basis():
    # Current has TrShFY, previous is missing TrShFY -> must compare issued shares on both periods
    rows = [
        {**annual_raw(2026, shares=105_000_000), "TrShFY": 10_000_000, "NP": 1050},
        {**annual_raw(2025, shares=100_000_000), "TrShFY": "", "NP": 1000},
    ]
    _, history = statements_and_history(rows)
    bot.adjust_financial_shares(history, action_frame(), dt.date(2026, 6, 30), bot.Config(), "9999")
    assert history[0]["net_shares_basis"] == "treasury_excluded"
    assert history[1]["net_shares_basis"] == "issued_shares_fallback"
    sq = bot.summary_quality(history)
    # Issued shares actually increased 100M -> 105M, so Q6 MUST be False (not tricked by 95M <= 100M)
    assert sq["Q6"] is False
    assert sq["q6_basis"] == "issued_shares_non_increasing_basis_matched"
    val = bot.valuation(10_000, history, {"forecast_net_income": None}, currency_ok=True)
    # 1050/105M == 1000/100M -> 0% growth (not +10.5% artifact)
    assert val["eps_proxy_endshares_yoy_pct"] == pytest.approx(0.0)


def test_collect_marks_symbol_incomplete_when_earnings_fetch_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "now_jst", lambda: dt.datetime(2026, 9, 30, 19, 0, tzinfo=bot.JST))
    store = bot.Store(tmp_path / "cache")

    class FailingEarningsClient:
        def __init__(self):
            self.store = store
            self.cfg = bot.Config()

        def fetch(self, endpoint, params=None):
            if endpoint == "markets/calendar":
                rows = [{"Date": "2026-09-30", "HolDiv": "1"}]
            elif endpoint == "indices/bars/daily/topix":
                rows = [{"Date": "2026-09-30", "C": 2700.0}]
            elif endpoint == "equities/master":
                rows = [{"Date": "2026-09-30", "Code": "99990", "CoName": "Test", "S33": "5250", "Mkt": "0111", "ProdCat": "011"}]
            elif endpoint == "equities/valuation":
                rows = [{"Date": "2026-09-30", "Code": "99990", "MktCap": 100000.0}]
            elif endpoint == "equities/bars/daily":
                rows = [{"Code": "99990", "Date": "2026-09-30", "C": 1000.0, "AdjFactor": 1.0, "ExRT": "0"}]
            elif endpoint == "fins/summary":
                rows = [{"Code": "99990", "DiscDate": "2026-05-15", "NP": 100}]
            elif endpoint == "fins/earnings-date":
                raise bot.CollectionError("simulated_earnings_error")
            else:
                raise AssertionError(f"Unexpected endpoint: {endpoint}")
            return {"status": "complete", "endpoint": endpoint, "params": params or {}, "rows": rows,
                    "collected_at": bot.now_jst().isoformat()}

    snap = bot.collect(FailingEarningsClient(), budget=1, asof=dt.date(2026, 9, 30), max_retries=2)
    assert snap["symbols"]["9999"]["complete"] is False
    assert snap["completed_codes"] == []
    assert snap["pending_codes"] == ["9999"]


def test_yutai_filter_does_not_leak_total_short_change_when_std_change_is_none():
    yutai = candidate(
        margin_short_to_volume_20bd=2.5,
        margin_std_short_to_volume_20bd=0.25,
        margin_general_short_pct=90.0,
        margin_short_change_20bd_pct=500.0,
        margin_std_short_change_20bd_pct=None,
        margin_std_short_change_5bd_pct=None,
    )
    yutai["margin_metric_states"]["margin_std_short_to_volume_20bd"] = "available"
    yutai["margin_metric_states"]["margin_general_short_pct"] = "available"
    yutai["margin_metric_states"]["margin_std_short_change_20bd_pct"] = "unavailable"
    yutai["margin_metric_states"]["margin_std_short_change_5bd_pct"] = "unavailable"
    yutai["margin_metric_reasons"]["margin_std_short_change_20bd_pct"] = "zero_baseline"
    yutai["margin_metric_reasons"]["margin_std_short_change_5bd_pct"] = "zero_baseline"

    res = jq_universe.evaluate(yutai)
    assert res["registration_supply_evidence"]["yutai_cross_suspected"] is True
    assert res["registration_supply_evidence"]["short_change_pct"] is None
    assert res["registration_b_status"] == "hold"
    assert "short_evidence_missing:short_change_pct" in res["registration_b_reasons"]


def test_report_reflects_eval_per_route_b_price_state_and_japanese_risk_off_label():
    row_b = candidate(
        code="3397",
        market_regime="neutral",
        ma200_state="above_ma200_extended",
        above_ma200_extended=True,
        distance_from_ma200=0.22,
        per=200.63,
        per_actual=200.63,
        per_forward=66.24,
        per_selected_basis="actual",
        market_cap_source="jquants_valuation_treasury_excluded",
    )
    row_a = candidate(
        code="7419",
        market_regime="risk_off",
        per=10.10,
        per_actual=10.10,
        per_forward=7.28,
        per_selected_basis="actual",
        market_cap_source="jquants_valuation_treasury_excluded",
    )
    eval_b = {**row_b, **jq_universe.evaluate(row_b)}
    eval_a = {**row_a, **jq_universe.evaluate(row_a)}
    assert eval_b["registration_b_eligible"] is True
    assert eval_b["registration_eval_per"] == pytest.approx(66.24)
    assert eval_b["registration_eval_per_basis"] == "forecast"
    assert eval_b["registration_b_price_state"] == "uptrend_continuation"
    assert "price_condition:overheated_wait" not in eval_b["registration_b_price_warnings"]
    assert eval_a["registration_a_eligible"] is True

    meta = {"run_id": "r_test", "run_status": "complete", "price_asof_date": "2026-11-30",
            "information_cutoff": "2026-12-01T12:00:00+09:00",
            "registration_logic_version": jq_universe.UNIVERSE_LOGIC_VERSION,
            "legacy_logic_version": bot.LOGIC_VERSION}
    md = jq_universe_report.markdown_report([eval_a, eval_b], meta, top=10)
    assert "66.24（予想利益、valuation・自己株控除後）" in md
    assert "|1.00 / 66.24|上昇継続|" in md
    assert "市場レジーム：risk_off（下落警戒）" in md
    assert "価格の条件待ち：過熱・条件待ち" not in md.split("### 正式なB適格候補")[1]


def test_margin_daily_diff_handles_new_ipo_corrupt_old_conflicts_and_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "now_jst", lambda: dt.datetime(2026, 10, 27, 19, 0, tzinfo=bot.JST))
    store = bot.Store(tmp_path / "cache")
    cal_days = [{"Date": str(d.date()), "HolDiv": "1" if d.weekday() < 5 else "0"}
                for d in pd.date_range("2026-07-01", "2026-11-30")]
    # 8697 & 8698 existed yesterday; 667A is a new IPO today; 2001 is TPM (excluded by scope)
    master_rows = [
        {"Date": "2026-10-27", "Code": "86970", "CoName": "A", "Mkt": "0111", "ProdCat": "011", "S33": "7200"},
        {"Date": "2026-10-27", "Code": "86980", "CoName": "B", "Mkt": "0111", "ProdCat": "011", "S33": "7200"},
        {"Date": "2026-10-27", "Code": "667A0", "CoName": "IPO", "Mkt": "0113", "ProdCat": "011", "S33": "5250"},
        {"Date": "2026-10-27", "Code": "20010", "CoName": "TPM", "Mkt": "0105", "ProdCat": "011", "S33": "5250"},
    ]
    source = {
        "schema": bot.CACHE_SCHEMA, "snapshot_id": "src_1", "status": "complete",
        "price_asof_date": "2026-10-27", "information_cutoff": "2026-10-27T18:30:00+09:00",
        "screening_scope": {"kind": "retail_ordinary", "included_codes": ["667A", "8697", "8698"], "excluded": []},
        "globals": {"calendar": store.put({"status": "complete", "rows": cal_days}),
                    "master": store.put({"status": "complete", "rows": master_rows})},
        "symbols": {c: {"complete": True} for c in ("8697", "8698", "667A")},
    }
    store.save_snapshot(source, promote=True)

    def make_row(code, day, pub, short=200):
        return {"Code": code, "Date": day, "PubDate": pub, "IssType": "2",
                "LongVol": 1000, "ShrtVol": short, "LongNegVol": 400, "LongStdVol": 600,
                "ShrtNegVol": 50, "ShrtStdVol": short - 50, "LongVal": 1, "ShrtVal": 1,
                "LongNegVal": 1, "LongStdVal": 1, "ShrtNegVal": 1, "ShrtStdVal": 1}

    prev_8697 = store.put(jq_margin.adapt_margin_bundle(
        {"status": "complete", "rows": [make_row("86970", "2026-10-23", "2026-10-26")],
         "collected_at": "2026-10-26T19:00:00+09:00"}, "86970"))
    # Corrupt ref for 8698 (valid 64-hex hash not present in store -> cache_unavailable)
    corrupt_ref = "0" * 64
    prev_snap = {
        "schema": jq_margin_workflow.MARGIN_SNAPSHOT_SCHEMA, "snapshot_id": "ms_prev",
        "status": "complete", "source_snapshot_id": "src_1", "source_price_asof_date": "2026-10-26",
        "price_asof_date": "2026-10-26", "source_information_cutoff": "2026-10-26T18:30:00+09:00",
        "information_cutoff": "2026-10-26T19:00:00+09:00", "window_from": "2026-07-29", "window_to": "2026-10-26",
        "targets": {"8697": {"code": "8697", "api_code": "86970"}, "8698": {"code": "8698", "api_code": "86980"}},
        "selected_codes": ["8697", "8698"], "pending_codes": [], "terminal_failed_codes": [],
        "calendar_ref": source["globals"]["calendar"], "calendar_status": "complete",
        "symbols": {
            "8697": {"api_code": "86970", "last_attempt_status": "complete", "margin_ref": prev_8697, "last_success_ref": prev_8697},
            "8698": {"api_code": "86980", "last_attempt_status": "complete", "margin_ref": corrupt_ref, "last_success_ref": corrupt_ref},
        },
    }
    jq_margin_workflow._save_snapshot(bot, store, prev_snap)

    per_code_calls = []
    pub_calls = []

    class HybridClient:
        def __init__(self):
            self.store = store

        def fetch(self, endpoint, params):
            if "published_date" in params:
                pub_calls.append(params["published_date"])
                rows = [make_row("86970", "2026-10-26", "2026-10-27", 260)] if params["published_date"] == "2026-10-27" else []
            else:
                per_code_calls.append(params["code"])
                rows = [make_row(params["code"], "2026-10-26", "2026-10-27", 300)]
            return {"status": "complete", "endpoint": endpoint, "params": params, "rows": rows,
                    "collected_at": "2026-10-27T19:00:00+09:00"}

    snap = jq_margin_workflow.margin_refresh(bot, HybridClient(), source_snapshot_id="src_1", prefer_daily_diff=True)
    assert snap["status"] == "complete"
    assert snap["collection_mode"] == "published_date_daily_diff_plus_new"
    # TPM 2001 excluded by screening_scope; 8697 updated via diff; ONLY 667A (IPO) and 8698 (corrupt old) fetched per-code!
    assert "2001" not in snap["selected_codes"]
    assert set(per_code_calls) == {"667A0", "86980"}
    assert "86970" not in per_code_calls
    assert len(pub_calls) >= 1


def test_earnings_quality_uses_only_consecutive_periods():
    # Last 3 years IFRS, older 2 years JP-GAAP with missing revenue in year 5
    rows = [
        {**annual_raw(2026), "DocType": "FYFinancialStatements_Consolidated_IFRS", "Sales": 1000, "OP": 120},
        {**annual_raw(2025), "DocType": "FYFinancialStatements_Consolidated_IFRS", "Sales": 1000, "OP": 100},
        {**annual_raw(2024), "DocType": "FYFinancialStatements_Consolidated_IFRS", "Sales": 1000, "OP": 100},
        {**annual_raw(2023), "DocType": "FYFinancialStatements_Consolidated_JP", "Sales": 1000, "OP": 500},
        {**annual_raw(2022), "DocType": "FYFinancialStatements_Consolidated_JP", "Sales": "", "OP": 500},
    ]
    _, history = statements_and_history(rows)
    eq = bot.earnings_quality(history, market_cap=5000)
    # Without fix, missing Sales in 2022 dropped op_margin_z to None and 2023 JP-GAAP distorted median!
    assert eq["op_margin_z"] is not None
    assert eq["normalized_np_operating_margin_proxy"] == pytest.approx(1000 * 0.10 * 0.70)


def test_forward_dividend_yield_suppressed_after_stock_split(tmp_path):
    store = bot.Store(tmp_path / "cache")
    sessions = pd.bdate_range("2025-01-06", "2026-11-30")
    asof = sessions[-1].date()
    cutoff = dt.datetime(2026, 12, 1, 12, 0, tzinfo=bot.JST)
    # 1:5 split on 2026-11-27
    price_rows = []
    for d in sessions:
        after_split = d.date() >= dt.date(2026, 11, 27)
        c = 1000.0 if after_split else 5000.0
        f = 0.2 if d.date() == dt.date(2026, 11, 27) else 1.0
        ex = "1" if d.date() == dt.date(2026, 11, 27) else "0"
        price_rows.append({"Code": "64740", "Date": str(d.date()), "O": c, "H": c, "L": c, "C": c,
                           "Vo": 100000, "Va": c * 100000, "AdjFactor": f, "ExRT": ex})
    summary_rows = [
        {**annual_raw(2026), "Code": "64740", "NxFNp": 5000, "NxFDivAnn": 110.0,
         "NxtFYSt": "2026-04-01", "NxtFYEn": "2027-03-31"},
        {**annual_raw(2025), "Code": "64740"},
        {**annual_raw(2024), "Code": "64740"},
    ]
    item = {
        "complete": True,
        "prices": store.put({"status": "complete", "rows": price_rows}),
        "summary": store.put({"status": "complete", "rows": summary_rows}),
        "earnings": store.put({"status": "complete", "rows": []}),
        "financial_checked_through": cutoff.isoformat(),
        "earnings_checked_through": cutoff.isoformat(),
    }
    m = {"code": "6474", "api_code": "64740", "name": "SplitCo", "S33": "3600", "Mkt": "0111",
         "instrument_type": "stock", "model_scope": "nonfinancial"}
    rec, _ = bot.analyze_symbol(m, item, store, sessions, asof, cutoff, {"market_regime": "neutral"},
                                bot.Config(), None, [], valuation_rows={"64740": {"Code": "64740", "Date": str(asof), "MktCap": 100000.0}})
    assert rec["forward_dividend_yield"] is None
    assert rec["forward_dividend_yield_basis"] == "corporate_action_or_basis_unverified"


def test_guidance_multi_quarter_same_timestamp_delayed_old_quarter_and_ambiguous_clean():
    annual = {**annual_raw(2026), "NP": 1000, "OP": 1500}
    q1 = interim(2026, 1, "2026-08-05", "q1", FNP=1100, FOP=1600)
    # 4507-style: simultaneous 1Q + 2Q restatements at exact same timestamp
    q1_corr = interim(2026, 1, "2026-11-11", "q1c", FNP=1100, FOP=1600)
    q2_corr = interim(2026, 2, "2026-11-11", "q2c", FNP=1250, FOP=1800)
    stmts, hist = statements_and_history([annual, q1, q1_corr, q2_corr])
    g = bot.guidance(stmts, hist)
    assert g["guidance_status"] == "valid"
    assert g["forecast_net_income"] == 1250
    assert g["forecast_operating_income"] == 1800

    # Delayed 1Q restatement filed AFTER 2Q must not roll back 2Q forecast
    q1_late = interim(2026, 1, "2026-11-20", "q1late", FNP=1100, FOP=1600)
    stmts2, hist2 = statements_and_history([annual, q1, q2_corr, q1_late])
    g2 = bot.guidance(stmts2, hist2)
    assert g2["guidance_status"] == "valid"
    assert g2["forecast_net_income"] == 1250

    # Ambiguous revision with FOP only (FNP blank) must NOT leak forecast_operating_income
    rev_op_only = {**q2_corr, "DiscDate": "2026-11-25", "DiscNo": "revop",
                   "DocType": "EarnForecastRevision", "FNP": "", "FOP": "1900", "FSales": "50000"}
    stmts3, hist3 = statements_and_history([annual, q2_corr, rev_op_only])
    g3 = bot.guidance(stmts3, hist3)
    assert g3["guidance_status"] == "ambiguous"
    assert g3["forecast_operating_income"] is None
    assert g3["forecast_sales"] is None

    # Missing previous forecast only -> previous_guidance_disclosed stays None
    q1_blank = interim(2026, 1, "2026-08-05", "q1b", FNP="", FOP="")
    stmts4, hist4 = statements_and_history([annual, q1_blank, q2_corr])
    g4 = bot.guidance(stmts4, hist4)
    assert g4["guidance_status"] == "valid"
    assert g4["previous_forecast_net_income"] is None
    assert g4["previous_guidance_disclosed"] is None


def test_universe_severe_np_drop_blocked_and_oneoff_guard_requires_verified_inputs():
    # Severe NP decline (-50%) must NOT be masked by positive forward_op_change (+20%)
    severe_drop = candidate(forward_np_change=-0.50, forward_op_change=0.20)
    res_drop = jq_universe.evaluate(severe_drop)
    assert res_drop["registration_growth_a_state"] == "contradicted"
    assert res_drop["registration_a_status"] == "excluded"

    # Mild NP decline (-5%) offset by strong forward OP growth (+20%) still passes with caution note
    mild_drop = candidate(forward_np_change=-0.05, forward_op_change=0.20)
    res_mild = jq_universe.evaluate(mild_drop)
    assert res_mild["registration_a_status"] == "eligible"
    assert "forward_np_decline_offset_by_op_growth" in res_mild["registration_a_warnings"]

    # Missing forward_op_change or accrual_ratio cannot unlock one-off EPS guard
    unverified_hyper = candidate(peg_warnings=["eps_growth_too_high_oneoff_risk"],
                                 op_income_yoy_pct=100.0, accrual_ratio=-0.02, forward_op_change=None)
    assert jq_universe.evaluate(unverified_hyper)["registration_b_status"] == "hold"

    # extremely_low_possible_oneoff cannot be waived even with strong OP growth
    low_peg = candidate(peg_warnings=["extremely_low_possible_oneoff", "eps_growth_too_high_oneoff_risk"],
                        op_income_yoy_pct=100.0, accrual_ratio=-0.02, forward_op_change=0.40)
    assert jq_universe.evaluate(low_peg)["registration_b_status"] == "hold"

    # New UniverseConfig parameter validation
    with pytest.raises(ValueError):
        jq_universe.UniverseConfig.from_mapping({"A_RISK_OFF_MAX_ATR_PCT": 0.0})
    with pytest.raises(ValueError):
        jq_universe.UniverseConfig.from_mapping({"B_YUTAI_GENERAL_SHORT_PCT": 150.0})


def test_corrupt_short_cache_does_not_abort_symbol_analysis(tmp_path):
    store = bot.Store(tmp_path / "cache")
    sessions = pd.bdate_range("2025-01-06", "2026-11-30")
    asof = sessions[-1].date()
    cutoff = dt.datetime(2026, 12, 1, 12, 0, tzinfo=bot.JST)
    price_rows = [{"Code": "12340", "Date": str(d.date()), "O": 1000.0, "H": 1010.0, "L": 990.0,
                   "C": 1000.0, "Vo": 100000, "Va": 100_000_000.0, "AdjFactor": 1.0, "ExRT": "0"}
                  for d in sessions]
    item = {
        "complete": True,
        "prices": store.put({"status": "complete", "rows": price_rows}),
        "summary": store.put({"status": "complete", "rows": [{**annual_raw(2026), "Code": "12340"}]}),
        "earnings": store.put({"status": "complete", "rows": []}),
        "short": "f" * 64,  # missing/corrupt object ref
        "financial_checked_through": cutoff.isoformat(),
        "earnings_checked_through": cutoff.isoformat(),
    }
    m = {"code": "1234", "api_code": "12340", "name": "Test", "S33": "5250", "Mkt": "0111",
         "instrument_type": "stock", "model_scope": "nonfinancial"}
    rec, _ = bot.analyze_symbol(m, item, store, sessions, asof, cutoff, {"market_regime": "neutral"},
                                bot.Config(), None, [])
    assert rec["short_report_status"] == "cache_invalid"
    assert "missing_or_corrupt_cache" not in " ".join(rec["common_issues"])


def test_config_load_rejects_null_required_int_and_handles_env_registration_rules(tmp_path, monkeypatch):
    cfg_path = tmp_path / "bad_cfg.json"
    cfg_path.write_text(json.dumps({"MIN_AVG_VOLUME_30D": None}), encoding="utf-8")
    with pytest.raises(bot.DataError, match="Expected integer: MIN_AVG_VOLUME_30D"):
        bot.Config.load(cfg_path)

    monkeypatch.setenv("REGISTRATION_RULES", '{"A_MAX_PS": 2.5}')
    loaded = bot.Config.load(None)
    assert loaded.REGISTRATION_RULES == {"A_MAX_PS": 2.5}


def test_published_at_whitespace_path_traversal_runner_apply_gc_and_backtest_pool(tmp_path):
    # Whitespace-only DiscTime falls back to 23:59:59
    ts = bot.published_at({"DiscDate": "2026-11-30", "DiscTime": "   "})
    assert ts == dt.datetime(2026, 11, 30, 23, 59, 59, tzinfo=bot.JST)

    # Path traversal IDs are rejected everywhere
    store = bot.Store(tmp_path / "cache")
    for bad in ("..", ".", "../evil"):
        with pytest.raises(bot.DataError):
            store.snapshot(bad)
        with pytest.raises(bot.DataError):
            bot.single_from_run("1234", tmp_path, run_id=bad)
        with pytest.raises(bot.DataError):
            jq_margin_workflow._identifier(bot, bad)

    # runner forwards --apply-gc for cache-gc
    ns = SimpleNamespace(
        phase="cache-gc", top=10, budget=None, code=None, refresh_days=None,
        force_full=False, reset_pending=False, snapshot_id=None, margin_snapshot_id=None,
        cache_dir=None, output_dir=None, config=None, asof=None, information_cutoff=None,
        update_from=None, once=False, apply_gc=True,
    )
    argv = runner._build_bot_argv(ns)
    assert "--phase" in argv and "cache-gc" in argv and "--apply-gc" in argv

    # backtest_ic.pool_lane_stats aggregates excess/MAE/MFE/SMA50 exit columns
    f1 = pd.DataFrame([{"lane": "a", "horizon_col": "fwd_ret_21d", "n": 2, "target_count": 2,
                        "evaluated_count": 2, "missing_count": 0, "hit_rate": 1.0,
                        "mean_return": 0.10, "median_return": 0.10, "worst": 0.05, "best": 0.15,
                        "mean_excess_return": 0.04, "mean_mae": -0.02, "mean_mfe": 0.12,
                        "mean_sma50_exit_return": 0.08}])
    f2 = pd.DataFrame([{"lane": "a", "horizon_col": "fwd_ret_21d", "n": 2, "target_count": 2,
                        "evaluated_count": 2, "missing_count": 0, "hit_rate": 0.5,
                        "mean_return": 0.02, "median_return": 0.02, "worst": -0.04, "best": 0.08,
                        "mean_excess_return": 0.00, "mean_mae": -0.06, "mean_mfe": 0.08,
                        "mean_sma50_exit_return": 0.04}])
    pooled = backtest.pool_lane_stats([f1, f2])
    assert pooled.iloc[0]["mean_excess_return"] == pytest.approx(0.02)
    assert pooled.iloc[0]["mean_mae"] == pytest.approx(-0.04)
    assert pooled.iloc[0]["mean_mfe"] == pytest.approx(0.10)
    assert pooled.iloc[0]["mean_sma50_exit_return"] == pytest.approx(0.06)


def test_margin_daily_diff_detects_conflicting_rows_and_records_terminal_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "now_jst", lambda: dt.datetime(2026, 10, 27, 19, 0, tzinfo=bot.JST))
    store = bot.Store(tmp_path / "cache")
    cal_days = [{"Date": str(d.date()), "HolDiv": "1" if d.weekday() < 5 else "0"}
                for d in pd.date_range("2026-07-01", "2026-11-30")]
    master_rows = [{"Date": "2026-10-27", "Code": "86970", "CoName": "A", "Mkt": "0111", "ProdCat": "011", "S33": "7200"}]
    source = {
        "schema": bot.CACHE_SCHEMA, "snapshot_id": "src_c", "status": "complete",
        "price_asof_date": "2026-10-27", "information_cutoff": "2026-10-27T18:30:00+09:00",
        "globals": {"calendar": store.put({"status": "complete", "rows": cal_days}),
                    "master": store.put({"status": "complete", "rows": master_rows})},
        "symbols": {"8697": {"complete": True}},
    }
    store.save_snapshot(source, promote=True)
    row_a = {"Code": "86970", "Date": "2026-10-26", "PubDate": "2026-10-27", "IssType": "2",
             "LongVol": 1000, "ShrtVol": 200, "LongNegVol": 400, "LongStdVol": 600,
             "ShrtNegVol": 50, "ShrtStdVol": 150, "LongVal": 1, "ShrtVal": 1,
             "LongNegVal": 1, "LongStdVal": 1, "ShrtNegVal": 1, "ShrtStdVal": 1}
    row_b = {**row_a, "ShrtVol": 999, "ShrtStdVol": 949}
    prev_ref = store.put(jq_margin.adapt_margin_bundle(
        {"status": "complete", "rows": [{**row_a, "Date": "2026-10-23", "PubDate": "2026-10-26"}],
         "collected_at": "2026-10-26T19:00:00+09:00"}, "86970"))
    jq_margin_workflow._save_snapshot(bot, store, {
        "schema": jq_margin_workflow.MARGIN_SNAPSHOT_SCHEMA, "snapshot_id": "ms_prev_c",
        "status": "complete", "source_snapshot_id": "src_c", "source_price_asof_date": "2026-10-26",
        "price_asof_date": "2026-10-26", "source_information_cutoff": "2026-10-26T18:30:00+09:00",
        "information_cutoff": "2026-10-26T19:00:00+09:00", "window_from": "2026-07-29", "window_to": "2026-10-26",
        "targets": {"8697": {"code": "8697", "api_code": "86970"}},
        "selected_codes": ["8697"], "pending_codes": [], "terminal_failed_codes": [],
        "calendar_ref": source["globals"]["calendar"], "calendar_status": "complete",
        "symbols": {"8697": {"api_code": "86970", "last_attempt_status": "complete", "margin_ref": prev_ref, "last_success_ref": prev_ref}},
    })

    class ConflictClient:
        def __init__(self):
            self.store = store

        def fetch(self, endpoint, params):
            rows = [row_a, row_b] if params.get("published_date") == "2026-10-27" else []
            return {"status": "complete", "endpoint": endpoint, "params": params, "rows": rows,
                    "collected_at": "2026-10-27T19:00:00+09:00"}

    snap = jq_margin_workflow.margin_refresh(
        bot, ConflictClient(), source_snapshot_id="src_c", max_retries=1, prefer_daily_diff=True)
    assert snap["status"] == "partial"
    assert snap["symbols"]["8697"]["adapter_status"] == "conflicting_rows"
    assert snap["terminal_failed_codes"] == ["8697"]


def test_score_snapshot_allows_historical_asof_replay_when_valuation_present(tmp_path):
    store = bot.Store(tmp_path / "cache")
    sessions = pd.bdate_range("2025-01-06", "2026-11-30")
    cal_rows = [{"Date": str(d.date()), "HolDiv": "1"} for d in sessions]
    topix_rows = [{"Date": str(d.date()), "C": 2700.0} for d in sessions]
    master_rows = [{"Date": "2026-11-30", "Code": "12340", "CoName": "Test", "S33": "5250", "Mkt": "0111", "ProdCat": "011"}]
    val_rows = [{"Date": "2026-11-30", "Code": "12340", "MktCap": 100000.0}]
    price_rows = [{"Code": "12340", "Date": str(d.date()), "O": 1000.0, "H": 1010.0, "L": 990.0,
                   "C": 1000.0, "Vo": 100000, "Va": 100_000_000.0, "AdjFactor": 1.0, "ExRT": "0", "MktCap": 100000.0}
                  for d in sessions]
    cutoff = "2026-12-01T12:00:00+09:00"
    snap = {
        "schema": bot.CACHE_SCHEMA, "snapshot_id": "s_replay", "status": "complete",
        "price_asof_date": "2026-11-30", "information_cutoff": cutoff,
        "globals": {
            "calendar": store.put({"status": "complete", "rows": cal_rows}),
            "topix": store.put({"status": "complete", "rows": topix_rows}),
            "master": store.put({"status": "complete", "rows": master_rows}),
            "valuation": store.put({"status": "complete", "rows": val_rows}),
        },
        "symbols": {
            "1234": {
                "complete": True,
                "prices": store.put({"status": "complete", "rows": price_rows}),
                "summary": store.put({"status": "complete", "rows": [{**annual_raw(2026), "Code": "12340"}]}),
                "earnings": store.put({"status": "complete", "rows": []}),
                "financial_checked_through": cutoff,
                "earnings_checked_through": cutoff,
            }
        },
    }
    records, _, meta = bot.score_snapshot(store, snap, bot.Config(), asof=dt.date(2026, 11, 27))
    assert meta["price_asof_date"] == "2026-11-27"
    assert len(records) == 1
    assert records[0]["market_cap_source"] == "jquants_daily"

