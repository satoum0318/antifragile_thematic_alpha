"""Financial and recommendation regressions using the maintained helpers."""
import datetime as dt

import pandas as pd
import pytest

import JQuamtsScreeningBot as bot


def annual_raw(year, shares=200_000_000, dps=60.0):
    return {"Code": "99990", "DiscDate": f"{year}-05-15", "DiscTime": "15:00:00",
            "DiscNo": str(year), "DocType": "FYFinancialStatements_Consolidated_JP",
            "CurPerType": "FY", "CurPerSt": f"{year-1}-04-01", "CurPerEn": f"{year}-03-31",
            "CurFYSt": f"{year-1}-04-01", "CurFYEn": f"{year}-03-31",
            "ShOutFY": shares, "DivAnn": dps, "DivTotalAnn": 13_000_000_000,
            "NP": 31_000_000_000, "CFO": 33_000_000_000, "ShEq": 5_000_000_000,
            "Eq": 5_000_000_000, "TA": 10_000_000_000, "CashEq": 1_000_000_000}


def statements_and_history(rows):
    statements = [bot.normalize_statement(row, "9999", bot.Config()) for row in rows]
    return statements, bot.annual_history(statements)


def action_frame():
    return pd.DataFrame({"AdjFactor": 1.0, "ExRT": "0"},
                        index=pd.bdate_range("2021-03-31", "2026-06-30"))


def test_verified_split_adjusts_shares_but_dps_requires_its_own_basis():
    rows = [annual_raw(2026, 205_624_838, 68), annual_raw(2025, 208_624_838, 63),
            annual_raw(2024, 213_624_838, 120), annual_raw(2023, 109_812_419, 102),
            annual_raw(2022, 116_812_419, 96)]
    _, history = statements_and_history(rows)
    frame = action_frame()
    frame.loc[pd.Timestamp("2024-03-29"), ["AdjFactor", "ExRT"]] = [0.5, "1"]
    asof = dt.date(2026, 6, 30)

    assert bot.share_factor(frame, dt.date(2023, 3, 31), asof) == (2.0, "verified_split_factors")
    bot.adjust_financial_shares(history, frame, asof, bot.Config(), "9999")
    assert [r["shares_adjusted"] for r in history] == [205_624_838, 208_624_838, 213_624_838,
                                                       219_624_838, 233_624_838]
    assert history[2]["dps_adjusted"] is None
    assert bot.shareholder_quality(history)["shareholder_return_score"] is None

    overrides = {str(r["period_end"]): {"source": "synthetic verified dividend basis",
                  "asof": str(asof), "dps_factor_to_asof": 0.5} for r in history[2:]}
    cfg = bot.Config(per_share_basis_overrides={"9999": overrides})
    bot.adjust_financial_shares(history, frame, asof, cfg, "9999")
    assert [r["dps_adjusted"] for r in history] == [68, 63, 60, 51, 48]
    quality = bot.shareholder_quality(history)
    assert quality["shareholder_return_components"]["share_decrease_consistency"] == 1.0
    assert quality["shareholder_return_components"]["dividend_credibility"] > 0.85
    assert quality["shareholder_return_score"] > 70


def test_event_free_share_and_dividend_bases_are_unchanged():
    rows = [annual_raw(2026, 6_884_244_856, 7.3), annual_raw(2025, 7_154_182_647, 7),
            annual_raw(2024, 7_637_068_986, 5.56), annual_raw(2023, 7_633_501_686, 5.56)]
    _, history = statements_and_history(rows)
    bot.adjust_financial_shares(history, action_frame(), dt.date(2026, 6, 30), bot.Config(), "9999")
    assert [r["share_adjustment_factor"] for r in history] == [1.0] * 4
    assert [r["shares_adjusted"] for r in history] == [r["ShOutFY"] for r in rows]
    assert [r["dps_adjusted"] for r in history] == [r["DivAnn"] for r in rows]
    assert bot.shareholder_quality(history)["shareholder_return_components"]["share_decrease_consistency"] == 1.0


def test_forward_guidance_requires_explicit_matching_next_fiscal_period():
    row = {**annual_raw(2026), "NP": 1000, "NxFNp": 1200,
           "NxtFYSt": "2026-04-01", "NxtFYEn": "2027-03-31"}
    statements, history = statements_and_history([row])
    good = bot.guidance(statements, history)
    assert good["forecast_net_income"] == 1200
    assert good["forward_np_change"] == pytest.approx(0.2)
    assert good["guidance_status"] == "valid"
    assert good["guidance_target"] == "2027-03-31"
    assert good["forward_guidance_warning"] is None

    for bad_period in ({"NxtFYSt": None, "NxtFYEn": None},
                       {"NxtFYSt": "2025-04-01", "NxtFYEn": "2026-03-31"}):
        statements, history = statements_and_history([{**row, **bad_period}])
        rejected = bot.guidance(statements, history)
        assert rejected["forecast_net_income"] is None
        assert rejected["guidance_status"] == "rejected_period"
        assert rejected["forward_guidance_warning"] == "forward_period_mismatch_or_unknown"


def test_forward_guidance_does_not_fall_back_to_stale_or_withdrawn_forecasts():
    stale_quarter = {**annual_raw(2026), "DiscDate": "2026-02-02", "CurPerType": "3Q",
                     "DocType": "3QFinancialStatements_Consolidated_JP", "CurPerEn": "2025-12-31",
                     "FNP": 900}
    statements, history = statements_and_history([stale_quarter, {**annual_raw(2026), "NP": 1000}])
    assert bot.guidance(statements, history)["forecast_net_income"] is None

    valid = {**annual_raw(2026), "NxFNp": 1200, "NxtFYSt": "2026-04-01", "NxtFYEn": "2027-03-31"}
    revision = {**valid, "DiscDate": "2026-06-01", "DiscNo": "latest",
                "DocType": "EarnForecastRevision_Consolidated_JP", "CurPerType": "1Q",
                "CurFYSt": "2026-04-01", "CurFYEn": "2027-03-31", "FNP": None}
    statements, history = statements_and_history([valid, revision])
    result = bot.guidance(statements, history)
    assert result["guidance_status"] == "ambiguous"
    assert result["forecast_net_income"] is None
    revision["ForecastWithdrawn"] = True
    statements, history = statements_and_history([valid, revision])
    assert bot.guidance(statements, history)["guidance_status"] == "withdrawn"


def interim(year, quarter, disc_date, disc_no, **changes):
    ends = {1: "06-30", 2: "09-30", 3: "12-31"}
    return {**annual_raw(year), "DocType": f"{quarter}QFinancialStatements_Consolidated_JP",
            "DiscNo": disc_no, "DiscDate": disc_date, "CurPerType": f"{quarter}Q",
            "CurPerSt": f"{year}-04-01", "CurPerEn": f"{year}-{ends[quarter]}",
            "CurFYSt": f"{year}-04-01", "CurFYEn": f"{year+1}-03-31", **changes}


def test_revision_uses_previous_instant_and_only_the_comparable_scope():
    annual = {**annual_raw(2026), "NP": 26772}
    prior = interim(2026, 1, "2026-08-05", "prior", FNP=27300)
    current = interim(2026, 2, "2026-11-11", "latest-statement", FNP=30000)
    same = {**current, "DiscNo": "latest-revision", "DocType": "EarnForecastRevision", "FNCNP": 29700}
    for row in (same, {**same, "FNP": ""}):
        statements, history = statements_and_history([annual, prior, row, current])
        result = bot.guidance(statements, history)
        assert result["forecast_net_income"] == 30000
        assert result["forward_np_change"] == pytest.approx(30000 / 26772 - 1)
        assert result["forecast_revision_rate"] == pytest.approx(30000 / 27300 - 1)
        assert result["previous_guidance_disclosed"] == "2026-08-05T15:00:00+09:00"

    # Same day, a distinct instant reaffirms the same amount: exactly zero.
    repeated = {**same, "DiscTime": "15:01:00", "DiscNo": "later"}
    statements, history = statements_and_history([annual, prior, current, same, repeated])
    assert bot.guidance(statements, history)["forecast_revision_rate"] == 0


@pytest.mark.parametrize("changes", [{"FNP": 990}, {"FNP": "", "ForecastWithdrawn": True}])
def test_conflicting_same_time_forecasts_are_ambiguous_regardless_of_document_order(changes):
    actual = annual_raw(2026)
    release = interim(2026, 2, "2026-10-31", "a", FNP=1000)
    conflict = {**release, "DocType": "EarnForecastRevision", "DiscNo": "z", **changes}
    for rows in ([release, conflict], [conflict, release]):
        statements, history = statements_and_history([actual, *rows])
        result = bot.guidance(statements, history)
        assert result["forecast_net_income"] is None
        assert result["guidance_status"] == "ambiguous"


def test_new_guidance_after_withdrawal_has_no_prior_numeric_baseline():
    prior = interim(2026, 1, "2026-08-05", "a", FNP=27300)
    withdrawn = {**prior, "DiscNo": "b", "DiscDate": "2026-09-15",
                 "DocType": "EarnForecastRevision", "ForecastWithdrawn": True}
    current = interim(2026, 2, "2026-11-11", "c", FNP=30000)
    statements, history = statements_and_history([annual_raw(2026), prior, withdrawn, current])
    result = bot.guidance(statements, history)
    assert result["forecast_net_income"] == 30000
    assert result["forecast_revision_rate"] is None


@pytest.mark.parametrize("replacement,active,source", [("", True, "original"), ("false", False, "correction")])
def test_partial_correction_updates_comparability_only_when_explicit(replacement, active, source):
    original = {**annual_raw(2025), "DiscNo": "original", "MatChgSub": "true"}
    corrected = {**original, "DiscNo": "correction", "DiscDate": "2025-05-16", "MatChgSub": replacement}
    _, history = statements_and_history([original, annual_raw(2026), corrected])
    assert ("MatChgSub" in history[1]["comparability_flags"]) == active
    assert history[1]["field_sources"]["MatChgSub"] == source
    # v1.5.0: MatChgSub/SigChgInC are tracked as audit warnings, not hard consecutive blockers
    assert bot.consecutive(history, 2) is True
    assert ("MatChgSub" in bot.consolidation_scope_flags(history, 2)) == active


def test_new_annual_accounting_basis_does_not_inherit_old_figures_flags_or_sources():
    jp = {**annual_raw(2026), "DiscNo": "jp", "OP": 100, "OdP": 120, "MatChgSub": "true"}
    ifrs = {**jp, "DocType": "FYFinancialStatements_Consolidated_IFRS",
            "DiscDate": "2026-06-15", "DiscNo": "ifrs", "OP": 130, "OdP": "",
            "MatChgSub": "", "SigChgInC": "true"}
    correction = {**ifrs, "DiscDate": "2026-06-16", "DiscNo": "ifrs-correction",
                  "OP": "", "NP": 125, "SigChgInC": ""}
    _, history = statements_and_history([correction, jp, ifrs])
    row = history[0]
    assert row["operating_income"] == 130 and row["field_sources"]["operating_income"] == "ifrs"
    assert row["net_income"] == 125 and row["field_sources"]["net_income"] == "ifrs-correction"
    assert row["ordinary_income"] is None and "ordinary_income" not in row["field_sources"]
    assert row["comparability_flags"] == ["SigChgInC"]
    assert row["field_sources"]["SigChgInC"] == "ifrs" and "MatChgSub" not in row["field_sources"]
    assert (row["first_disclosed_at"].date(), row["first_disclosure_number"]) == (dt.date(2026, 5, 15), "jp")
    assert (row["basis_first_disclosed_at"].date(), row["basis_first_disclosure_number"]) == (dt.date(2026, 6, 15), "ifrs")


def test_interim_restatement_cannot_fill_missing_ifrs_op_from_japanese_gaap():
    annual = {**annual_raw(2026), "DocType": "FYFinancialStatements_Consolidated_IFRS"}
    prior = interim(2025, 2, "2025-10-30", "prior-ifrs", OP=100, DocType="2QFinancialStatements_Consolidated_IFRS")
    jp = interim(2026, 2, "2026-10-30", "latest-jp", OP=150)
    ifrs = {**jp, "DiscDate": "2026-11-15", "DiscNo": "latest-ifrs",
            "DocType": "2QFinancialStatements_Consolidated_IFRS", "OP": ""}
    statements, history = statements_and_history([annual, prior, jp, ifrs])
    result = bot.interim_operating_growth(statements, history[0])
    assert result["interim_op_income_yoy_pct"] is None
    assert result["interim_comparison_status"] == "profit_or_positive_baseline_unavailable"


def test_latest_interim_matches_elapsed_fiscal_period_and_cutoff():
    prior = interim(2025, 2, "2025-10-30", "prior", OP=3635)
    current = interim(2026, 2, "2026-10-30", "current", OP=6323)
    future = {**current, "DiscNo": "future", "DiscDate": "2026-12-10", "OP": 7777}
    for changed in ({}, {"DocType": "2QFinancialStatements_NonConsolidated_JP"},
                    {"CurPerSt": "2025-05-01"}, {"OP": 0}):
        rows = [annual_raw(2026), {**prior, **changed}, current, future]
        statements, _ = bot.normalize_statements(rows, "99990", "9999",
                                                  bot.timestamp("2026-11-25T12:00:00+09:00"), bot.Config())
        result = bot.interim_operating_growth(statements, bot.annual_history(statements)[0])
        assert result["interim_period_end"] == "2026-09-30"
        if changed:
            assert result["interim_op_income_yoy_pct"] is None
            assert result["interim_comparison_status"] != "comparable"
        else:
            assert result["interim_op_income_yoy_pct"] == pytest.approx((6323 / 3635 - 1) * 100)
            assert result["interim_comparison_status"] == "comparable"
    # MatChgSub is preserved as an audit warning rather than blocking interim growth calculation
    rows = [annual_raw(2026), {**prior, "MatChgSub": "true"}, current, future]
    statements, _ = bot.normalize_statements(rows, "99990", "9999",
                                              bot.timestamp("2026-11-25T12:00:00+09:00"), bot.Config())
    result = bot.interim_operating_growth(statements, bot.annual_history(statements)[0])
    assert result["interim_op_income_yoy_pct"] == pytest.approx((6323 / 3635 - 1) * 100)
    assert result["interim_consolidation_scope_flags"] == ["MatChgSub"]


def recommendation_input(**changes):
    return {"fundamental_edge_score": 60.0, "ma200_state": "ma200_reclaim",
            "distance_from_ma200": 0.02, "candidate_lane": "ma200_reclaim_core",
            "data_review_level": "none", "forward_np_change": 0.05,
            "earnings_quality_flag": "ok", "accounting_risk": "clean",
            "governance_status": "unknown", "shareholder_return_score": 50,
            "shareholder_return_coverage": 1.0, **changes}


def test_recommendation_prefers_quality_over_favorable_entry_alone():
    quality = bot.recommendation(recommendation_input(fundamental_edge_score=87,
                                  ma200_state="above_ma200_extended", candidate_lane="extended_above_ma200"))
    entry = bot.recommendation(recommendation_input(fundamental_edge_score=58))
    assert quality["entry_score_raw"] - 87 < entry["entry_score_raw"] - 58
    assert quality["recommendation_score"] > entry["recommendation_score"]


def test_recommendation_penalizes_accounting_watch_and_missing_forward():
    clean = bot.recommendation(recommendation_input())
    watch = bot.recommendation(recommendation_input(forward_np_change=None,
                                  accounting_risk="watch", shareholder_return_score=90))
    assert watch["recommendation_adjustments"]["forward_missing"] == -6
    assert watch["recommendation_adjustments"]["accounting_risk"] == -10
    assert watch["recommendation_adjustments"]["shareholder_return"] == 3
    assert clean["recommendation_score"] - watch["recommendation_score"] == pytest.approx(13)
