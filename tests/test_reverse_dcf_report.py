"""Reverse DCF is projected from stored results without scoring the candidates."""
import copy

import pytest

from jq_universe_report import markdown_report
from test_universe_report import candidate, metadata


def _diagnosis(**overrides):
    data = dict(status="ok", basis="equity_proxy", base_cash_flow=2_500_000_000, years=5,
                discount_rate=.09, terminal_growth=.01, implied_growth=.073, forecast_growth=.10,
                growth_gap=.027, historical_growth=-.04, implied_growth_low_rate=.05,
                implied_growth_high_rate=.096)
    return {"reverse_dcf_" + key: value for key, value in {**data, **overrides}.items()}


def test_reverse_dcf_is_visible_in_both_routes_and_references_without_reordering():
    both = {**candidate("1234", b="eligible", b_score=72), **_diagnosis()}
    reference = {**candidate("4567", a="hold", b="hold"), "registration_b_reference_candidate": True,
                 "registration_b_reference_score": 58,
                 **_diagnosis(basis="fcff", discount_rate=.085, forecast_growth=.06, growth_gap=-.013,
                              historical_growth=None, forecast_price=1234.56)}
    lower = {**candidate("9999", a_score=43), **_diagnosis(growth_gap=1.)}
    rows = [lower, reference, both]
    before = copy.deepcopy(rows)
    report = markdown_report(rows, metadata(), top=1)
    assert rows == before
    assert "9999" not in report
    a, b = report.split("## B：")
    ref, formal_b = b.split("### 正式なB適格候補")
    for section in (a, ref, formal_b):
        assert "逆DCF" in section and "採点・順位" in section
        assert "予測−要求" in section
        assert "割引率−1" in section and "＋1ポイント" in section
        assert "5年" in section and "1.0%" in section
        assert "5.0% / 9.6%" in section
    for section in (a, formal_b):
        assert "2,500,000,000円" in section and "9.0%" in section
        assert "株主資本コスト" in section and "純借入ゼロ" in section
        assert "営業CF＋投資CF" in section and "中央値" in section
        assert "7.3%|10.0%|+2.7ポイント|-4.0%" in section
        assert "FCFF" not in section and "参考株価" not in section
    assert "FCFF" in ref and "純有利子負債" in ref and "WACC" in ref
    assert "8.5%" in ref and "7.3%|6.0%|-1.3ポイント" in ref
    assert "個別予測に基づく参考株価" in ref and "1,234.56円" in ref
    assert "純借入ゼロ" not in ref and "2年CAGR" not in ref


def test_missing_forecast_does_not_use_historical_growth_or_screening_guidance():
    row = {**candidate("1111"), **_diagnosis(forecast_growth=None, growth_gap=None, forecast_price=4567.,
                                             implied_growth_low_rate=None, implied_growth_high_rate=0.)}
    md = markdown_report([row], metadata())
    assert "7.3%|未設定|未評価|-4.0%|未評価 / 0.0%" in md
    assert "2年CAGR" in md and "予測" in md
    assert "参考株価" not in md and "4,567" not in md


def test_price_requires_a_forecast_and_a_gap_including_zero():
    a = {**candidate("1111"), **_diagnosis(implied_growth=0., forecast_growth=0., growth_gap=0.,
                                           forecast_price=555.25)}
    b = {**candidate("2222"), **_diagnosis(growth_gap=None, forecast_price=888.88)}
    md = markdown_report([a, b], metadata())
    assert "555.25円" in md and "888.88円" not in md
    assert "0.0%|0.0%|+0.0ポイント" in md


def test_nonpositive_equity_has_a_reason_instead_of_a_negative_price():
    row = {**candidate("1111"), **_diagnosis(basis="fcff", forecast_price_status="nonpositive_equity")}
    assert "試算した株主価値が0以下" in markdown_report([row], metadata())


@pytest.mark.parametrize("status,reason", [
    ("out_of_scope", "評価対象外"), ("missing_market_cap", "時価総額"),
    ("stale_financials", "財務情報が古い"), ("incomparable_history", "比較可能な財務履歴"),
    ("missing_cash_flow", "キャッシュフローが不足"), ("unstable_cash_flow", "キャッシュフローが不安定"),
    ("invalid_target", "評価対象額"), ("out_of_range", "探索範囲"),
    ("unavailable_as_of", "情報締切"), ("missing_price", "株価"), ("invalid_inputs", "入力値"),
])
def test_unavailable_diagnostics_explain_reason_without_displaying_stale_values(status, reason):
    row = {**candidate("1111"), **_diagnosis(status=status)}
    md = markdown_report([row], metadata())
    assert "逆DCF" in md and "未評価" in md
    assert reason in md and status not in md
    assert "2,500,000,000円" not in md and "+2.7ポイント" not in md


def test_legacy_runs_and_diagnostics_below_the_display_cutoff_add_nothing():
    row = candidate("1111")
    lower = candidate("2222", a_score=40.)
    original = markdown_report([row, lower], metadata(), top=1)
    assert "逆DCF" not in original
    lower.update(_diagnosis())
    assert markdown_report([row, lower], metadata(), top=1) == original
    row.update(_diagnosis(status="disabled"))
    assert markdown_report([row, lower], metadata(), top=1) == original
