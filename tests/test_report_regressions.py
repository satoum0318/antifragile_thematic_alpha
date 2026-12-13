"""The Markdown report must explain the exact evidence used by each route."""
import copy

import pytest

from jq_universe import evaluate
from jq_universe_report import markdown_report
from test_universe_engine import candidate
from test_universe_report import metadata


@pytest.mark.parametrize(("changes", "forecast", "revision"), [
    ({"forecast_revision_rate": .12}, "25.0%（純利益）", "純利益 12.0%（成長点補正）"),
    ({"forward_op_change": .35, "forecast_revision_rate": .12, "forecast_op_revision_rate": -.02},
     "35.0%（営業利益）", "営業利益 -2.0%（成長点補正）"),
    ({"forecast_net_income": 200, "forecast_operating_income": 100, "forward_np_change": .85,
      "forward_op_change": .20, "forecast_revision_rate": .12},
     "20.0%（営業利益・特別利益補正）", "|補正なし|"),
])
def test_report_displays_selected_growth_and_adjustments_from_frozen_evidence(changes, forecast, revision):
    row = candidate(interim_op_income_yoy_pct=33., **changes)
    row.update(evaluate(row))
    # The displayed adoption basis must survive changes to the raw observations.
    row.update(forward_np_change=.88, forward_op_change=.77, forecast_revision_rate=.66,
               forecast_op_revision_rate=.55, interim_op_income_yoy_pct=44.)
    before = copy.deepcopy(row)
    report = markdown_report([row], metadata())
    assert row == before
    for lane in report.split("## A：")[1].split("## B："):
        assert "採点用予想成長率 " + forecast in lane
        assert revision in lane
        assert "33.0%（成長点補正）" in lane
    assert "会社予想純利益・前期実績比（採点）" not in report
    assert "直近累計営業利益・前年同期比（参考）" not in report


def test_reference_uses_route_b_price_and_standardized_short_evidence():
    row = candidate(ma200_state="above_ma200_extended", above_ma200_extended=True,
                    distance_from_ma200=.22, margin_short_std=50_000, margin_short_neg=450_000,
                    margin_general_short_pct=90., margin_std_short_to_volume_20bd=.10,
                    margin_short_to_volume_20bd=1., margin_short_change_20bd_pct=200.,
                    margin_std_short_change_20bd_pct=-5., margin_std_short_change_20bd_vol=-2500)
    row["margin_metric_states"].update({key: "available" for key in (
        "margin_short_std", "margin_short_neg", "margin_general_short_pct",
        "margin_std_short_to_volume_20bd", "margin_std_short_change_20bd_pct")})
    row.update(evaluate(row))
    assert row["registration_b_reference_candidate"]
    assert row["registration_price_state"] == "overheated_wait"
    report = markdown_report([row], metadata())
    assert "|上昇継続|制度売残 50,000株|0.10|20営業日 -5.0%|" in report
    assert "制度売 -2,500株（-5.0%）" in report
    assert "500,000株（制度売 50,000株）" in report


def test_short_coverage_notice_and_breakdown_mismatch_are_explained_in_japanese():
    row = candidate(short_report_coverage_complete=False, short_report_observed_ratio_sum=.061,
                    short_report_active_holders=4)
    row["margin_metric_reasons"]["margin_general_short_pct"] = "general_short_exceeds_total"
    row.update(evaluate(row))
    meta = metadata()
    meta["institutional_short_coverage"] = {"complete_count": 3, "unverified_count": 2}
    report = markdown_report([row], meta)
    assert "機関空売りの履歴未確認は2件" in report
    assert "機関空売りによる保留・加点を停止" in report
    assert "機関空売りの履歴未確認（保留・加点に使用せず）" in report
    assert "6.1%" not in report and "(4社)" not in report
    assert "信用売残の総数と一般・制度の内訳が不一致" in report
    meta["institutional_short_coverage"]["unverified_count"] = 0
    assert "機関空売りの履歴未確認は" not in markdown_report([row], meta)
