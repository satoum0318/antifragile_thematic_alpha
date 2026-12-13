"""Frozen decisions, observed denominators and evidence cutoffs in the audit."""
import copy
import json
import math

import pytest

from jq_screening_audit import audit, markdown


CUTOFF = "2026-12-11T12:00:00+09:00"
META = {"code_version": "1.6.0", "registration_logic_version": "JQ-UNIVERSE-AB-2.1",
        "price_asof_date": "2026-12-10", "information_cutoff": CUTOFF,
        "run_id": "r_old", "run_status": "partial_universe"}


def row(dps=10., **changes):
    history = [{"currency": "JPY", "operating_cash_flow": 100, "investing_cash_flow": -50,
                "disclosed_at": f"{year}-06-30T13:00:00+09:00", "dividend_per_share": dps}
               for year in (2026, 2025, 2024)]
    return {"model_scope": "nonfinancial", "sector": "情報・通信業", "price": 10, "market_cap": 1000,
            "information_cutoff": CUTOFF, "financial_history_audit": history, "annual_comparable": True,
            "forward_guidance_disclosed": "2026-12-11T03:00:00Z", "guidance_target": "2027-03-31",
            "registration_margin_available_at": CUTOFF, "market_cap_ok": True, "liquidity_ok": True,
            "registration_a_inputs_complete": True, "registration_b_inputs_complete": False,
            "registration_a_eligible": True, "registration_b_eligible": False, **changes}


def test_frozen_decisions_separate_financial_and_actual_dps_from_forecasts():
    rows = [row(0, forecast_dividend_per_share=5., valuation_status="ok", reverse_dcf_status="unavailable"),
            row(None, dividend_status="無配", valuation_status="unavailable", book_price=300),
            row(10, registration_a_eligible=False, eligible_new_entry=True, reverse_dcf_status="ok"),
            row(50, model_scope="financial", sector="銀行業", valuation_status="ok"),
            row(30, model_scope="unknown", sector=None)]
    original = copy.deepcopy(rows)
    result = audit(rows, META)
    assert rows == original
    assert result["overall"]["count"] == 5
    assert result["overall"]["valuation_ok"] == 2
    assert result["overall"]["reverse_dcf_ok"] == 1
    assert result["scope"]["financial"]["count"] == result["scope"]["unknown"]["count"] == 1
    assert result["sectors"]["銀行業"]["valuation_ok"] == 1
    assert result["dividend"]["paid"]["a_eligible"] == 0
    assert result["dividend"]["unknown"]["valuation_ok"] == 0
    assert result["dividend"]["zero"]["valuation_ok"] == 1
    for section in ("dividend", "cash_flow", "size_liquidity"):
        assert sum(group["count"] for group in result[section].values()) == 3
    report = markdown(json.loads(json.dumps(result, allow_nan=False)))
    assert "JQ-UNIVERSE-AB-2.1" in report and "partial_universe" in report
    assert "再採点" in report and "単一時点" in report


@pytest.mark.parametrize("bad", [None, True, -1, math.inf, math.nan])
def test_missing_or_invalid_dividend_is_not_zero(bad):
    result = audit([row(bad)], META)
    assert result["dividend"]["unknown"]["count"] == 1
    assert result["dividend"]["zero"]["count"] == 0
    assert result["overall"]["valuation_ok_unknown"] == 1
    assert result["score_comparison"]["mean_delta"] is None
    json.dumps(result, allow_nan=False)


def test_cash_flow_covers_all_three_years_and_keeps_missing_values_separate():
    rows = [row() for _ in range(9)]
    rows[0]["market_cap"] = None
    rows[1]["financial_history_audit"].pop()
    rows[2]["financial_history_audit"][1]["currency"] = "USD"
    rows[3]["financial_history_audit"][1]["investing_cash_flow"] = None
    rows[3]["financial_history_audit"][0]["operating_cash_flow"] = -1
    rows[4]["financial_history_audit"][2].update(operating_cash_flow=0, investing_cash_flow=10)
    for n in range(1, 4):
        for fy in rows[5+n]["financial_history_audit"][-n:]:
            fy["investing_cash_flow"] = -100
    groups = audit(rows, META)["cash_flow"]
    assert len(groups) == 9
    assert all(group["count"] == 1 for group in groups.values())


def test_size_and_required_input_flags_do_not_hide_missing_evidence():
    records = [row(), row(market_cap_ok=False), row(liquidity_ok=False),
               row(market_cap_ok=False, liquidity_ok=False), row(market_cap_ok=None, liquidity_ok=False,
                   registration_a_inputs_complete=None, registration_b_eligible=1)]
    result = audit(records, META)
    assert all(group["count"] == 1 for group in result["size_liquidity"].values())
    counts = result["overall"]
    assert counts["a_complete"] == 4 and counts["a_complete_unknown"] == 1
    assert counts["b_complete"] == counts["b_eligible"] == 0
    assert counts["b_eligible_unknown"] == 1
    assert counts["both_pass"] == 1
    assert counts["both_pass_unknown"] == 1
    assert result["dividend_after_size"]["paid"]["count"] == 1


def test_overlapping_valuation_methods_and_mixed_source_versions_are_visible():
    rows = [row(valuation_status="ok", valuation_methods=["residual", "dcf"]),
            row(valuation_status="ok", valuation_methods=["residual"], code_version="1.7.0"),
            row(valuation_status="unavailable", valuation_methods=[], asset_status="book_only")]
    result = audit(rows, META)
    assert result["overall"]["valuation_ok"] == 2
    assert result["valuation_methods"]["residual"] == {"used": 2, "only": 1}
    assert result["valuation_methods"]["dcf"] == {"used": 1, "only": 0}
    assert result["source_mismatch_count"] == 1
    assert "残余利益 2件（1件）" in markdown(result)
    assert "要確認" in markdown(result)


def test_timing_uses_earlier_cutoff_and_selected_margin_and_counts_each_row_once():
    late = "2026-12-11T03:00:01Z"
    future = row(information_cutoff="2026-12-11T13:00:00+09:00",
                 forward_guidance_disclosed=late, registration_margin_diagnostic={"margin_available_at": late},
                 valuation_created_at=late)
    future["financial_history_audit"][1]["disclosed_at"] = late
    unknown = row(forward_guidance_disclosed=None, registration_margin_diagnostic={})
    unknown["financial_history_audit"][2]["disclosed_at"] = "2026-12-01"
    timing = audit([row(), future, unknown], META)["timing"]
    assert timing["future_count"] == timing["cutoff_mismatch_count"] == 1
    for key in ("annual", "guidance", "margin"):
        assert timing["checks"][key] == {"within": 1, "after": 1, "unknown": 1}
    assert timing["checks"]["valuation_created_at"] == {"within": 0, "after": 1, "unknown": 0}


def test_score_comparison_excludes_unpaired_values_and_separates_optional_inputs():
    rows = [row(registration_a_score_previous=10, registration_a_score=new,
                registration_a_score_missing_inputs=inputs)
            for new, inputs in [(12, []), (5, ["pbr", "pbr"]), (10+1e-12, []), (None, ["pbr", "fcf_yield"])]]
    result = audit(rows + [row(registration_a_score=99)], META)
    stats = result["score_comparison"]
    assert stats["paired"] == 3 and stats["mean_delta"] == pytest.approx(-1.)
    assert stats["decreased"] == stats["unchanged"] == stats["increased"] == 1
    assert stats["missing_inputs_recorded"] == 4 and stats["rows_with_missing_inputs"] == 2
    assert stats["missing_input_counts"] == {"pbr": 2, "fcf_yield": 1}
    assert "平均差（新−旧）は-1.00点" in markdown(result)


def test_empty_and_legacy_rows_do_not_invent_results():
    empty = audit([], {})
    assert empty["overall"]["count"] == 0
    assert "—" in markdown(empty)
    legacy = audit([{"sector": "A|B\nC", "eligible_new_entry": True}], {})
    assert legacy["overall"]["a_eligible"] == 0
    assert legacy["overall"]["a_eligible_unknown"] == 1
    assert "A\\|B C" in markdown(legacy)
