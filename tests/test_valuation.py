"""Independent pricing identities, input clocks and separation from A/B decisions."""
import csv
import datetime as dt
import hashlib
import json

import pytest

import JQuamtsScreeningBot as bot
import jq_valuation as model
from test_universe_integration import current_snapshot

CUT = dt.datetime(2026, 10, 27, 19, tzinfo=bot.JST)
AT = {"source": "fixture", "created_at": "2026-10-27T10:00:00Z"}
PATH = {"fcff_path": [-10, 40, 100], "net_debt": 300, "wacc": .09}
CAPITAL = {"tax_rate": .30, "opening_invested_capital": 500, "wacc": .09}


def stock(**kwargs):
    fy = [{"disclosed_at": f"{year}-05-15T16:00:00+09:00", "currency": "JPY",
           "net_income": income, "shareholders_equity": book,
           "operating_income": 100., "operating_cash_flow": 130, "investing_cash_flow": -outflow,
           "dividend_per_share": 0., "dividend_total": 0.}
          for year, book, income, outflow in [(2026, 1000, 90, 200), (2025, 900, 96, 40), (2024, 800, 80, 20)]]
    result = dict(code="1001", price=10., market_cap=1000., annual_comparable=True,
                  instrument_type="stock", model_scope="nonfinancial", annual_stale=False,
                  financial_history_audit=fy, information_cutoff=CUT.isoformat())
    result.update(kwargs)
    return result


def value(record, custom=None):
    cfg = model.settings({"years": 3, "overrides": {} if custom is None else {"1001": {**AT, **custom}}})
    return model.diagnose(record, cfg, CUT)


def test_investment_outflow_and_zero_dividend_do_not_force_zero_value():
    out = value(stock())
    assert out["valuation_methods"] == ["residual"]
    assert out["dividend_profile"] == "none" and out["ddm_price"] is None
    assert out["cash_value_status"] == "unstable_cash_flow"
    assert out["equity_book_per_share"] == 10.
    assert out["residual_roe"] == pytest.approx(.11)
    assert out["residual_price"] == pytest.approx((1000 + 30/1.08 + 20/1.08**2 + 10/1.08**3)/100)
    assert out["roic_wacc_spread"] is None
    assert out["adjusted_nav_per_share"] is None


@pytest.mark.parametrize("roe", [.04, .08, .12])
def test_residual_income_converges_to_book_at_the_cost_of_equity(roe):
    row = stock()
    for fy, opening in zip(row["financial_history_audit"], [900, 800]):
        fy["net_income"] = roe * opening
    out = value(row)
    assert out["residual_price"] == pytest.approx(10 + 10 * (roe - .08) * (
        1/1.08 + (2/3)/1.08**2 + (1/3)/1.08**3))


def test_flat_proxy_and_adjusted_nav_are_distinct_from_book_and_dividend_value():
    row = stock()
    row["financial_history_audit"][0]["investing_cash_flow"] = -30
    for fy in row["financial_history_audit"]:
        fy.update(dividend_per_share=.5, dps_adjusted=.5, dps_basis_status="verified", dividend_total=50.)
    out = value(row, {"asset_adjustment": -100})
    assert out["cash_value_basis"] == "flat_equity_proxy"
    assert out["cash_value_price"] == pytest.approx(100/.08/100)
    assert out["ddm_price"] == pytest.approx(.5/.08)
    assert out["adjusted_nav_per_share"] == 9.
    assert out["valuation_methods"] == ["ddm", "residual", "dcf"]


def test_explicit_fcff_can_be_negative_at_first_and_roic_uses_operating_income():
    out = value(stock(), {**PATH, **CAPITAL, "dividends": [0, 0, .5]})
    target = -10/1.09 + 40/1.09**2 + (100 + 101/.08)/1.09**3 - 300
    assert out["cash_value_price"] == pytest.approx(target / 100)
    assert out["cash_value_basis"] == "fcff_path"
    assert out["ddm_price"] == pytest.approx((.5 + .505/.07)/1.08**3)
    assert out["nopat"] == 70
    assert out["roic"] == pytest.approx(.14)
    assert out["roic_wacc_spread"] == pytest.approx(.05)
    assert out["valuation_created_at"] == AT["created_at"]


def test_financials_do_not_use_industrial_cash_or_return_on_invested_capital():
    out = value(stock(model_scope="financial"), {**PATH, **CAPITAL, "dividends": [0, .5, .6]})
    assert out["roic_status"] == out["cash_value_status"] == "financial_sector"
    assert out["valuation_methods"] == ["ddm", "residual"]
    assert out["cash_value_price"] is out["wacc"] is out["roic"] is None


def test_assumptions_after_cutoff_have_no_pricing_effect():
    later = value(stock(), {**PATH, **CAPITAL, "equity_cost": .12, "dividends": [5, 6, 7],
                            "created_at": "2026-10-27T19:00:01+09:00"})
    original = value(stock())
    assert later["valuation_override_status"] == "unavailable_as_of"
    for key in model.COLUMNS:
        if key not in {"valuation_warnings", "valuation_override_status"}:
            assert later[key] == original[key]


@pytest.mark.parametrize("status,changes", [
    ("missing_market_cap", {"market_cap": None}), ("stale_financials", {"annual_stale": True}),
    ("incomparable_history", {"annual_comparable": False}),
])
def test_no_false_residual_price(status, changes):
    out = value(stock(**changes))
    assert out["residual_status"] == status
    assert out["residual_price"] is None and out["valuation_status"] == "unavailable"


def test_future_disclosure_invalidates_valuation_and_missing_equity_has_no_asset_fallback():
    row = stock()
    row["financial_history_audit"][1]["disclosed_at"] = "2026-11-01T00:00:00+09:00"
    assert value(row)["valuation_status"] == "future_disclosure"
    row = stock()
    row["financial_history_audit"][0].update(shareholders_equity=None, net_assets=999999)
    result = value(row)
    assert result["equity_book_per_share"] is result["residual_price"] is None


@pytest.mark.parametrize("change", [
    {"years": True}, {"years": 0}, {"equity_cost": 0}, {"terminal_growth": .08}, {"other": 2},
    *[{"overrides": {"1001": entry}} for entry in [
        PATH, {**AT, "created_at": "2026-01-01"}, {**AT, "dividends": [1, 2]},
        {**AT, **PATH, "wacc": .01}, {**AT, **PATH, "fcff_path": [100, 5, 0]},
        {**AT, **CAPITAL, "opening_invested_capital": 0}, {**AT, **CAPITAL, "tax_rate": 1},
        {**AT, "asset_adjustment": float("nan")}, {**AT, "wacc": .08},
        {**AT, "net_debt": 30}, {**AT, "dividends": [1, -1, 2]},
    ]],
])
def test_valuation_configuration_is_validated_up_front(change):
    with pytest.raises(bot.DataError, match="VALUATION"):
        bot.Config(VALUATION={"years": 3, **change}).validate()


def test_score_isolation_new_run_and_offline_diagnostics(tmp_path, monkeypatch):
    store, snap = current_snapshot(tmp_path)
    baseline, stats, before = bot.score_snapshot(store, snap, bot.Config())
    cfg = bot.Config(VALUATION={"overrides": {"1001": {**AT, "dividends": [0, 0, 0, 4, 7], **CAPITAL}}})
    rows, updated, meta = bot.score_snapshot(store, snap, cfg)
    assert before["percentile_universe_id"] == meta["percentile_universe_id"]
    assert before["config_hash"] != meta["config_hash"]
    assert stats == updated
    for old, new in zip(baseline, rows):
        assert {k: v for k, v in old.items() if k not in model.COLUMNS} == {
            k: v for k, v in new.items() if k not in model.COLUMNS}
    output = tmp_path / "results"
    dest = bot.write_run(rows, updated, meta, output, run_id="model_test")
    manifest = json.loads((dest / "run_manifest.json").read_bytes())
    for filename in ["valuation.csv", "valuation.md", "financial_valuations.csv",
                     "screening_audit.json", "screening_audit.md"]:
        assert hashlib.sha256((dest / filename).read_bytes()).hexdigest() == manifest["outputs"][filename]
    assert "配当割引" in (dest / "report_registration_top10.md").read_text("utf-8")
    assert "Aの配点確認" in (dest / "report_registration_top10.md").read_text("utf-8")
    assert bot.single_from_run("1001", output)["ddm_method"] == "explicit"
    before = (output / "latest_run.json").read_bytes()
    monkeypatch.setattr(bot, "score_snapshot", lambda *a: pytest.fail("must not rescore"))
    monkeypatch.setattr(bot, "api_key_from_env_or_ini", lambda *a: pytest.fail("must stay offline"))
    args = bot.build_parser().parse_args(["--phase", "valuation", "--output-dir", str(output)])
    assert bot.dispatch(args, bot.Config(REVERSE_DCF={"enabled": False})) == 0
    path, = (output / "valuation").iterdir()
    audit = json.loads((path / "screening_audit.json").read_bytes())
    assert audit["overall"]["count"] == len(rows)
    assert audit["overall"]["reverse_dcf_ok"] == 0
    with (path / "valuation.csv").open(encoding="utf-8-sig") as stream:
        rec = next(r for r in csv.DictReader(stream) if r["code"] == "1001")
    assert rec["ddm_method"] != "explicit"
    assert rec["valuation_source"] == ""
    assert rec["reverse_dcf_status"] == "disabled"
    assert (output / "latest_run.json").read_bytes() == before
