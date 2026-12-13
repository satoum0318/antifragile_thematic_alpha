"""Reverse DCF equations, point-in-time settings and offline output isolation."""
import csv
import datetime as dt
import json
from dataclasses import asdict

import pytest

import JQuamtsScreeningBot as bot
import jq_reverse_dcf as dcf
from test_universe_integration import current_snapshot


CUTOFF = dt.datetime(2026, 10, 27, 19, tzinfo=bot.JST)
SOURCE = {"source": "synthetic", "created_at": "2026-10-27T10:00:00Z"}
FCFF = {**SOURCE, "basis": "fcff", "fcff": 10e9, "net_debt": 0, "wacc": .08}


def stock(**changes):
    return dict({
        "code": "1001", "price": 1000, "market_cap": 200e9, "model_scope": "nonfinancial",
        "instrument_type": "stock", "annual_comparable": True, "annual_stale": False,
        "financial_history_audit": [
            {"operating_cash_flow": cf + 1e9, "investing_cash_flow": -1e9, "currency": "JPY"}
            for cf in (12.1e9, 35e9, 10e9)
        ],
    }, **changes)


def diagnose(record, override=None, **options):
    cfg = dcf.settings({**options, "overrides": {} if override is None else {"1001": override}})
    return {k.removeprefix("reverse_dcf_"): v for k, v in dcf.diagnose(record, cfg, CUTOFF).items()}


def pv(base, growth, rate, terminal, years):
    flows = [base * (1 + growth) ** n for n in range(1, years + 1)]
    discounted = sum(flow / (1 + rate) ** n for n, flow in enumerate(flows, 1))
    return discounted + flows[-1] * (1 + terminal) / (rate - terminal) / (1 + rate) ** years


@pytest.mark.parametrize("years", [1, 5, 30])
@pytest.mark.parametrize("growth", [-.5, 0, .08, .4, 1.2])
def test_inverse_round_trip_including_negative_growth_and_growth_equal_to_rate(years, growth):
    target = pv(1e10, growth, .08, .01, years)
    assert dcf.implied_growth(1e10, target, .08, .01, years) == pytest.approx(growth, abs=1e-12)


def test_worked_example_and_constant_perpetuity():
    row = diagnose(stock(), FCFF)
    assert row["status"] == "ok"
    assert row["implied_growth"] == pytest.approx(.08699599251561685)
    assert row["implied_growth_low_rate"] < row["implied_growth"] < row["implied_growth_high_rate"]
    assert row["historical_growth"] is None
    assert dcf.implied_growth(100, 101 / .07, .08, .01, 5) == pytest.approx(.01)


@pytest.mark.parametrize("debt", [20e9, -15e9])
def test_net_debt_flows_in_opposite_directions_in_reverse_and_forward_equations(debt):
    record = stock(market_cap=200e9 - debt, financial_history_audit=[])
    row = diagnose(record, {**FCFF, "net_debt": debt, "forecast_growth": .12})
    assert row["target_value"] == 200e9
    assert row["growth_gap"] == pytest.approx(.12 - .08699599251561685)
    equity = pv(10e9, .12, .08, .01, 5) - debt
    assert row["forecast_price"] == pytest.approx(1000 * equity / record["market_cap"])
    assert row["source"] == "synthetic"
    assert row["created_at"] == SOURCE["created_at"]


def test_proxy_normalizes_three_years_and_does_not_invent_a_forecast():
    record = stock(forward_np_change=.99, net_cash_proxy=-2e12, market_cap_ok=False)
    row = diagnose(record)
    assert row["basis"] == "equity_proxy" and row["target_value"] == record["market_cap"]
    assert row["base_cash_flow"] == 12.1e9 and row["net_debt"] is None
    assert row["historical_growth"] == pytest.approx(.1)
    assert row["forecast_growth"] is row["growth_gap"] is row["forecast_price"] is None
    forecast = diagnose(record, {**SOURCE, "forecast_growth": 0, "equity_cost": .09}, years=7)
    assert forecast["discount_rate"] == .09 and forecast["years"] == 7
    assert forecast["growth_gap"] == pytest.approx(-forecast["implied_growth"])
    assert forecast["forecast_price"] == pytest.approx(1000 * pv(12.1e9, 0, .09, .01, 7) / 200e9)


def test_excludes_later_assumptions_even_one_second_after_cutoff():
    row = diagnose(stock(), {**FCFF, "created_at": "2026-10-27T19:00:01+09:00", "forecast_growth": .4})
    assert row.pop("status") == "unavailable_as_of"
    assert all(value is None for value in row.values())


@pytest.mark.parametrize("change,status", [
    ({"model_scope": "financial"}, "out_of_scope"),
    ({"instrument_type": "non_stock"}, "out_of_scope"),
    ({"price": 0}, "missing_price"),
    ({"market_cap": float("nan")}, "missing_market_cap"),
    ({"common_issues": ["financial_collection_stale"]}, "stale_financials"),
    ({"annual_stale": True}, "stale_financials"),
    ({"annual_comparable": False}, "incomparable_history"),
    ({"financial_history_audit": []}, "incomparable_history"),
    ({"market_cap": 1e25}, "out_of_range"),
])
def test_ineligible_rows_are_explained_without_boundary_clamping(change, status):
    row = diagnose(stock(**change))
    assert row["status"] == status and row["implied_growth"] is None


@pytest.mark.parametrize("change,status", [
    ({"currency": "USD"}, "incomparable_history"),
    ({"investing_cash_flow": None}, "missing_cash_flow"),
    ({"operating_cash_flow": 0, "investing_cash_flow": 5e9}, "unstable_cash_flow"),
    ({"operating_cash_flow": 1e9}, "unstable_cash_flow"),
])
def test_each_period_must_be_usable(change, status):
    record = stock()
    record["financial_history_audit"][1].update(change)
    assert diagnose(record)["status"] == status


def test_terminal_spread_and_nonpositive_ev_are_not_silently_adjusted():
    row = diagnose(stock(), equity_cost=.07, terminal_growth=.06)
    assert row["status"] == "ok" and row["implied_growth_low_rate"] is None
    assert diagnose(stock(), {**FCFF, "net_debt": -200e9})["status"] == "invalid_target"
    assert diagnose(stock(), enabled=False)["status"] == "disabled"


def test_nonpositive_forecast_equity_has_a_distinct_reason_without_hiding_the_implied_rate():
    row = diagnose(stock(), {**FCFF, "net_debt": 1e11, "forecast_growth": -.5})
    assert row["status"] == "ok" and row["implied_growth"] is not None
    assert row["forecast_price"] is None and row["forecast_price_status"] == "nonpositive_equity"


def test_malformed_history_does_not_abort_an_offline_run():
    assert diagnose(stock(financial_history_audit=[{}, None, {}]))["status"] == "invalid_inputs"


@pytest.mark.parametrize("settings", [
    [], {"years": True}, {"years": 31}, {"years": 0}, {"terminal_growth": .08},
    {"enabled": 1}, {"equity_cost": 8}, {"equity_cost": float("inf")}, {"wacc": .09},
    {"overrides": {"10010": FCFF}},
    *[{"overrides": {"1001": entry}} for entry in [
        {"forecast_growth": .12}, {**FCFF, "created_at": "2026-10-27"}, {**FCFF, "source": "  "},
        {**FCFF, "wacc": .01}, {**FCFF, "fcff": -1}, {**FCFF, "forecast_growth": -1},
        {**FCFF, "net_debt": None}, {**FCFF, "equity_cost": .1}, {**SOURCE, "net_debt": 0},
    ]],
])
def test_invalid_configuration_rejected_before_analysis(settings):
    with pytest.raises(bot.DataError, match="REVERSE_DCF"):
        bot.Config(REVERSE_DCF=settings).validate()


def test_config_json_and_environment_are_not_part_of_collection_identity(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text('{"REVERSE_DCF": {"years": 4}}', encoding="utf-8")
    monkeypatch.delenv("REVERSE_DCF", raising=False)
    cfg = bot.Config.load(path)
    assert cfg.REVERSE_DCF["years"] == 4
    monkeypatch.setenv("REVERSE_DCF", '{"years": 9}')
    other = bot.Config.load(path)
    assert other.REVERSE_DCF["years"] == 9
    assert other.screening_inputs() == cfg.screening_inputs()
    assert "REVERSE_DCF" not in cfg.screening_inputs()
    assert bot.digest(asdict(cfg)) != bot.digest(asdict(other))
    monkeypatch.setenv("REVERSE_DCF", 'not json')
    with pytest.raises(bot.DataError, match="Invalid JSON in REVERSE_DCF"):
        bot.Config.load(path)


def test_screening_isolation_and_replay_saved_results(tmp_path, monkeypatch):
    store, snap = current_snapshot(tmp_path)
    item = snap["symbols"]["1002"]
    bundle = store.get(item["summary"])
    for row in bundle["rows"]:
        row["CFI"] = -2e9
    # A later restatement must not change the audited inputs used for the proxy.
    bundle["rows"].append({**bundle["rows"][-1], "DiscNo": "future", "DiscDate": "2026-10-28", "CFI": -1e15})
    item["summary"] = store.put(bundle)
    cfg = bot.Config(REVERSE_DCF={"overrides": {"1001": FCFF}})
    rows, stats, meta = bot.score_snapshot(store, snap, cfg)
    off, off_stats, off_meta = bot.score_snapshot(store, snap, bot.Config(REVERSE_DCF={"enabled": False}))
    assert stats == off_stats
    assert meta["percentile_universe_id"] == off_meta["percentile_universe_id"]
    def original(items):
        return [{k: v for k, v in r.items() if not k.startswith("reverse_dcf_")} for r in items]
    assert original(rows) == original(off)
    assert meta["reverse_dcf"]["status_counts"] == {"ok": 2, "missing_cash_flow": 3}
    proxy = next(r for r in rows if r["code"] == "1002")
    assert proxy["reverse_dcf_base_cash_flow"] == pytest.approx(10e9 * 1.3**3 - 2e9)
    dest = tmp_path / "out"
    folder = bot.write_run(rows, stats, meta, dest, run_id="with_dcf")
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    assert "jq_reverse_dcf.py" in manifest["source_sha256_by_file"]
    assert "reverse_dcf.csv" in manifest["outputs"]
    with (folder / "reverse_dcf.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == len(rows)
    assert "逆DCF" in (folder / "report_registration_top10.md").read_text("utf-8")
    monkeypatch.setattr(bot, "score_snapshot", lambda *a, **kw: pytest.fail("must not rescore"))
    monkeypatch.setattr(bot, "api_key_from_env_or_ini", lambda *a: pytest.fail("must stay offline"))
    before = (dest / "latest_run.json").read_bytes()
    original_data = (folder / "screening_results.json").read_bytes()
    args = bot.build_parser().parse_args(["--phase", "reverse-dcf", "--code", "10010", "--output-dir", str(dest)])
    assert bot.dispatch(args, bot.Config()) == 0
    replay, = (dest / "reverse_dcf").iterdir()
    replay_meta = json.loads((replay / "manifest.json").read_bytes())
    assert replay_meta["source_run_id"] == "with_dcf"
    assert replay_meta["status_counts"] == {"missing_cash_flow": 1}
    with (replay / "reverse_dcf.csv").open(encoding="utf-8-sig") as f:
        recalculated, = csv.DictReader(f)
    assert recalculated["code"] == "1001"
    assert recalculated["reverse_dcf_implied_growth"] == ""
    assert "1001" in (replay / "reverse_dcf.md").read_text("utf-8")
    assert (dest / "latest_run.json").read_bytes() == before
    assert (folder / "screening_results.json").read_bytes() == original_data
    assert bot.single_from_run("1001", dest)["reverse_dcf_basis"] == "fcff"
    (folder / "screening_results.json").write_bytes(original_data + b" ")
    with pytest.raises(bot.DataError, match="result_hash_mismatch"):
        bot.reverse_dcf_from_run(dest, cfg, "with_dcf")
