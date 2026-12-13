import pandas as pd
import pytest

import backtest_ic as backtest
import JQuamtsScreeningBot as bot


def _snapshot(tmp_path, days, prices, topix=()):
    store = bot.Store(tmp_path / "cache")

    def put(rows):
        return store.put({"status": "complete", "rows": list(rows)})

    calendar = [{"Date": day, "HolDiv": "1"} for day in days]
    snapshot = {
        "price_asof_date": days[-1],
        "globals": {"calendar": put(calendar), "topix": put(topix)},
        "symbols": {"1234": {"prices": put(prices)}},
    }
    return store, snapshot


@pytest.mark.parametrize("gap", ["missing_session", "missing_factor"])
def test_post_exit_gap_does_not_erase_split_adjusted_path_or_topix(tmp_path, gap):
    days = pd.bdate_range("2026-08-03", periods=55).strftime("%Y-%m-%d").tolist()
    # Entry at 100, 2:1 split, two closes below SMA50, recovery at the 3-day horizon.
    closes = [100.] * 50 + [45., 40., 55., 56., 57.]
    prices = [{"Date": day, "Code": "12340", "C": close,
               "AdjFactor": .5 if i == 50 else 1., "ExRT": "1" if i == 50 else None}
              for i, (day, close) in enumerate(zip(days, closes))]
    if gap == "missing_session":
        prices.pop(53)
        reason = "window_close_missing_or_invalid"
    else:
        prices[53]["AdjFactor"] = None
        reason = "window_adjustment_factor_missing_or_invalid"
    topix = [{"Date": days[49], "C": 2500.}, {"Date": days[52], "C": 2550.}]
    store, snapshot = _snapshot(tmp_path, days, prices, topix)
    master = tmp_path / "screening_offline.csv"
    pd.DataFrame([{"code": "1234", "price_asof_date": days[48],
                   "registration_a_eligible": True}]).to_csv(master, index=False)

    cache = {}
    details, _, lanes = backtest.run_single_snapshot(
        master, None, [3, 5], [], "registration",
        price_store=store, price_snapshot=snapshot, price_cache=cache)
    row = details.iloc[0]
    assert row["fwd_ret_3d"] == pytest.approx(.1)
    assert row["fwd_mae_3d"] == pytest.approx(-.2)
    assert row["fwd_mfe_3d"] == pytest.approx(.1)
    assert row["bot_sma50_exit_ret_3d"] == pytest.approx(-.2)
    assert row["fwd_topix_3d"] == pytest.approx(.02)
    assert row["fwd_excess_3d"] == pytest.approx(.08)
    assert lanes.iloc[0]["mean_excess_return"] == pytest.approx(.08)
    assert row["fwd_ret_5d_missing_reason"] == reason
    assert pd.isna(row["fwd_mae_5d"]) and pd.isna(row["fwd_excess_5d"])
    assert cache["1234"].iloc[49]["raw_close"] == 100.


def test_calendar_starting_after_declared_entry_does_not_shift_the_window(tmp_path):
    days = ["2026-11-18", "2026-11-19"]
    prices = [{"Date": day, "Code": "12340", "C": close, "AdjFactor": 1.}
              for day, close in zip(days, (100., 120.))]
    store, snapshot = _snapshot(tmp_path, days, prices)
    master = tmp_path / "screening_offline.csv"
    pd.DataFrame([{"code": "1234", "price_asof_date": "2026-11-16",
                   "next_trade_date": "2026-11-17", "generated_at": "2026-11-17T08:59:00+09:00",
                   "registration_a_eligible": True}]).to_csv(master, index=False)
    details, _, lanes = backtest.run_single_snapshot(
        master, None, [1], [], "registration", price_store=store, price_snapshot=snapshot)
    assert pd.isna(details.iloc[0]["fwd_ret_1d"])
    assert details.iloc[0]["fwd_ret_1d_missing_reason"] == "entry_session_unavailable"
    assert lanes.iloc[0]["missing_count"] == 1


def test_duplicate_rows_count_once_per_code_for_both_lanes_and_ic(tmp_path):
    master = tmp_path / "screening_offline.csv"
    row = {"code": "1234", "price_asof_date": "2026-11-16", "registration_a_score": 70,
           "registration_a_eligible": True, "registration_b_eligible": True}
    pd.DataFrame([row, {**row, "code": " 1234 "}]).to_csv(master, index=False)
    prices = pd.DataFrame({"date": pd.bdate_range("2026-11-17", periods=2).date,
                           "close": [100., 101.]})
    details, ic, lanes = backtest.run_single_snapshot(
        master, None, [1], ["registration_a_score"], "registration", price_cache={"1234": prices})
    assert details["code"].tolist() == ["1234"]
    assert ic.iloc[0]["n"] == 1
    assert lanes.set_index("lane")["target_count"].to_dict() == {"a": 1, "b": 1}
    assert details.iloc[0]["bot_sma50_exit_ret_1d"] == pytest.approx(.01)


def test_conflicting_rows_for_one_code_are_rejected(tmp_path):
    master = tmp_path / "screening_offline.csv"
    pd.DataFrame([{"code": "1234", "price_asof_date": "2026-11-16", "registration_a_score": score}
                  for score in (70, 90)]).to_csv(master, index=False)
    with pytest.raises(ValueError, match="1234"):
        backtest.run_single_snapshot(master, None, [1], ["registration_a_score"], "registration",
                                     price_cache={"1234": None})
