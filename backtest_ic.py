# -*- coding: utf-8 -*-
"""Frozen screening scores and subsequent close-to-close gross returns.

Evaluate eligible A/B groups over 21/63/126/252 sessions by default. Standard
prices use a pinned cache snapshot, its trading calendar and split factors.
If no Standard snapshot exists, legacy frozen price CSVs remain supported.
The entry reference is the first close whose session opens after both the
information cutoff and report generation. Dividends and costs are excluded.
The return is a fixed-horizon diagnostic without external trading-bot exits.

Example
    python backtest_ic.py --master output_standard/history/RUN/screening_offline.csv
        --price-snapshot-id PRICE_SNAPSHOT --horizons 21,63,126,252

Each horizon needs horizon + 1 complete session closes. Dates come from the
sibling run_manifest.json, CSV context or a legacy filename. --asof supplies
a missing legacy baseline, and future prices remain missing until observed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd


CACHE_DIR = Path(".jquants_cache_v2")
FROZEN_PRICES_DIR = CACHE_DIR / "frozen" / "prices"
DEFAULT_OUT_DIR = Path("output") / "backtest"
STANDARD_CACHE_DIR = Path(".jquants_cache_v2_standard")
JST = datetime.timezone(datetime.timedelta(hours=9))

DEFAULT_SCORE_COLUMNS = [
    "registration_a_score",
    "registration_b_score",
]

DEFAULT_LANE_COLUMN = "registration"
CONTEXT_COLUMNS = ("price_asof_date", "information_cutoff", "generated_at", "next_trade_date", "run_id")


def _parse_date(s: str) -> datetime.date:
    s = str(s).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"日付の形式が不明: {s}")


def _infer_asof_from_filename(path: Path) -> Optional[datetime.date]:
    m = re.fullmatch(r"screening_offline_(?:r_)?(\d{8})_\d{6}(?:_\d{6}_[a-z0-9]+)?\.csv", path.name)
    if m:
        return datetime.datetime.strptime(m.group(1), "%Y%m%d").date()
    return None


def _parse_timestamp(value: Any) -> Optional[datetime.datetime]:
    if value is None or pd.isna(value):
        return None
    parsed = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=JST) if parsed.tzinfo is None else parsed.astimezone(JST)


def _screening_context(master_csv: Path, frame: pd.DataFrame, asof: Optional[datetime.date]) -> dict:
    manifest_path = master_csv.parent / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {}
    values = {}
    for key in CONTEXT_COLUMNS:
        observed = frame[key].dropna().astype(str).unique() if key in frame else []
        if len(observed) > 1:
            raise ValueError("Mixed screening context: " + key)
        value = manifest.get(key)
        if value is not None and len(observed) and str(value) != observed[0]:
            raise ValueError("Manifest and screening CSV disagree: " + key)
        values[key] = value if value is not None else observed[0] if len(observed) else None
    price_day = _parse_date(values["price_asof_date"]) if values["price_asof_date"] else None
    baseline = asof or price_day or _infer_asof_from_filename(master_csv)
    if baseline is None:
        raise ValueError("Screening date unavailable; supply --asof for a legacy CSV")
    if price_day is not None and baseline < price_day:
        raise ValueError("--asof precedes the screening price date")
    timestamps = [_parse_timestamp(values[key]) for key in ("information_cutoff", "generated_at") if values[key]]
    return {"asof": baseline, "available_after": max(timestamps) if timestamps else None,
            "next_trade_date": _parse_date(values["next_trade_date"]) if values["next_trade_date"] else None,
            "run_id": values["run_id"]}


def _load_standard_prices(code: str, store: Any, snapshot: dict,
                          sessions: Optional[pd.DatetimeIndex] = None) -> Optional[pd.DataFrame]:
    import JQuamtsScreeningBot as bot

    item = snapshot.get("symbols", {}).get(code, {})
    reference = item.get("prices")
    if not reference:
        return None
    rows = bot.bundle_rows(store, reference)
    if not rows:
        return None
    api_code = str(rows[0].get("Code", ""))
    if bot.canonical_code(api_code) != code:
        raise ValueError("Price snapshot code mismatch: " + code)
    if sessions is None:
        calendar_rows = bot.bundle_rows(store, snapshot.get("globals", {}).get("calendar"))
        sessions = bot.trading_sessions(calendar_rows)
    frame = bot.price_frame(rows, api_code, sessions, bot.date(snapshot["price_asof_date"]),
                            require_asof_close=False)
    return pd.DataFrame({"date": frame.index.date, "close": frame["AC"].to_numpy(),
                         "raw_close": frame["C"].to_numpy(), "factor": frame["AdjFactor"].to_numpy()})


def _entry_reference_date(prices: pd.DataFrame, context: dict) -> Optional[datetime.date]:
    cutoff = context["available_after"]
    earliest = context["asof"] + datetime.timedelta(days=1)
    if cutoff is not None:
        after_open = cutoff.time() >= datetime.time(9)
        earliest = max(earliest, cutoff.date() + datetime.timedelta(days=int(after_open)))
    declared = context["next_trade_date"]
    if declared is not None and declared >= earliest:
        # A missing declared session must not shift the whole window forward.
        return declared if prices["date"].eq(declared).any() else None
    possible = prices.loc[prices["date"] >= earliest, "date"]
    return possible.iloc[0] if len(possible) else None


def _concat_nonempty(frames: List[pd.DataFrame]) -> pd.DataFrame:
    available = [frame for frame in frames if not frame.empty]
    return pd.concat(available, ignore_index=True) if available else pd.DataFrame()


def _pick_close_column(df: pd.DataFrame) -> Optional[str]:
    candidates = (
        "AdjustmentClose",
        "AdjClose",
        "adjustment_close",
        "Close",
        "ClosePrice",
        "EndPrice",
        "close",
    )
    lookup = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]
    return None


def _pick_date_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ("Date", "TradingDate", "date", "trade_date")
    lookup = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]
    return None


def _load_prices_for_code(code: str) -> Optional[pd.DataFrame]:
    code = str(code).strip()
    p = FROZEN_PRICES_DIR / f"{code}.csv"
    if not p.exists():
        p2 = FROZEN_PRICES_DIR / f"{int(code):04d}.csv" if code.isdigit() else None
        if p2 is None or not p2.exists():
            return None
        p = p2
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    if df.empty:
        return None
    cdate = _pick_date_column(df)
    cclose = _pick_close_column(df)
    if cdate is None or cclose is None:
        return None
    df = df[[cdate, cclose]].copy()
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df = df.dropna(subset=["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return df.reset_index(drop=True)


def _load_topix_series(store: Any, snapshot: Optional[dict]) -> Optional[pd.Series]:
    if store is None or not snapshot:
        return None
    ref = (snapshot.get("globals") or {}).get("topix")
    if not ref:
        return None
    import JQuamtsScreeningBot as bot
    rows = bot.bundle_rows(store, ref)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "Date" not in df or "C" not in df:
        return None
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
    df = df.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    s = pd.to_numeric(df.set_index("Date")["C"], errors="coerce")
    return s.dropna()


def _window_return(sessions_from_entry: pd.DataFrame, horizon: int) -> tuple[Optional[float], Optional[str]]:
    """Measure a close-to-close window using only events through its exit."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if len(sessions_from_entry) <= horizon:
        return None, "horizon_not_reached"
    window = sessions_from_entry.iloc[:horizon + 1]
    column = "raw_close" if "raw_close" in window else "close"
    closes = pd.to_numeric(window[column], errors="coerce")
    if not np.isfinite(closes).all() or (closes <= 0).any():
        return None, "window_close_missing_or_invalid"
    base = closes.iloc[0]
    if column == "raw_close":
        # An ex-date factor adjusts strictly earlier closes, including the entry.
        factors = window["factor"].iloc[1:]
        if not np.isfinite(factors).all() or (factors <= 0).any():
            return None, "window_adjustment_factor_missing_or_invalid"
        base *= factors.prod()
    if not np.isfinite(base) or base <= 0:
        return None, "window_adjustment_factor_missing_or_invalid"
    value = float(closes.iloc[-1] / base - 1)
    return (value, None) if np.isfinite(value) else (None, "nonfinite_return")


def _window_path_metrics(prices: pd.DataFrame, entry_date: datetime.date, horizon: int) -> dict:
    """Compute MAE, MFE, and external-bot 2-day SMA50-below exit approximation."""
    out = {"mae": None, "mfe": None, "sma50_exit_ret": None, "exit_date": None}
    pos = prices["date"].searchsorted(entry_date)
    if pos + horizon >= len(prices) or prices["date"].iloc[pos] != entry_date:
        return out
    # Include the SMA50 lookback, but never adjust for events after this exit.
    start = max(0, pos - 49)
    history = prices.iloc[start:pos + horizon + 1]
    if "raw_close" in history:
        all_closes = history["raw_close"].to_numpy(dtype=float, copy=True)
        factors = history["factor"].to_numpy(dtype=float)
        # A factor applies only to closes strictly before its ex-date.
        all_closes[:-1] *= np.cumprod(factors[1:][::-1])[::-1]
    else:
        all_closes = pd.to_numeric(history["close"], errors="coerce").to_numpy(dtype=float)
    closes = all_closes[pos - start:]
    if not np.isfinite(closes).all() or (closes <= 0).any():
        return out
    rel = closes / closes[0] - 1.0
    out["mae"] = float(rel[1:].min())
    out["mfe"] = float(rel[1:].max())
    out["exit_date"] = history["date"].iloc[-1]
    # External bot daily EXIT proxy: 2 consecutive closes strictly below SMA50
    sma50 = pd.Series(all_closes).rolling(50, min_periods=50).mean().to_numpy()
    below = closes[1:] < sma50[pos - start + 1:]
    exits = np.flatnonzero(below[:-1] & below[1:])
    out["sma50_exit_ret"] = float(rel[exits[0] + 2] if len(exits) else rel[-1])
    return out


def _forward_return_business_days(
    prices: pd.DataFrame, asof: datetime.date, horizon: int,
    *, entry_date: Optional[datetime.date] = None,
) -> Optional[float]:
    if prices is None:
        return None
    sub = prices[prices["date"] >= entry_date] if entry_date is not None else prices[prices["date"] > asof]
    if entry_date is not None and (sub.empty or sub["date"].iloc[0] != entry_date):
        return None
    return _window_return(sub, horizon)[0]


def _spearman_ic(x: pd.Series, y: pd.Series) -> Tuple[Optional[float], int]:
    """欠損を除いた上でスピアマン相関を返す。N も同時に返す。"""
    df = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                       "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(df) < 5:
        return None, len(df)
    rx = df["x"].rank(method="average")
    ry = df["y"].rank(method="average")
    if rx.std(ddof=0) == 0 or ry.std(ddof=0) == 0:
        return None, len(df)
    val = float(rx.corr(ry, method="pearson"))
    if not np.isfinite(val):
        return None, len(df)
    return round(val, 4), len(df)


def _max_drawdown(returns: pd.Series) -> Optional[float]:
    """単純な等ウェイトポートフォリオを仮定し、累積リターン系列の最大DDを返す。
    入力は同一スナップショット時点の cross-section リターンなので、
    擬似的に「ソート順に逐次加算する」感覚で、ここではシンプルに
    `(min - mean)` を Drawdown 指標として返す（cross-section）。"""
    s = pd.to_numeric(returns, errors="coerce").dropna()
    if s.empty:
        return None
    return float(s.min())


def _lane_stats_single(
    snap: pd.DataFrame,
    lane_col: str,
    horizon_col: str,
    *, expected_lane: Optional[str] = None,
) -> pd.DataFrame:
    if lane_col not in snap.columns or horizon_col not in snap.columns:
        return pd.DataFrame()
    groups = ([(expected_lane, snap[horizon_col])] if expected_lane is not None
              else snap.groupby(lane_col)[horizon_col])
    rows: List[Dict[str, Any]] = []
    for lane, vals in groups:
        v = pd.to_numeric(vals, errors="coerce").dropna()
        if v.empty and expected_lane is None:
            continue
        rec = {
            "lane": str(lane),
            "horizon_col": horizon_col,
            "n": int(len(v)),
            "target_count": len(vals),
            "evaluated_count": len(v),
            "missing_count": len(vals) - len(v),
            "hit_rate": float((v > 0).mean()) if len(v) else np.nan,
            "mean_return": float(v.mean()) if len(v) else np.nan,
            "median_return": float(v.median()) if len(v) else np.nan,
            "stdev": float(v.std(ddof=0)) if len(v) else np.nan,
            "worst": float(v.min()) if len(v) else np.nan,
            "best": float(v.max()) if len(v) else np.nan,
        }
        # Attach TOPIX excess return, MAE, MFE, and SMA50-exit diagnostics when present
        suffix = horizon_col.removeprefix("fwd_ret_")
        for src, dst in ((f"fwd_excess_{suffix}", "mean_excess_return"),
                         (f"fwd_mae_{suffix}", "mean_mae"),
                         (f"fwd_mfe_{suffix}", "mean_mfe"),
                         (f"bot_sma50_exit_ret_{suffix}", "mean_sma50_exit_return")):
            if src in snap.columns:
                sub_s = pd.to_numeric(snap.loc[vals.index, src], errors="coerce").dropna()
                rec[dst] = float(sub_s.mean()) if len(sub_s) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_universe_ic(merged: pd.DataFrame, score_cols: List[str], horizons: List[int]) -> pd.DataFrame:
    """Compute cross-sectional Spearman IC across all scored liquid/non-eligible stocks too."""
    rows: List[Dict[str, Any]] = []
    asof = merged["asof"].iloc[0] if "asof" in merged and not merged.empty else None
    snap_name = merged["snapshot"].iloc[0] if "snapshot" in merged and not merged.empty else None
    for sc in score_cols:
        if sc not in merged.columns:
            continue
        for h in horizons:
            yname = f"fwd_ret_{h}d"
            if yname not in merged.columns:
                continue
            ic, n = _spearman_ic(merged[sc], merged[yname])
            rows.append({"asof": asof, "snapshot": snap_name, "score": sc,
                         "horizon_days": h, "n": n, "ic_spearman": ic})
    return pd.DataFrame(rows)


def compute_quintile_stats(merged: pd.DataFrame, score_cols: List[str], horizons: List[int]) -> pd.DataFrame:
    """Compute Q1 (lowest) .. Q5 (highest) forward return & spread per score and horizon."""
    rows: List[Dict[str, Any]] = []
    for sc in score_cols:
        if sc not in merged.columns:
            continue
        for h in horizons:
            yname = f"fwd_ret_{h}d"
            exname = f"fwd_excess_{h}d"
            if yname not in merged.columns:
                continue
            cols = [sc, yname] + ([exname] if exname in merged.columns else [])
            df = merged[cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[sc, yname])
            if len(df) < 10 or df[sc].nunique() < 5:
                continue
            try:
                df["q"] = pd.qcut(df[sc].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            except ValueError:
                continue
            for q, grp in df.groupby("q", observed=False):
                rec = {
                    "score": sc, "horizon_days": h, "quintile": int(q), "n": int(len(grp)),
                    "mean_return": round(float(grp[yname].mean()), 4),
                    "median_return": round(float(grp[yname].median()), 4),
                    "hit_rate": round(float((grp[yname] > 0).mean()), 4),
                }
                if exname in grp.columns and grp[exname].notna().any():
                    rec["mean_excess_return"] = round(float(grp[exname].mean()), 4)
                rows.append(rec)
    return pd.DataFrame(rows)


def deduplicate_events(fwd_all: pd.DataFrame, lane_col: str, horizons: List[int],
                       dedup_calendar_days: int = 28) -> pd.DataFrame:
    """Deduplicate repeated daily signals for the same (lane, code) within dedup_calendar_days."""
    if fwd_all.empty or dedup_calendar_days <= 0:
        return pd.DataFrame()
    eligible_cols = [f"registration_{r}_eligible" for r in ("a", "b") if f"registration_{r}_eligible" in fwd_all.columns]
    frames: List[pd.DataFrame] = []
    if lane_col == "registration" and eligible_cols:
        pairs = [(r, fwd_all[fwd_all[f"registration_{r}_eligible"].astype(str).str.lower().eq("true")].copy())
                 for r in ("a", "b") if f"registration_{r}_eligible" in fwd_all.columns]
    elif lane_col in fwd_all.columns:
        pairs = [(str(k), g.copy()) for k, g in fwd_all.groupby(lane_col)]
    else:
        return pd.DataFrame()
    for lane_name, grp in pairs:
        if grp.empty:
            continue
        grp["_asof_dt"] = pd.to_datetime(grp["asof"], errors="coerce")
        grp = grp.sort_values(["code", "_asof_dt"])
        kept_idx = []
        last_seen: Dict[str, pd.Timestamp] = {}
        for idx, row in grp.iterrows():
            code = str(row["code"])
            d = row["_asof_dt"]
            prev = last_seen.get(code)
            if prev is None or pd.isna(d) or (d - prev).days >= dedup_calendar_days:
                kept_idx.append(idx)
                last_seen[code] = d
        dedup = grp.loc[kept_idx].copy()
        dedup["_lane"] = lane_name
        for h in horizons:
            col = f"fwd_ret_{h}d"
            if col in dedup.columns:
                frames.append(_lane_stats_single(dedup, "_lane", col, expected_lane=lane_name))
    return _concat_nonempty(frames)


def run_single_snapshot(
    master_csv: Path,
    asof: Optional[datetime.date],
    horizons: List[int],
    score_cols: List[str],
    lane_col: str,
    *, price_store: Any = None, price_snapshot: Optional[dict] = None,
    price_cache: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """1つの screening_offline_*.csv について、forward returns / IC / lane_stats を計算する。

    戻り値:
      - per_stock_returns: 銘柄 × horizon 行の forward return 明細
      - ic_summary: スコア × horizon の IC
      - lane_stats: レーン × horizon の集計
    """
    if not master_csv.exists():
        raise FileNotFoundError(f"master_csv not found: {master_csv}")
    inputs = {"code", "name", lane_col, "registration_a_eligible", "registration_b_eligible",
              *score_cols, *CONTEXT_COLUMNS}
    df = pd.read_csv(master_csv, encoding="utf-8-sig", dtype={"code": str}, usecols=lambda c: c in inputs)
    if "code" not in df.columns:
        raise ValueError("master_csv に code 列がありません (flatten 後の CSV を渡してください)")
    df["code"] = df["code"].fillna("").str.strip()
    df = df[df["code"] != ""].drop_duplicates()
    conflicts = df.loc[df["code"].duplicated(), "code"]
    if not conflicts.empty:
        raise ValueError("Conflicting screening rows for code: " + conflicts.iloc[0])
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    context = _screening_context(master_csv, df, asof)
    asof_eff = context["asof"]
    sessions = None
    market_entry = None
    topix_series = _load_topix_series(price_store, price_snapshot)
    if price_snapshot is not None:
        import JQuamtsScreeningBot as bot
        calendar = bot.bundle_rows(price_store, price_snapshot.get("globals", {}).get("calendar"))
        sessions = bot.trading_sessions(calendar)
        if pd.Timestamp(price_snapshot["price_asof_date"]) not in sessions:
            raise ValueError("Price snapshot calendar missing its as-of session")
        observed_sessions = sessions[sessions <= pd.Timestamp(price_snapshot["price_asof_date"])]
        market_entry = _entry_reference_date(pd.DataFrame({"date": observed_sessions.date}), context)

    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        code = r["code"]
        if price_cache is not None and code in price_cache:
            prices = price_cache[code]
        else:
            prices = (_load_standard_prices(code, price_store, price_snapshot, sessions)
                      if price_snapshot is not None else _load_prices_for_code(code))
            if price_cache is not None:
                price_cache[code] = prices
        entry_date = market_entry
        if sessions is None and prices is not None:
            entry_date = _entry_reference_date(prices, context)
        window = None
        missing_reason = "price_history_missing" if prices is None else "entry_session_unavailable"
        if entry_date is not None and prices is not None:
            available = prices[prices["date"] >= entry_date]
            if len(available) and available.iloc[0]["date"] == entry_date:
                window = available
            else:
                missing_reason = "entry_close_missing"
        rec: Dict[str, Any] = {
            "code": code,
            "name": r.get("name"),
            "asof": asof_eff.isoformat(),
            "snapshot": master_csv.name,
            "run_id": context["run_id"],
            "has_price_history": prices is not None,
            "entry_reference_date": entry_date.isoformat() if entry_date is not None else None,
            "available_after": context["available_after"].isoformat() if context["available_after"] else None,
        }
        for h in horizons:
            if window is None:
                value, reason = None, missing_reason
                path_m = {"mae": None, "mfe": None, "sma50_exit_ret": None, "exit_date": None}
            else:
                value, reason = _window_return(window, h)
                path_m = _window_path_metrics(prices, entry_date, h) if value is not None else {"mae": None, "mfe": None, "sma50_exit_ret": None, "exit_date": None}
            topix_ret = None
            if (value is not None and topix_series is not None and entry_date is not None
                    and path_m["exit_date"] is not None
                    and entry_date in topix_series.index and path_m["exit_date"] in topix_series.index):
                t0, t1 = float(topix_series.loc[entry_date]), float(topix_series.loc[path_m["exit_date"]])
                if t0 > 0 and np.isfinite(t1 / t0):
                    topix_ret = t1 / t0 - 1.0
            rec[f"fwd_ret_{h}d"] = value
            rec[f"fwd_ret_{h}d_missing_reason"] = reason
            rec[f"fwd_topix_{h}d"] = topix_ret
            rec[f"fwd_excess_{h}d"] = (value - topix_ret) if (value is not None and topix_ret is not None) else None
            rec[f"fwd_mae_{h}d"] = path_m["mae"]
            rec[f"fwd_mfe_{h}d"] = path_m["mfe"]
            rec[f"bot_sma50_exit_ret_{h}d"] = path_m["sma50_exit_ret"]
        rows.append(rec)

    fwd = pd.DataFrame(rows)
    if fwd.empty:
        return fwd, pd.DataFrame(), pd.DataFrame()

    merge_cols = [c for c in score_cols if c in df.columns]
    snap_cols = ["code"] + ([lane_col] if lane_col in df.columns else []) + merge_cols
    eligible_columns = [f"registration_{route}_eligible" for route in ("a", "b")
                        if f"registration_{route}_eligible" in df.columns]
    snap_cols = list(dict.fromkeys(snap_cols + eligible_columns))
    merged = fwd.merge(df[snap_cols], on="code", how="left", validate="one_to_one")

    ic_rows: List[Dict[str, Any]] = []
    for sc in merge_cols:
        scored = merged
        for route in ("a", "b"):
            flag = f"registration_{route}_eligible"
            if sc == f"registration_{route}_score" and flag in merged:
                scored = merged[merged[flag].astype(str).str.lower().eq("true")]
        for h in horizons:
            yname = f"fwd_ret_{h}d"
            ic, n = _spearman_ic(scored[sc], scored[yname])
            ic_rows.append({
                "asof": asof_eff.isoformat(),
                "snapshot": master_csv.name,
                "score": sc,
                "horizon_days": h,
                "n": n,
                "ic_spearman": ic,
            })
    ic_summary = pd.DataFrame(ic_rows)

    lane_rows: List[pd.DataFrame] = []
    if lane_col == "registration" and eligible_columns:
        for route in ("a", "b"):
            flag = f"registration_{route}_eligible"
            if flag not in merged:
                continue
            eligible = merged[merged[flag].astype(str).str.lower().eq("true")].copy()
            eligible["registration"] = route
            for h in horizons:
                lane_rows.append(_lane_stats_single(eligible, "registration", f"fwd_ret_{h}d", expected_lane=route))
    elif lane_col in merged.columns:
        for h in horizons:
            lane_rows.append(_lane_stats_single(merged, lane_col, f"fwd_ret_{h}d"))
    lane_stats = _concat_nonempty(lane_rows)
    if not lane_stats.empty:
        lane_stats.insert(0, "snapshot", master_csv.name)
        lane_stats.insert(0, "asof", asof_eff.isoformat())

    return merged, ic_summary, lane_stats


def pool_ic_summary(ic_frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not ic_frames:
        return pd.DataFrame()
    df = _concat_nonempty(ic_frames)
    if df.empty:
        return df
    df = df.dropna(subset=["ic_spearman"])
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby(["score", "horizon_days"], as_index=False)
        .agg(
            n_snapshots=("ic_spearman", "size"),
            mean_ic=("ic_spearman", "mean"),
            median_ic=("ic_spearman", "median"),
            pos_ratio=("ic_spearman", lambda s: float((s > 0).mean())),
            total_n=("n", "sum"),
        )
    )
    out["mean_ic"] = out["mean_ic"].round(4)
    out["median_ic"] = out["median_ic"].round(4)
    out["pos_ratio"] = out["pos_ratio"].round(3)
    return out


def pool_lane_stats(lane_frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not lane_frames:
        return pd.DataFrame()
    df = _concat_nonempty(lane_frames)
    if df.empty:
        return df
    agg_spec: Dict[str, Tuple[str, str]] = {
        "n_snapshots": ("n", "size"),
        "mean_return": ("mean_return", "mean"),
        "median_return": ("median_return", "mean"),
        "hit_rate": ("hit_rate", "mean"),
        "worst": ("worst", "min"),
        "best": ("best", "max"),
        "total_n": ("n", "sum"),
        "target_count": ("target_count", "sum"),
        "evaluated_count": ("evaluated_count", "sum"),
        "missing_count": ("missing_count", "sum"),
    }
    optional_means = ("mean_excess_return", "mean_mae", "mean_mfe", "mean_sma50_exit_return")
    for col in optional_means:
        if col in df.columns:
            agg_spec[col] = (col, "mean")
    out = df.groupby(["lane", "horizon_col"], as_index=False).agg(**agg_spec)
    for c in ("mean_return", "median_return", "hit_rate", "worst", "best", *optional_means):
        if c in out.columns:
            out[c] = out[c].round(4)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="screening_offline 系 CSV ベースのバックテスト/IC測定")
    ap.add_argument("--master", action="append", default=None,
                    help="screening_offline_*.csv のパス (複数指定可)")
    ap.add_argument("--asof", default=None,
                    help="マスタCSVの基準日 YYYY-MM-DD。複数 master 時はファイル名から推定。")
    ap.add_argument("--horizons", default="21,63,126,252",
                    help="forward リターンのホライズン (営業日, カンマ区切り)")
    ap.add_argument("--lane-col", default=DEFAULT_LANE_COLUMN,
                    help="レーン分類列。既定registrationは適格A/Bを別々に集計")
    ap.add_argument("--score-cols", default=None,
                    help="評価対象スコア列 (カンマ区切り)。省略時は既定一覧から実在列のみ採用")
    ap.add_argument("--outdir", default=str(DEFAULT_OUT_DIR),
                    help="出力ディレクトリ (default: output/backtest)")
    ap.add_argument("--cache-dir", type=Path, default=STANDARD_CACHE_DIR,
                    help="将来価格を含むStandardキャッシュ")
    ap.add_argument("--price-snapshot-id", help="将来価格のsnapshot ID。省略時はlatestを固定")
    ap.add_argument("--dedup-days", type=int, default=28,
                    help="同一銘柄の連続シグナルを1イベントへ集約する暦日窓（既定28日、0で無効）")
    args = ap.parse_args(argv)

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    if not horizons or any(horizon < 1 for horizon in horizons):
        print("[ERROR] horizons は正の営業日数で指定してください", file=sys.stderr)
        return 2

    if args.score_cols:
        score_cols = [c.strip() for c in args.score_cols.split(",") if c.strip()]
    else:
        score_cols = list(DEFAULT_SCORE_COLUMNS)

    if not args.master:
        # Pin one immutable current-format run before considering old outputs.
        candidates: List[Path] = []
        current_history = Path("output_standard") / "history"
        candidates = sorted(current_history.glob("r_*/screening_offline.csv"))
        for d in (Path("output") / "reports", Path("output")) if not candidates else ():
            if d.exists():
                candidates += sorted(d.glob("screening_offline_*.csv"))
        if not candidates:
            print("[ERROR] screening CSV が見つかりません。--master を指定してください。", file=sys.stderr)
            return 2
        masters = [candidates[-1]]
    else:
        masters = [Path(p) for p in args.master]

    asof_arg = _parse_date(args.asof) if args.asof else None
    price_store, price_snapshot = None, None
    if args.price_snapshot_id is not None or (args.cache_dir / "latest_snapshot.json").is_file():
        import JQuamtsScreeningBot as bot

        price_store = bot.Store(args.cache_dir)
        price_snapshot = price_store.snapshot(args.price_snapshot_id)
        if not price_snapshot:
            raise ValueError("Price snapshot unavailable")

    all_fwd: List[pd.DataFrame] = []
    all_ic: List[pd.DataFrame] = []
    all_lane: List[pd.DataFrame] = []
    shared_price_cache: Dict[str, Optional[pd.DataFrame]] = {}

    for m in masters:
        print(f"[INFO] processing {m.name} ...")
        fwd, ic, ln = run_single_snapshot(
            master_csv=m,
            asof=asof_arg,
            horizons=horizons,
            score_cols=score_cols,
            lane_col=args.lane_col,
            price_store=price_store,
            price_snapshot=price_snapshot,
            price_cache=shared_price_cache,
        )
        all_fwd.append(fwd)
        all_ic.append(ic)
        all_lane.append(ln)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fwd_all = _concat_nonempty(all_fwd)
    ic_all = _concat_nonempty(all_ic)
    lane_all = _concat_nonempty(all_lane)
    pooled_ic = pool_ic_summary(all_ic)
    pooled_lane = pool_lane_stats(all_lane)
    universe_ic = pool_ic_summary([compute_universe_ic(f, score_cols, horizons) for f in all_fwd])
    quintile_stats = compute_quintile_stats(fwd_all, score_cols, horizons)
    dedup_lane = deduplicate_events(fwd_all, args.lane_col, horizons, args.dedup_days)
    return_columns = [column for h in horizons for column in
                      (f"fwd_ret_{h}d", f"fwd_ret_{h}d_missing_reason", f"fwd_excess_{h}d",
                       f"fwd_mae_{h}d", f"fwd_mfe_{h}d", f"bot_sma50_exit_ret_{h}d")]
    counts = ["target_count", "evaluated_count", "missing_count"]
    tables = [
        ("per_stock_returns.csv", fwd_all, ["code", "name", "asof", "snapshot", "run_id", "has_price_history",
                                            "entry_reference_date", "available_after", *return_columns]),
        ("ic_per_snapshot.csv", ic_all, ["asof", "snapshot", "score", "horizon_days", "n", "ic_spearman"]),
        ("ic_summary.csv", pooled_ic, ["score", "horizon_days", "n_snapshots", "mean_ic", "median_ic",
                                       "pos_ratio", "total_n"]),
        ("ic_universe_summary.csv", universe_ic, ["score", "horizon_days", "n_snapshots", "mean_ic", "median_ic",
                                                  "pos_ratio", "total_n"]),
        ("quintile_stats.csv", quintile_stats, ["score", "horizon_days", "quintile", "n", "mean_return",
                                                "median_return", "hit_rate", "mean_excess_return"]),
        ("lane_stats_per_snapshot.csv", lane_all, ["asof", "snapshot", "lane", "horizon_col", "n", *counts,
                                                   "hit_rate", "mean_return", "median_return", "stdev", "worst", "best"]),
        ("lane_stats.csv", pooled_lane, ["lane", "horizon_col", "n_snapshots", "mean_return", "median_return",
                                         "hit_rate", "worst", "best", "total_n", *counts]),
        ("lane_stats_dedup.csv", dedup_lane, ["lane", "horizon_col", "n", *counts, "hit_rate",
                                              "mean_return", "median_return", "stdev", "worst", "best"]),
    ]
    for name, frame, empty_columns in tables:
        # A run with no mature horizons must replace the preceding run's statistics too.
        if frame.empty:
            frame = pd.DataFrame(columns=empty_columns)
        frame.to_csv(outdir / name, index=False, encoding="utf-8-sig")

    meta = {
        "ran_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "masters": [str(m) for m in masters],
        "asof_arg": args.asof,
        "horizons": horizons,
        "score_cols_used": score_cols,
        "lane_col": args.lane_col,
        "frozen_prices_dir": str(FROZEN_PRICES_DIR),
        "price_snapshot_id": price_snapshot.get("snapshot_id") if price_snapshot else None,
        "price_snapshot_input_hash": bot.digest(price_snapshot) if price_snapshot else None,
        "price_cache_dir": str(args.cache_dir) if price_snapshot else None,
        "entry_basis": "close_of_first_session_opening_after_cutoff_and_report_generation",
        "horizon_basis": "elapsed_sessions_after_entry_reference_close",
        "return_basis": "split_adjusted_gross_close_to_close" if price_snapshot else "legacy_csv_close_to_close",
        "n_codes_with_prices": int(fwd_all.loc[fwd_all["has_price_history"], "code"].nunique()) if not fwd_all.empty else 0,
    }
    (outdir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not pooled_ic.empty:
        print("\n=== IC summary (pooled) ===")
        print(pooled_ic.to_string(index=False))
    if not pooled_lane.empty:
        print("\n=== Lane stats (pooled) ===")
        print(pooled_lane.to_string(index=False))

    print(f"\n[OK] artifacts written under: {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
