"""Dividend discount scenarios from frozen screening evidence, in JPY per share."""
from __future__ import annotations

import datetime as dt
import math


COLUMNS = [
    "dividend_profile", "ddm_status", "ddm_price", "ddm_method", "ddm_latest_dps",
    "ddm_forecast_dps", "ddm_first_dps", "ddm_growth", "ddm_terminal_growth",
    "ddm_equity_cost", "ddm_years", "ddm_dividends",
]
MAX_INITIAL_GROWTH = .05


def _finite(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _dps(fy: dict) -> float | None:
    """A declared zero is invariant under splits. Positive payments need a verified basis."""
    raw = fy.get("dividend_per_share")
    adjusted = fy.get("dps_adjusted")
    if _finite(raw) and raw == 0 and (adjusted is None or adjusted == 0):
        return 0.
    if fy.get("dps_basis_status") != "verified" or not _finite(adjusted) or adjusted < 0:
        return None
    if raw is not None and (not _finite(raw) or raw < 0 or (raw == 0) != (adjusted == 0)):
        return None
    return float(adjusted)


def _forecast_dps(record: dict) -> float | None:
    """Only use a next-FY forecast already verified against the frozen share basis."""
    forecast = record.get("forecast_dividend_per_share")
    if (record.get("guidance_status") != "valid"
            or record.get("forward_dividend_yield_basis") != "verified_event_free"
            or not _finite(forecast) or forecast < 0):
        return None
    try:
        disclosed = dt.datetime.fromisoformat(str(record.get("forward_guidance_disclosed")).replace("Z", "+00:00"))
        cutoff = dt.datetime.fromisoformat(str(record.get("information_cutoff")).replace("Z", "+00:00"))
        target = dt.date.fromisoformat(str(record.get("guidance_target")))
        annual = dt.date.fromisoformat(str(record.get("financial_asof")))
        asof = dt.date.fromisoformat(str(record.get("price_asof_date")))
    except (ValueError, OverflowError):
        return None
    if (disclosed.tzinfo is None or cutoff.tzinfo is None or disclosed > cutoff
            or target <= annual or target < asof):
        return None
    return float(forecast)


def _history(record: dict, out: dict) -> tuple[str, float | None]:
    """Classify paid dividends separately from the decision to extrapolate them."""
    issues = record.get("common_issues") or []
    if not isinstance(issues, (list, tuple)):
        return "invalid_inputs", None
    if record.get("annual_stale") is not False or "financial_collection_stale" in issues:
        return "stale_financials", None
    history = record.get("financial_history_audit") or []
    if not isinstance(history, list) or any(not isinstance(fy, dict) for fy in history[:3]):
        return "invalid_inputs", None
    if not history:
        return "incomparable_history", None
    latest = _dps(history[0])
    if latest == 0:
        out.update(dividend_profile="none", ddm_latest_dps=0.)
        return "no_dividend", None
    if record.get("annual_comparable") is not True or len(history) < 3:
        return "incomparable_history", None
    recent = history[:3]
    if any(fy.get("currency") != "JPY" for fy in recent):
        return "currency_unverified", None
    previous, oldest = _dps(recent[1]), _dps(recent[2])
    if latest is None or previous is None or oldest is None:
        return "unverified_dps", None
    out["ddm_latest_dps"] = latest
    if not latest >= previous >= oldest > 0:
        out["dividend_profile"] = "variable"
        return "variable_dividend", None
    increasing = latest > previous > oldest
    out["dividend_profile"] = "increasing" if increasing else "stable"

    for fy in recent:
        total, profit = fy.get("dividend_total"), fy.get("net_income")
        if not _finite(total) or not _finite(profit):
            return "missing_payout", None
        if not 0 < total <= profit:
            return "unsustainable_payout", None

    forecast = _forecast_dps(record)
    out["ddm_forecast_dps"] = forecast
    if forecast is not None and forecast < latest:
        return "forecast_cut", None
    if not increasing:
        return "ok", 0.
    growth = min(MAX_INITIAL_GROWTH, latest / previous - 1, previous / oldest - 1)
    if forecast is not None:
        growth = min(growth, forecast / latest - 1)
    return "ok", growth


def diagnose(record: dict, *, equity_cost: float, terminal_growth: float, years: int,
             dividends: list[float] | None = None) -> dict:
    """Discount end-of-year payments. Explicit scenarios use today's share basis."""
    out = dict.fromkeys(COLUMNS)
    out.update(dividend_profile="unknown", ddm_status="invalid_inputs")
    if record.get("instrument_type") != "stock":
        out["ddm_status"] = "out_of_scope"
        return out
    if not (_finite(equity_cost) and 0 < equity_cost <= 1 and _finite(terminal_growth)
            and terminal_growth > -1 and equity_cost - terminal_growth > 1e-12
            and type(years) is int and 1 <= years <= 30):
        return out
    status, growth = _history(record, out)
    if not _finite(record.get("price")) or record["price"] <= 0:
        out["ddm_status"] = "missing_price"
        return out
    if dividends is not None:
        # A time-verified external path can describe an IPO or a future resumption.
        if (not isinstance(dividends, list) or len(dividends) != years
                or any(not _finite(d) or d < 0 for d in dividends) or dividends[-1] <= 0):
            return out
        path = [float(d) for d in dividends]
        method, growth = "explicit", None
    elif status != "ok":
        out["ddm_status"] = status
        return out
    elif out["dividend_profile"] == "stable":
        path = [out["ddm_latest_dps"]] * years
        method, terminal_growth = "zero_growth", 0.
    else:
        path = [out["ddm_latest_dps"] * (1 + growth) ** year for year in range(1, years + 1)]
        method, terminal_growth = "two_stage", min(terminal_growth, growth)

    # Terminal value is at year N. Its first dividend is paid at N+1.
    value = path[-1] * (1 + terminal_growth) / (equity_cost - terminal_growth)
    for payment in reversed(path):
        value = (payment + value) / (1 + equity_cost)
    if not math.isfinite(value) or value <= 0:
        return out
    out.update(ddm_status="ok", ddm_method=method, ddm_price=value, ddm_first_dps=path[0],
               ddm_growth=growth, ddm_terminal_growth=terminal_growth, ddm_equity_cost=equity_cost,
               ddm_years=years, ddm_dividends=path)
    return out
