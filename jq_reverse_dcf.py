"""Offline reverse DCF diagnostics. Money is in JPY and rates are fractions."""
from __future__ import annotations

import datetime as dt
import math
import re
from statistics import median

VERSION = "JQ-REVERSE-DCF-1.0"
DEFAULTS = {"enabled": True, "years": 5, "equity_cost": 0.08, "terminal_growth": 0.01}
COLUMNS = ["reverse_dcf_" + key for key in (
    "status", "basis", "years", "base_cash_flow", "net_debt", "target_value",
    "discount_rate", "terminal_growth", "implied_growth", "implied_growth_low_rate",
    "implied_growth_high_rate", "historical_growth", "forecast_growth", "growth_gap",
    "forecast_price", "forecast_price_status", "source", "created_at",
)]


def _finite(x) -> bool:
    if type(x) not in (int, float):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _usable_spread(rate: float, terminal: float) -> bool:
    # A one-point sensitivity step can turn an exact equality into a tiny
    # positive value in floating point (e.g. 7% - 1% against 6%).
    return rate > 0 and terminal > -1 and rate - terminal > 1e-12


def _check_rates(rate: float, terminal: float) -> None:
    if not (_finite(rate) and _finite(terminal) and rate <= 1 and _usable_spread(rate, terminal)):
        raise ValueError("expected 0 < discount rate <= 1 and -1 < terminal_growth < discount rate")


def settings(raw: dict | None) -> dict:
    """Validate all assumptions up front, including codes outside the current universe."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys() - {"overrides"}:
        raise ValueError("unknown setting or invalid object")
    cfg = {**DEFAULTS, "overrides": {}, **raw}
    if not isinstance(cfg["enabled"], bool):
        raise ValueError("enabled must be boolean")
    if type(cfg["years"]) is not int or not 1 <= cfg["years"] <= 30:
        raise ValueError("years must be an integer from 1 to 30")
    _check_rates(cfg["equity_cost"], cfg["terminal_growth"])
    if not isinstance(cfg["overrides"], dict):
        raise ValueError("overrides must be an object keyed by stock code")
    for code, entry in cfg["overrides"].items():
        if not isinstance(code, str) or not re.fullmatch("[A-Z0-9]{4}", code) or not isinstance(entry, dict):
            raise ValueError("expected four-character stock code and an assumptions object")
        basis = entry.get("basis", "equity_proxy")
        allowed = {"basis", "source", "created_at", "forecast_growth", "terminal_growth"}
        if basis == "fcff":
            allowed.update({"fcff", "net_debt", "wacc"})
            if not (_finite(entry.get("fcff")) and entry["fcff"] > 0 and _finite(entry.get("net_debt"))):
                raise ValueError(f"{code}: positive fcff and explicit net_debt in JPY required")
            rate = entry.get("wacc")
        elif basis == "equity_proxy":
            allowed.add("equity_cost")
            rate = entry.get("equity_cost", cfg["equity_cost"])
        else:
            raise ValueError(f"{code}: invalid basis")
        if set(entry) - allowed:
            raise ValueError(f"{code}: unknown or incompatible assumptions")
        _check_rates(rate, entry.get("terminal_growth", cfg["terminal_growth"]))
        if "forecast_growth" in entry and not (
                _finite(entry["forecast_growth"]) and -1 < entry["forecast_growth"] <= 10):
            raise ValueError(f"{code}: forecast_growth must be in (-1, 10]")
        if not isinstance(entry.get("source"), str) or not entry["source"].strip():
            raise ValueError(f"{code}: source required")
        try:
            created = dt.datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00"))
            if created.tzinfo is None:
                raise ValueError
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{code}: created_at needs an ISO timestamp with time zone") from exc
    return cfg


def _multiple(growth: float, rate: float, terminal: float, years: int) -> float:
    """PV per unit of year-zero cash flow. Terminal cash flow starts in year N+1."""
    ratio = (1 + growth) / (1 + rate)
    value = (1 + terminal) / (rate - terminal)
    for _ in range(years):
        value = (1 + value) * ratio
    return value


def implied_growth(base: float, target: float, rate: float, terminal: float, years: int) -> float | None:
    """Invert a monotone two-stage DCF. Never clip an unbracketed root to a boundary."""
    if not all(_finite(x) for x in (base, target, rate, terminal)):
        return None
    if not (base > 0 and target > 0 and _usable_spread(rate, terminal)
            and type(years) is int and 1 <= years <= 30):
        return None
    multiple = target / base
    low, high = -1.0, 10.0
    if not 0 < multiple <= _multiple(high, rate, terminal, years):
        return None
    for _ in range(60):
        mid = (low + high) / 2
        if _multiple(mid, rate, terminal, years) < multiple:
            low = mid
        else:
            high = mid
    result = (low + high) / 2
    if not math.isclose(_multiple(result, rate, terminal, years), multiple, rel_tol=1e-10):
        return None
    return result


def diagnose(record: dict, cfg: dict, cutoff: dt.datetime) -> dict:
    """Use only the frozen market cap, audited FYs and contemporaneous assumptions."""
    values = dict.fromkeys(COLUMNS)

    def finish(status: str) -> dict:
        values["reverse_dcf_status"] = status
        return values

    if not cfg["enabled"]:
        return finish("disabled")
    if record.get("instrument_type") != "stock" or record.get("model_scope") != "nonfinancial":
        return finish("out_of_scope")
    price, cap = record.get("price"), record.get("market_cap")
    if not _finite(price) or price <= 0:
        return finish("missing_price")
    if not _finite(cap) or cap <= 0:
        return finish("missing_market_cap")

    entry = cfg["overrides"].get(record["code"], {})
    if entry and dt.datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00")) > cutoff:
        return finish("unavailable_as_of")
    basis = entry.get("basis", "equity_proxy")
    years = cfg["years"]
    terminal = entry.get("terminal_growth", cfg["terminal_growth"])
    rate = entry["wacc"] if basis == "fcff" else entry.get("equity_cost", cfg["equity_cost"])
    values.update(reverse_dcf_basis=basis, reverse_dcf_years=years, reverse_dcf_discount_rate=rate,
                  reverse_dcf_terminal_growth=terminal, reverse_dcf_source=entry.get("source"),
                  reverse_dcf_created_at=entry.get("created_at"))

    if basis == "fcff":
        base = float(entry["fcff"])
        debt = float(entry["net_debt"])
        values["reverse_dcf_net_debt"] = debt
    else:
        # Do not treat total liabilities as interest-bearing debt. The proxy assumes
        # zero net borrowing and discounts CFO + CFI directly as equity cash flow.
        if record.get("annual_stale") or "financial_collection_stale" in (record.get("common_issues") or []):
            return finish("stale_financials")
        history = record.get("financial_history_audit", [])
        if not isinstance(history, list) or any(not isinstance(fy, dict) for fy in history[:3]):
            return finish("invalid_inputs")
        history = history[:3]
        if (not record.get("annual_comparable") or len(history) != 3
                or any(fy.get("currency") != "JPY" for fy in history)):
            return finish("incomparable_history")
        flows = []
        for fy in history:
            cfo, cfi = fy.get("operating_cash_flow"), fy.get("investing_cash_flow")
            if not (_finite(cfo) and _finite(cfi)):
                return finish("missing_cash_flow")
            flow = float(cfo) + float(cfi)
            if cfo <= 0 or flow <= 0:
                return finish("unstable_cash_flow")
            if not math.isfinite(flow):
                return finish("invalid_inputs")
            flows.append(flow)
        base = median(flows)
        debt = 0.0
        historical = math.sqrt(flows[0] / flows[2]) - 1
        if math.isfinite(historical):
            values["reverse_dcf_historical_growth"] = historical

    target = float(cap) + debt
    if not math.isfinite(target) or target <= 0:
        return finish("invalid_target")
    values.update(reverse_dcf_base_cash_flow=base, reverse_dcf_target_value=target)
    implied = implied_growth(base, target, rate, terminal, years)
    if implied is None:
        return finish("out_of_range")
    values.update(
        reverse_dcf_implied_growth=implied,
        reverse_dcf_implied_growth_low_rate=implied_growth(base, target, rate - .01, terminal, years),
        reverse_dcf_implied_growth_high_rate=implied_growth(base, target, rate + .01, terminal, years),
    )
    if "forecast_growth" in entry:
        forecast = entry["forecast_growth"]
        equity = base * _multiple(forecast, rate, terminal, years) - debt
        projected = (equity / cap) * price
        values.update(reverse_dcf_forecast_growth=forecast, reverse_dcf_growth_gap=forecast - implied)
        if 0 < projected < math.inf:
            values.update(reverse_dcf_forecast_price=projected, reverse_dcf_forecast_price_status="ok")
        else:
            values["reverse_dcf_forecast_price_status"] = "nonpositive_equity" if equity <= 0 else "invalid_price"
    return finish("ok")
