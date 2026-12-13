"""Parallel equity valuation scenarios for the frozen screening population.

Reported values are in JPY. Model availability, hypotheses and valuation
outputs are deliberately kept out of both registration scoring paths.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from statistics import median

import jq_dividend_model as ddm

VERSION = "JQ-VALUATION-1.0"
DEFAULTS = {"equity_cost": .08, "terminal_growth": .01, "years": 5}
COLUMNS = [
    "valuation_status", "valuation_methods", "valuation_warnings", "valuation_years",
    "valuation_override_status", "valuation_source", "valuation_created_at",
    "valuation_equity_cost", "valuation_terminal_growth", *ddm.COLUMNS,
    "residual_status", "residual_price", "residual_roe", "residual_income_first",
    "equity_book_per_share", "adjusted_nav_per_share", "asset_status",
    "cash_value_status", "cash_value_basis", "cash_value_price", "cash_value_base",
    "cash_value_path", "cash_value_net_debt", "roic_status", "roic", "wacc",
    "roic_wacc_spread", "nopat", "opening_invested_capital", "operating_tax_rate",
]


def _number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _positive(value) -> bool:
    return _number(value) and value > 0


def _check_rates(rate, growth):
    if not (_positive(rate) and rate <= 1 and _number(growth) and growth > -1 and rate - growth > 1e-12):
        raise ValueError("require 0 < discount rate <= 1 and -1 < terminal growth < discount rate")


def _instant(value) -> dt.datetime:
    if not isinstance(value, str):
        raise ValueError("ISO timestamp with time zone required")
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("explicit time zone required")
    return parsed


def settings(raw: dict | None) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys() - {"overrides"}:
        raise ValueError("invalid settings or unknown key")
    cfg = {**DEFAULTS, "overrides": {}, **raw}
    years = cfg["years"]
    if type(years) is not int or not 1 <= years <= 30:
        raise ValueError("years must be an integer in [1, 30]")
    _check_rates(cfg["equity_cost"], cfg["terminal_growth"])
    if not isinstance(cfg["overrides"], dict):
        raise ValueError("overrides must be keyed by stock code")
    allowed = {"source", "created_at", "equity_cost", "terminal_growth", "dividends",
               "fcff_path", "net_debt", "wacc", "opening_invested_capital", "tax_rate",
               "asset_adjustment"}
    for code, item in cfg["overrides"].items():
        if (not isinstance(code, str) or not re.fullmatch("[0-9A-Z]{4}", code)
                or not isinstance(item, dict) or set(item) - allowed):
            raise ValueError("invalid stock code or unknown assumption")
        if not isinstance(item.get("source"), str) or not item["source"].strip():
            raise ValueError(f"{code}: source required")
        _instant(item.get("created_at"))
        terminal = item.get("terminal_growth", cfg["terminal_growth"])
        _check_rates(item.get("equity_cost", cfg["equity_cost"]), terminal)
        for key in ("dividends", "fcff_path"):
            if key not in item:
                continue
            path = item[key]
            if (not isinstance(path, list) or len(path) != years or not all(map(_number, path))
                    or path[-1] <= 0 or (key == "dividends" and min(path) < 0)):
                raise ValueError(f"{code}: invalid {key} path, check years and final payment")
        if "asset_adjustment" in item and not _number(item["asset_adjustment"]):
            raise ValueError(f"{code}: expected a signed JPY asset adjustment")
        if "fcff_path" in item or "net_debt" in item:
            if "fcff_path" not in item or not _number(item.get("net_debt")):
                raise ValueError(f"{code}: specify both fcff_path and net_debt")
            _check_rates(item.get("wacc"), terminal)
        if "tax_rate" in item or "opening_invested_capital" in item:
            if not (_positive(item.get("opening_invested_capital")) and _number(item.get("tax_rate"))
                    and 0 <= item["tax_rate"] < 1 and _positive(item.get("wacc")) and item["wacc"] <= 1):
                raise ValueError(f"{code}: ROIC requires opening_invested_capital, tax_rate and wacc")
        if "wacc" in item and "fcff_path" not in item and "tax_rate" not in item:
            raise ValueError(f"{code}: WACC alone is not an enterprise valuation")
    return cfg


def _equity_price(equity: float, row: dict) -> float | None:
    """Keep the same share basis as the observed price and market cap."""
    estimate = (equity / row["market_cap"]) * row["price"]
    return estimate if _positive(estimate) else None


def _residual_and_assets(row, history, entry, out, invalid):
    if invalid:
        out.update(asset_status=invalid, residual_status=invalid)
        return
    current = history[0]
    book = current.get("shareholders_equity")
    if not _positive(book):
        out.update(asset_status="missing_positive_equity", residual_status="missing_positive_equity")
        return
    out["equity_book_per_share"] = _equity_price(book, row)
    out["asset_status"] = "book_only"
    if "asset_adjustment" in entry:
        adjusted = _equity_price(book + entry["asset_adjustment"], row)
        out.update(adjusted_nav_per_share=adjusted,
                   asset_status="adjusted" if adjusted else "nonpositive_equity")
    if row.get("annual_comparable") is not True or len(history) < 3:
        out["residual_status"] = "incomparable_history"
        return
    # ROE for each reported FY uses the equity at the beginning of that FY.
    returns = []
    for fy, previous in zip(history[:2], history[1:3]):
        profit, opening = fy.get("net_income"), previous.get("shareholders_equity")
        if not (_number(profit) and _positive(opening) and previous.get("currency") == "JPY"):
            out["residual_status"] = "missing_income_or_equity"
            return
        returns.append(profit / opening)
    rate, years = out["valuation_equity_cost"], out["valuation_years"]
    roe = sum(returns) / 2
    residual = (roe - rate) * book
    # Explicit scenario: absolute excess income fades linearly to zero at N+1.
    value = book + sum(residual * ((years + 1 - t) / years) / (1 + rate)**t
                       for t in range(1, years + 1))
    estimate = _equity_price(value, row)
    out.update(residual_roe=roe, residual_income_first=residual, residual_price=estimate,
               residual_status="ok" if estimate else "nonpositive_equity")


def _cash_value(row, history, entry, out, invalid):
    if row.get("model_scope") == "financial":
        return "financial_sector"
    if "fcff_path" in entry:
        if invalid == "missing_market_cap":
            return invalid
        path, debt = entry["fcff_path"], entry["net_debt"]
        wacc, growth = entry["wacc"], out["valuation_terminal_growth"]
        value = path[-1] * (1 + growth) / (wacc - growth)
        for flow in reversed(path):
            value = (flow + value) / (1 + wacc)
        price = _equity_price(value - debt, row)
        out.update(cash_value_basis="fcff_path", cash_value_path=path,
                   cash_value_net_debt=debt, cash_value_price=price)
        return "ok" if price else "nonpositive_equity"
    if invalid:
        return invalid
    if row.get("annual_comparable") is not True or len(history) < 3:
        return "incomparable_history"
    flows = []
    for fy in history[:3]:
        cfo, cfi = fy.get("operating_cash_flow"), fy.get("investing_cash_flow")
        if not (_number(cfo) and _number(cfi) and fy.get("currency") == "JPY"):
            return "missing_cash_flow"
        if cfo <= 0 or cfo + cfi <= 0:
            return "unstable_cash_flow"
        flows.append(cfo + cfi)
    if any(fy["investing_cash_flow"] > 0 for fy in history[:3]):
        out["valuation_warnings"].append("positive_investing_cash_flow")
    base = median(flows)
    price = _equity_price(base / out["valuation_equity_cost"], row)
    out.update(cash_value_basis="flat_equity_proxy", cash_value_price=price, cash_value_base=base)
    return "ok" if price else "invalid_inputs"


def _capital_return(row, history, entry, out, invalid):
    if row.get("model_scope") == "financial":
        return "financial_sector"
    if "tax_rate" not in entry:
        return "missing_capital_inputs"
    if invalid:
        return invalid
    if not history or history[0].get("currency") != "JPY" or not _number(history[0].get("operating_income")):
        return "missing_operating_income"
    nopat = history[0]["operating_income"] * (1 - entry["tax_rate"])
    invested = entry["opening_invested_capital"]
    roic = nopat / invested
    if not math.isfinite(roic):
        return "invalid_inputs"
    out.update(nopat=nopat, opening_invested_capital=invested, operating_tax_rate=entry["tax_rate"],
               roic=roic, roic_wacc_spread=roic - entry["wacc"])
    return "ok"


def diagnose(record: dict, cfg: dict, cutoff: dt.datetime) -> dict:
    """Evaluate applicable methods side by side without selecting the highest price."""
    out = dict.fromkeys(COLUMNS)
    out.update(valuation_methods=[], valuation_warnings=[], dividend_profile="unknown",
               valuation_status="out_of_scope", valuation_years=cfg["years"])
    if record.get("instrument_type") != "stock" or record.get("model_scope") not in {"financial", "nonfinancial"}:
        return out
    entry = cfg["overrides"].get(record.get("code"), {})
    out["valuation_override_status"] = "default"
    if entry:
        if _instant(entry["created_at"]) > cutoff:
            # Future inputs must not change coverage or prices at an earlier cutoff.
            entry = {}
            out["valuation_override_status"] = "unavailable_as_of"
            out["valuation_warnings"].append("later_override_ignored")
        else:
            out.update(valuation_override_status="applied", valuation_source=entry["source"],
                       valuation_created_at=entry["created_at"])
    rate = entry.get("equity_cost", cfg["equity_cost"])
    growth = entry.get("terminal_growth", cfg["terminal_growth"])
    out.update(valuation_equity_cost=rate, valuation_terminal_growth=growth)
    if record["model_scope"] != "financial":
        out["wacc"] = entry.get("wacc")
    history = record.get("financial_history_audit") or []
    if not isinstance(history, list) or any(not isinstance(fy, dict) for fy in history[:3]):
        out["valuation_status"] = "invalid_inputs"
        return out
    for fy in history[:3]:
        try:
            if _instant(fy.get("disclosed_at")) > cutoff:
                out["valuation_status"] = "future_disclosure"
                return out
        except ValueError:
            out["valuation_status"] = "unverified_disclosure"
            return out
    if not _positive(record.get("price")):
        out["valuation_status"] = "missing_price"
        return out
    invalid = None
    if not history or history[0].get("currency") != "JPY":
        invalid = "missing_jpy_financials"
    elif record.get("annual_stale") is not False or "financial_collection_stale" in (record.get("common_issues") or []):
        invalid = "stale_financials"
    if record.get("consolidation_scope_changed"):
        out["valuation_warnings"].append("consolidation_change")
    if record.get("earnings_quality_flag") == "watch" or record.get("registration_forecast_special_profit_distorted"):
        out["valuation_warnings"].append("earnings_quality")
    if record.get("market_cap_source") == "disclosed_shares_proxy":
        out["valuation_warnings"].append("shares_proxy")
    if record["model_scope"] == "financial" and ("tax_rate" in entry or "fcff_path" in entry):
        out["valuation_warnings"].append("financial_inputs_not_applicable")
    out.update(ddm.diagnose({**record, "information_cutoff": cutoff.isoformat()},
                            equity_cost=rate, terminal_growth=growth, years=cfg["years"],
                            dividends=entry.get("dividends")))
    out["roic_status"] = _capital_return(record, history, entry, out, invalid)
    if not _positive(record.get("market_cap")):
        invalid = "missing_market_cap"
    _residual_and_assets(record, history, entry, out, invalid)
    out["cash_value_status"] = _cash_value(record, history, entry, out, invalid)
    methods = [name for name, key in (("ddm", "ddm_price"), ("residual", "residual_price"),
                                     ("dcf", "cash_value_price")) if _positive(out[key])]
    out.update(valuation_methods=methods, valuation_status="ok" if methods else "unavailable")
    return out
