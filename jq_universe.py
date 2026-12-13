"""Independent A/B registration-candidate rules; never an order permission.

All thresholds and weights are explicit versioned defaults, not claims of
guaranteed investment performance. Inputs must be point-in-time audited by the
caller. This module does no I/O and never changes legacy screening fields.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict, dataclass, fields
from numbers import Real
from statistics import median
from typing import Any, Mapping

UNIVERSE_LOGIC_VERSION = "JQ-UNIVERSE-AB-2.3"
B_REFERENCE_LIMIT = 2
JST = dt.timezone(dt.timedelta(hours=9))


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (str, Real)):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _date(value: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _timestamp(value: Any) -> dt.datetime | None:
    try:
        result = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.astimezone(JST) if result.tzinfo is not None and result.utcoffset() is not None else None
    except (TypeError, ValueError):
        return None


def _unit(value: float) -> float:
    return max(0., min(1., value))


def _at_least(value: float, minimum: float) -> bool:
    """Allow roundoff at inclusive limits on computed ratios."""
    return value >= minimum or math.isclose(value, minimum, rel_tol=1e-12)


def _above(value: float, limit: float) -> bool:
    """Treat rounding at a strict boundary as equality."""
    return not _at_least(limit, value)


@dataclass(frozen=True)
class UniverseConfig:
    A_MIN_SALES_CAGR: float = .03
    A_MIN_OP_GROWTH_PCT: float = 5.
    A_MIN_FORWARD_GROWTH: float = .05
    A_MAX_PS: float = 2.
    A_MAX_PER: float = 60.
    # High-margin quality relief: prevent profitable high-OPM firms from being
    # auto-excluded solely by the flat PS <= 2.0 identity (PS = PER * NPM).
    A_HIGH_MARGIN_MIN_OPM: float = .15
    A_HIGH_MARGIN_MAX_PS: float = 4.5
    A_HIGH_MARGIN_MAX_FWD_PER: float = 25.
    # Risk-off defensive guards for A (main 6-12m swing route)
    A_RISK_OFF_MAX_ATR_PCT: float = .055
    A_RISK_OFF_MAX_VOL_ANNUAL: float = .65
    A_RISK_OFF_MAX_PER: float = 20.
    A_RISK_OFF_MAX_PS_VS_SECTOR: float = 2.5
    A_HIGH_INST_SHORT_WARN_RATIO: float = .03
    A_RISK_OFF_MAX_INST_SHORT_RATIO: float = .05
    # Forecast one-off special-profit distortion detection (FNP >> FOP)
    MAX_FORECAST_NP_TO_OP_RATIO: float = 1.15
    FORECAST_SPECIAL_PROFIT_EXCESS_GROWTH: float = .30
    B_MIN_SALES_CAGR: float = .10
    B_MIN_OP_GROWTH_PCT: float = 15.
    B_MIN_FORWARD_GROWTH: float = .15
    B_MAX_PS: float = 10.
    B_MAX_PER: float = 100.
    # Momentum route allows wider MA200 extension than value-growth route A (tightened in risk_off)
    B_MAX_MA200_DISTANCE: float = .30
    B_RISK_OFF_MAX_PER: float = 40.
    B_RISK_OFF_MAX_MA200_DISTANCE: float = .15
    B_RISK_OFF_MAX_ATR_PCT: float = .055
    B_RISK_OFF_MAX_VOL_ANNUAL: float = .65
    MIN_QUALITY_PASSES: int = 5
    MAX_PRICE_AGE_BD: int = 3
    MAX_MARGIN_AGE_BD: int = 3
    # Calibrated to liquid large/mid-cap Japanese equity distribution (~top 25%)
    B_MIN_SHORT_TO_VOLUME_20BD: float = .15
    B_MIN_SHORT_CHANGE_PCT: float = 0.
    B_YUTAI_GENERAL_SHORT_PCT: float = 75.
    B_YUTAI_SPIKE_CHANGE_PCT: float = 100.
    B_MIN_RETURN_63D: float = 0.
    B_MIN_RELATIVE_RETURN_63D: float = 0.
    B_MIN_TURNOVER_PERSISTENCE: float = 1.
    LONG_PRESSURE_TO_VOLUME: float = 10.
    LONG_PRESSURE_CHANGE_PCT: float = 10.
    LONG_EXTREME_CHANGE_PCT: float = 30.
    WEAK_PRICE_RETURN_21D: float = -.05
    A_WEIGHT_QUALITY: float = 30.
    A_WEIGHT_GROWTH: float = 25.
    A_WEIGHT_VALUATION: float = 30.
    A_WEIGHT_DEFENSE: float = 10.
    A_WEIGHT_TECHNICAL: float = 5.
    B_WEIGHT_QUALITY: float = 25.
    B_WEIGHT_GROWTH: float = 35.
    B_WEIGHT_VALUATION: float = 10.
    B_WEIGHT_TECHNICAL: float = 20.
    B_WEIGHT_SUPPLY: float = 10.

    @classmethod
    def from_mapping(cls, overrides: Mapping[str, Any] | None = None) -> "UniverseConfig":
        if overrides is not None and not isinstance(overrides, Mapping):
            raise ValueError("REGISTRATION_RULES must be an object or null")
        values = dict(overrides or {})
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("Unknown registration rule: " + ",".join(sorted(map(str, unknown))))
        result = cls(**values)
        result.validate()
        return result

    def validate(self) -> None:
        values = asdict(self)
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Registration rule must be a finite number: " + key)
            if key != "WEAK_PRICE_RETURN_21D" and value < 0:
                raise ValueError("Registration rule must be nonnegative: " + key)
        for key in ("MIN_QUALITY_PASSES", "MAX_PRICE_AGE_BD", "MAX_MARGIN_AGE_BD"):
            if not isinstance(values[key], int):
                raise ValueError("Registration rule must be an integer: " + key)
        if not 5 <= self.MIN_QUALITY_PASSES <= 7:
            raise ValueError("Registration quality requires at least 5 of 7 items")
        for route in ("A", "B"):
            for name in ("MIN_SALES_CAGR", "MIN_OP_GROWTH_PCT", "MIN_FORWARD_GROWTH", "MAX_PS", "MAX_PER"):
                if values[route + "_" + name] <= 0:
                    raise ValueError("Positive growth and valuation thresholds required")
            weights = [value for key, value in values.items() if key.startswith(route + "_WEIGHT_")]
            if not math.isclose(sum(weights), 100., rel_tol=0., abs_tol=1e-9):
                raise ValueError(route + " registration weights must sum to 100")
        for name in ("MIN_SALES_CAGR", "MIN_OP_GROWTH_PCT", "MIN_FORWARD_GROWTH", "MAX_PS", "MAX_PER"):
            if values["B_" + name] < values["A_" + name]:
                raise ValueError("B thresholds must be at least the corresponding A thresholds")
        if self.A_HIGH_MARGIN_MAX_PS < self.A_MAX_PS:
            raise ValueError("A_HIGH_MARGIN_MAX_PS must be at least A_MAX_PS")
        if self.A_HIGH_MARGIN_MAX_FWD_PER <= 0 or self.B_MAX_MA200_DISTANCE <= 0:
            raise ValueError("Positive high-margin PER and B MA200 distance thresholds required")
        if (self.A_RISK_OFF_MAX_ATR_PCT <= 0 or self.A_RISK_OFF_MAX_VOL_ANNUAL <= 0
                or self.A_RISK_OFF_MAX_PER <= 0 or self.A_RISK_OFF_MAX_PS_VS_SECTOR <= 0
                or self.A_RISK_OFF_MAX_INST_SHORT_RATIO <= 0
                or self.B_RISK_OFF_MAX_PER <= 0 or self.B_RISK_OFF_MAX_MA200_DISTANCE <= 0
                or self.B_RISK_OFF_MAX_ATR_PCT <= 0 or self.B_RISK_OFF_MAX_VOL_ANNUAL <= 0
                or self.MAX_FORECAST_NP_TO_OP_RATIO <= 0):
            raise ValueError("Positive risk-off and distortion guard thresholds required")
        if self.A_HIGH_MARGIN_MIN_OPM > 1. or self.B_YUTAI_GENERAL_SHORT_PCT > 100.:
            raise ValueError("Percentage/ratio threshold out of range")
        if self.B_MIN_SHORT_TO_VOLUME_20BD <= 0 or self.LONG_PRESSURE_TO_VOLUME <= 0:
            raise ValueError("Positive balance-to-volume thresholds required")
        if self.LONG_EXTREME_CHANGE_PCT < self.LONG_PRESSURE_CHANGE_PCT:
            raise ValueError("Extreme long-balance threshold must not be below caution threshold")
        if not -1 < self.WEAK_PRICE_RETURN_21D < 0:
            raise ValueError("Weak-price threshold must be a negative fractional return above -1")


def from_mapping(overrides: Mapping[str, Any] | None = None) -> UniverseConfig:
    return UniverseConfig.from_mapping(overrides)


def _metric(record: dict, name: str) -> float | None:
    states = record.get("margin_metric_states")
    if not isinstance(states, dict) or states.get(name) != "available":
        return None
    return _number(record.get(name))


def _change(record: dict, side: str) -> tuple[int | None, float | None]:
    """An available 20-session observation always wins, including a decline."""
    states = record.get("margin_metric_states") or {}
    for window in (20, 5):
        key = f"margin_{side}_change_{window}bd_pct"
        if isinstance(states, dict) and states.get(key) == "available":
            return window, _number(record.get(key))
    return None, None


def _has_forecast_special_profit(record: dict, rules: UniverseConfig) -> bool:
    """Detect one-off special-profit distortion where forecast NP vastly exceeds core OP.

    Requires BOTH FNP/FOP > threshold AND a sharp divergence from actuals (or core OP growth),
    so structural equity-method firms (e.g., shipping/trading houses with steady non-operating
    income where actual PER ~= forward PER) are not falsely flagged.
    """
    if record.get("guidance_status") != "valid":
        return False
    fnp = _number(record.get("forecast_net_income"))
    fop = _number(record.get("forecast_operating_income"))
    if fnp is None or fop is None or fnp <= 0 or fop <= 0:
        return False
    if fnp / fop <= rules.MAX_FORECAST_NP_TO_OP_RATIO:
        return False
    fwd_np = _number(record.get("forward_np_change"))
    fwd_op = _number(record.get("forward_op_change"))
    per_act = _number(record.get("per_actual"))
    per_fwd = _number(record.get("per_forward"))
    growth_gap = (fwd_np is not None and fwd_op is not None
                  and _above(fwd_np - fwd_op, rules.FORECAST_SPECIAL_PROFIT_EXCESS_GROWTH))
    per_gap = (per_act is not None and per_fwd is not None and per_fwd > 0
               and (per_act / per_fwd) > 1.5)
    return bool(growth_gap or per_gap)


def _growth(record: dict, rules: UniverseConfig, route: str, *, special_profit_distorted: bool = False) -> dict:
    cutoff = _timestamp(record.get("information_cutoff"))
    disclosed = _timestamp(record.get("forward_guidance_disclosed"))
    target, financial = _date(record.get("guidance_target")), _date(record.get("financial_asof"))
    forecast = _number(record.get("forecast_net_income"))
    valid = (record.get("guidance_status") == "valid" and cutoff is not None
             and disclosed is not None and disclosed <= cutoff and target is not None
             and financial is not None and target > financial and forecast is not None)
    fwd_np = _number(record.get("forward_np_change")) if valid else None
    fwd_op = _number(record.get("forward_op_change")) if valid else None
    # Use core operating-profit guidance alongside net-income guidance so
    # extraordinary tax/special-loss noise does not penalize genuine core growth,
    # while never masking a severe net-income drop (<= -30%) and never letting
    # one-off special profit inflate forward growth.
    effective_fwd = fwd_np
    fwd_basis = "forward_np_change"
    if (valid and forecast > 0 and fwd_op is not None
            and (fwd_np is None or _above(fwd_np, -.30))):
        if special_profit_distorted:
            effective_fwd = fwd_op
            fwd_basis = "forward_op_change_special_profit_adjusted"
        elif fwd_np is None or fwd_op > fwd_np:
            effective_fwd = fwd_op
            fwd_basis = "forward_op_change"
    values = {"sales_cagr": _number(record.get("sales_cagr")),
              "op_income_yoy_pct": _number(record.get("op_income_yoy_pct")),
              "forward_np_change": effective_fwd}
    limits = {"sales_cagr": getattr(rules, route + "_MIN_SALES_CAGR"),
              "op_income_yoy_pct": getattr(rules, route + "_MIN_OP_GROWTH_PCT"),
              "forward_np_change": getattr(rules, route + "_MIN_FORWARD_GROWTH")}
    missing, failed, notes = [], [], []
    for key, value in values.items():
        if value is None:
            missing.append("growth_unavailable:" + key)
        elif not _at_least(value, limits[key]):
            failed.append("growth_below_threshold:" + key)
    if not valid:
        missing.append("guidance_unverified_or_unavailable")
    if valid and forecast <= 0:
        failed.append("forecast_loss_or_zero")
    if valid and special_profit_distorted:
        notes.append("forecast_special_profit_distortion")
    if valid and fwd_basis == "forward_op_change" and fwd_np is not None and fwd_np < 0:
        notes.append("forward_np_decline_offset_by_op_growth")
    if valid and fwd_op is not None and fwd_op <= -.15 and (fwd_np is None or fwd_np >= limits["forward_np_change"]):
        notes.append("forward_op_contraction_vs_np_growth")
    contradiction = any(value is not None and value <= 0 for value in values.values()) or (valid and forecast <= 0)
    state = "contradicted" if contradiction else "mixed" if failed else "insufficient" if missing else "confirmed"
    score = rev_basis = rev_rate = interim_op = None
    if not any(value is None for value in values.values()):
        base = sum(_unit(value / (3 * limits[key])) for key, value in values.items()) / 3
        # Incorporate earnings-revision (PEAD) and interim operating momentum
        # as bounded adjustments when available (zero penalty when missing).
        adj = 0.
        rev_rate = _number(record.get("forecast_op_revision_rate"))
        if rev_rate is not None:
            rev_basis = "forecast_op_revision_rate"
        elif not special_profit_distorted:
            rev_rate = _number(record.get("forecast_revision_rate"))
            if rev_rate is not None:
                rev_basis = "forecast_revision_rate"
        if rev_rate is not None:
            adj += max(-.12, min(.15, rev_rate / .20 * .15))
        interim_op = _number(record.get("interim_op_income_yoy_pct"))
        if interim_op is not None:
            adj += max(-.10, min(.10, (interim_op - limits["op_income_yoy_pct"]) / (3 * limits["op_income_yoy_pct"]) * .10))
        score = _unit(base + adj)
    return {"state": state, "reasons": failed + missing, "missing": missing, "failed": failed,
            "values": values, "thresholds": limits, "unit_score": score,
            "revision_basis": rev_basis, "revision_rate": rev_rate, "interim_op_income_yoy_pct": interim_op,
            "forward_growth_basis": fwd_basis, "notes": notes}


def _supply(record: dict, rules: UniverseConfig) -> dict:
    problems = []
    cutoff = _timestamp(record.get("information_cutoff"))
    credit_cutoff = _timestamp(record.get("margin_information_cutoff"))
    available = _timestamp(record.get("margin_available_at"))
    price_day = _date(record.get("price_asof_date"))
    credit_price_day = _date(record.get("margin_price_asof_date"))
    application, publication = _date(record.get("margin_reference_date")), _date(record.get("margin_pub_date"))
    if record.get("registration_margin_reference_date_mismatch") is True:
        problems.append("margin_reference_date_mismatch")
    if (record.get("registration_margin_input_mode") == "explicit_margin_snapshot"
            and record.get("registration_margin_last_attempt_status") != "complete"):
        problems.append("margin_attempt_unverified:" + str(record.get("registration_margin_last_attempt_status") or "not_collected"))
    if record.get("margin_diagnostic_status") != "available":
        problems.append("margin_unavailable:" + str(record.get("margin_diagnostic_status", "unknown")))
    if record.get("margin_validation_state") != "valid" or record.get("margin_target_state") != "applicable":
        problems.append("margin_contract_unverified")
    if cutoff is None or credit_cutoff != cutoff:
        problems.append("margin_cutoff_mismatch_or_unknown")
    if available is None or cutoff is None or available > cutoff:
        problems.append("margin_not_observed_by_cutoff")
    if price_day is None or credit_price_day != price_day or application is None:
        problems.append("margin_price_basis_unknown_or_mismatch")
    elif application > price_day or record.get("margin_after_price_asof") is True:
        problems.append("margin_after_price_asof")
    if record.get("margin_frequency") == "daily":
        if publication is None or cutoff is None or publication > cutoff.date():
            problems.append("margin_publication_unverified")
        elif application is None or publication <= application:
            problems.append("margin_publication_order_invalid")
        if publication is not None and available is not None and available.date() < publication:
            problems.append("margin_observed_before_publication")
    age = _metric(record, "margin_application_age_bd")
    if age is None or age < 0:
        problems.append("margin_age_unknown")
    elif age > rules.MAX_MARGIN_AGE_BD:
        problems.append("margin_stale")
    price_age = _number(record.get("registration_price_age_bd"))
    if price_age is None or price_age < 0 or price_age > rules.MAX_PRICE_AGE_BD:
        problems.append("price_not_fresh_for_supply_comparison")
    short_window, short_change = _change(record, "short")
    std_short_window, std_short_change = _change(record, "std_short")
    long_window, long_change = _change(record, "long")
    short_level = _metric(record, "margin_short_to_volume_20bd")
    std_short_level = _metric(record, "margin_std_short_to_volume_20bd")
    long_level = _metric(record, "margin_long_to_volume_20bd")
    short = _metric(record, "margin_short")
    std_short = _metric(record, "margin_short_std")
    general_short = _metric(record, "margin_short_neg")
    general_short_pct = _metric(record, "margin_general_short_pct")
    metric_reasons = record.get("margin_metric_reasons") or {}
    if ((isinstance(metric_reasons, dict) and metric_reasons.get("margin_general_short_pct") == "general_short_exceeds_total")
            or (short is not None and any(v is not None and not 0 <= v <= short for v in (general_short, std_short)))
            or (short is not None and general_short is not None and std_short is not None
                and general_short + std_short != short)
            or (general_short_pct is not None and not 0 <= general_short_pct <= 100)
            or (short_level is not None and std_short_level is not None and not 0 <= std_short_level <= short_level)):
        problems.append("margin_short_breakdown_mismatch")

    # Old saved screening rows had a transport status but no coverage proof.
    # A standalone ratio input without transport metadata remains supported.
    inst_complete = (record.get("short_report_status", "complete") == "complete"
                     and record.get("short_report_coverage_complete", "short_report_status" not in record) is True)
    inst_short_ratio = _number(record.get("short_report_observed_ratio_sum")) if inst_complete else None

    # Detect Japanese retail shareholder-perk (yutai) cross-trade pollution:
    # general margin short spikes massively before record dates and settles
    # via delivery without short-squeeze pressure.
    yutai_suspected = False
    if not problems and general_short_pct is not None and general_short_pct >= rules.B_YUTAI_GENERAL_SHORT_PCT:
        if (short_change is not None and short_change >= rules.B_YUTAI_SPIKE_CHANGE_PCT) or (
                short_level is not None and short_level >= 1.0
                and std_short_level is not None and std_short_level < rules.B_MIN_SHORT_TO_VOLUME_20BD):
            yutai_suspected = True

    # Use the same basis for balance, turnover, and change even if one is missing.
    if yutai_suspected:
        eff_short, eff_short_level = std_short, std_short_level
        eff_short_window, eff_short_change = std_short_window, std_short_change
        eff_short_basis = "standardized_margin_short_yutai_filtered"
    else:
        eff_short, eff_short_level = short, short_level
        eff_short_window, eff_short_change = short_window, short_change
        eff_short_basis = "total_margin_short"
    short_positive = eff_short > 0 if eff_short is not None else None
    # Older inputs may contain the verified ratio alone. Its positive denominator
    # establishes the sign without reconstructing a share count from a rounded ratio.
    if (yutai_suspected and "margin_short_std" not in record
            and "margin_short_std" not in record["margin_metric_states"] and std_short_level is not None):
        short_positive = std_short_level > 0

    warnings, observations = [], []
    if not inst_complete:
        warnings.append("institutional_short_coverage_incomplete")
    change21 = _number(record.get("return_21d"))
    if not problems:
        if yutai_suspected:
            warnings.append("yutai_cross_suspected_general_short_dominant")
        if (long_level is not None and long_level >= rules.LONG_PRESSURE_TO_VOLUME
                and long_change is not None and change21 is not None and change21 <= rules.WEAK_PRICE_RETURN_21D):
            if long_change >= rules.LONG_EXTREME_CHANGE_PCT:
                warnings.append("extreme_long_balance_growth_with_weak_price")
            elif long_change >= rules.LONG_PRESSURE_CHANGE_PCT:
                warnings.append("long_balance_growth_with_weak_price")
        if eff_short_change is not None and eff_short_change > 0 and change21 is not None:
            if change21 <= rules.WEAK_PRICE_RETURN_21D:
                warnings.append("short_balance_growth_with_weak_price")
            elif change21 >= 0:
                observations.append("short_balance_growth_with_nonnegative_price_return")
        if record.get("margin_ratio_state") == "zero_short_balance":
            observations.append("zero_short_balance_not_low_ratio")
        if inst_short_ratio is not None and _at_least(inst_short_ratio, .01):
            observations.append("institutional_short_report_observed")
    return {"state": "unassessed" if problems else "caution" if warnings else "observed",
            "reasons": sorted(set(problems)), "warnings": warnings, "observations": observations,
            "short_window_bd": eff_short_window, "short_change_pct": eff_short_change,
            "total_short_window_bd": short_window, "total_short_change_pct": short_change,
            "std_short_window_bd": std_short_window, "std_short_change_pct": std_short_change,
            "long_window_bd": long_window, "long_change_pct": long_change,
            "short_balance": eff_short, "short_balance_positive": short_positive,
            "total_short_balance": short, "std_short_balance": std_short,
            "short_to_volume_20bd": eff_short_level,
            "total_short_to_volume_20bd": short_level, "std_short_to_volume_20bd": std_short_level,
            "general_short_pct": general_short_pct, "yutai_cross_suspected": yutai_suspected,
            "short_basis": eff_short_basis, "institutional_short_ratio_sum": inst_short_ratio,
            "long_to_volume_20bd": long_level,
            "comparison_valid": not problems}


def _scoring_fcf_yield(record: dict, latest: float | None) -> tuple[float | None, str]:
    """Use all three comparable fiscal years, including investment outflows."""
    # Only standalone legacy rows omit the audit key entirely. An incomplete
    # audit must never replace a low median with a favorable single year.
    if "financial_history_audit" not in record and latest is not None:
        return latest, "latest"
    cap = _number(record.get("market_cap"))
    history = record.get("financial_history_audit")
    if (record.get("annual_comparable") is not True or cap is None or cap <= 0
            or not isinstance(history, list) or len(history) < 3):
        return None, "missing"
    flows = []
    for fy in history[:3]:
        if not isinstance(fy, dict) or fy.get("currency") != "JPY":
            return None, "missing"
        cfo = _number(fy.get("operating_cash_flow"))
        cfi = _number(fy.get("investing_cash_flow"))
        if cfo is None or cfi is None or not math.isfinite(cfo + cfi):
            return None, "missing"
        flows.append(cfo + cfi)
    value = median(flows) / cap
    return (value, "median_3y") if math.isfinite(value) else (None, "missing")


def _defense_units(record: dict) -> dict[str, float | None]:
    """Keep each input's slot even when its evidence is unavailable."""
    vol = _number(record.get("vol_annual_20d"))
    atr = _number(record.get("atr_14_pct"))
    mdd = _number(record.get("max_drawdown"))
    eq = _number(record.get("equity_ratio"))
    return {
        "vol_annual_20d": _unit((.65 - vol) / .50) if vol is not None and vol >= 0 else None,
        "atr_14_pct": _unit((.062 - atr) / .050) if atr is not None and atr >= 0 else None,
        "max_drawdown": _unit((.60 + mdd) / .50) if mdd is not None and mdd <= 0 else None,
        "equity_ratio": _unit((eq - .20) / .50) if eq is not None else None,
    }


def _previous_a_score(components: dict, rules: UniverseConfig, base_val: float,
                      pbr_unit: float | None, latest_fcf: float | None, defense: list[float]) -> float:
    """Compare 2.2 valuation and defense weights holding today's other inputs fixed."""
    extras = [] if pbr_unit is None else [pbr_unit]
    if latest_fcf is not None:
        extras.append(_unit((latest_fcf + .02) / .10))
    valuation = .70 * base_val + .30 * (sum(extras) / len(extras)) if extras else base_val
    old = dict(components)
    old["valuation"] = valuation * rules.A_WEIGHT_VALUATION
    old["defense"] = (sum(defense) / len(defense) if defense else .5) * rules.A_WEIGHT_DEFENSE
    return sum(old.values())


def _b_reference(record, rules, hold, excluded, components, growth, strict_eligible, supply=None):
    """Manual review keeps the financial gates and audited credit observations."""
    allowed = {"short_balance_to_volume_below_threshold", "short_balance_not_accumulating",
               "price_condition:downtrend_wait", "price_condition:overheated_wait", "price_condition:pullback_wait",
               "momentum_wait:return_63d", "momentum_wait:return_rel_topix_63d",
               "momentum_wait:turnover_persistence", "score_components_unavailable"}
    # Only a short daily history may waive the change requirement. Invalid
    # observations, corporate actions, and zero baselines remain blockers.
    states, reasons = record.get("margin_metric_states") or {}, record.get("margin_metric_reasons") or {}
    chg_prefix = ("margin_std_short_change_"
                  if isinstance(supply, dict) and supply.get("short_basis") == "standardized_margin_short_yutai_filtered"
                  else "margin_short_change_")
    if isinstance(states, dict) and isinstance(reasons, dict) and all(states.get(f"{chg_prefix}{n}bd_pct") == "unavailable"
           and reasons.get(f"{chg_prefix}{n}bd_pct") in {"margin_history_insufficient", "daily_history_insufficient"}
           for n in (5, 20)):
        allowed.add("short_evidence_missing:short_change_pct")
    blockers = set(hold + excluded) - allowed
    if growth["state"] != "confirmed":
        blockers.add("reference_growth_unconfirmed")
    parts = {key: components[key] for key in ("quality", "growth", "valuation")}
    if any(_number(value) is None for value in parts.values()):
        blockers.add("reference_score_incomplete")
    candidate = not strict_eligible and not blockers
    return {
        "registration_b_reference_candidate": candidate,
        "registration_b_reference_score": sum(parts.values()) if candidate else None,
        "registration_b_reference_score_max": sum(getattr(rules, "B_WEIGHT_" + key.upper()) for key in parts),
        "registration_b_reference_components": parts,
        "registration_b_reference_cautions": sorted(set(hold + excluded) - {"score_components_unavailable"}) if candidate else [],
        "registration_b_reference_blockers": sorted(blockers),
    }


def evaluate(record: dict, rules: UniverseConfig | Mapping[str, Any] | None = None) -> dict:
    """Return new registration_* fields; do not mutate record or legacy scores."""
    rules = rules if isinstance(rules, UniverseConfig) else UniverseConfig.from_mapping(rules)
    rules.validate()
    input_issues, hold, excluded, warnings = [], [], [], list(record.get("light_issues") or [])
    for key in ("common_issues", "financial_issues", "light_issues"):
        if record.get(key):
            input_issues.extend(key + ":" + str(issue) for issue in record[key])
    if record.get("instrument_type") != "stock":
        excluded.append("not_ordinary_stock")
    if record.get("model_scope") == "financial":
        excluded.append("outside_nonfinancial_model")
    elif record.get("model_scope") != "nonfinancial":
        input_issues.append("model_scope_unknown")
    if record.get("confirmed_severe_risk") is True:
        excluded.append("confirmed_severe_risk")
    input_issues.extend("liquidity_unavailable:" + key for key in (record.get("liquidity_missing_inputs") or []))
    for key in ("liquidity_ok", "market_cap_ok", "Q1", "Q2", "op_income_stable"):
        if record.get(key) is False:
            excluded.append(key + "_failed")
        elif record.get(key) is not True:
            input_issues.append(key + "_unknown")
    if record.get("annual_comparable") is not True:
        input_issues.append("annual_history_not_comparable" if record.get("annual_comparable") is False
                            else "annual_comparable_unknown")
    if record.get("consolidation_scope_changed") is True:
        warnings.append("consolidation_scope_changed_review")
    if record.get("ma_asset_expansion_watch") is True:
        warnings.append("ma_asset_expansion_watch")
    if record.get("annual_stale") is not False:
        input_issues.append("annual_stale_or_unknown")
    if _number(record.get("critical_missing_count")) != 0:
        input_issues.append("critical_financial_fields_missing_or_unknown")
    count, passes = _number(record.get("summary_quality_available")), _number(record.get("summary_quality_score"))
    if count != 7 or passes is None or not passes.is_integer() or not 0 <= passes <= 7:
        input_issues.append("summary_quality_incomplete_or_invalid")
        if (count is not None and count.is_integer() and 0 <= count < 7 and passes is not None
                and passes.is_integer() and 0 <= passes <= count and passes + (7 - count) < rules.MIN_QUALITY_PASSES):
            excluded.append("financial_quality_below_threshold")
    elif passes < rules.MIN_QUALITY_PASSES:
        excluded.append("financial_quality_below_threshold")
    if record.get("market_regime") not in {"risk_on", "neutral", "risk_off"}:
        input_issues.append("market_regime_unknown")
    elif record.get("market_regime") == "risk_off":
        warnings.append("market_risk_off")
    if record.get("earnings_blackout") is True:
        hold.append("earnings_blackout")
    if record.get("earnings_status") != "known":
        warnings.append("earnings_schedule_not_confirmed_pretrade_check_required")
    for key in ("accounting_risk", "governance_status"):
        if record.get(key) == "watch":
            hold.append(key + "_watch")
        else:
            warnings.append(key + "_not_comprehensively_verified")
    if record.get("earnings_quality_flag") == "watch":
        hold.append("earnings_quality_watch")
    elif record.get("earnings_quality_flag") == "caution":
        warnings.append("earnings_quality_mild_caution")

    peg_warning_set = set(record.get("peg_warnings") or [])
    oneoff_warnings = {"extremely_low_possible_oneoff", "eps_growth_too_high_oneoff_risk"}
    has_oneoff_warning = bool(oneoff_warnings.intersection(peg_warning_set))
    # Core operating verification for route B: genuine operating hyper-growth
    # with verified accrual & valid forward OP guidance may waive ONLY the
    # EPS > 80% guard (never an extremely-low-PEG one-off warning).
    op_yoy_val = _number(record.get("op_income_yoy_pct"))
    accrual_val = _number(record.get("accrual_ratio"))
    fwd_op_val = _number(record.get("forward_op_change"))
    guidance_ok = record.get("guidance_status") == "valid"
    b_core_growth_verified = bool(
        "extremely_low_possible_oneoff" not in peg_warning_set
        and op_yoy_val is not None and _at_least(op_yoy_val, 30.)
        and record.get("Q2") is True
        and accrual_val is not None and accrual_val <= .12
        and guidance_ok and fwd_op_val is not None and _at_least(fwd_op_val, rules.B_MIN_FORWARD_GROWTH)
    )

    age = _number(record.get("registration_price_age_bd"))
    if age is None or age < 0:
        input_issues.append("price_age_unknown")
    elif age > rules.MAX_PRICE_AGE_BD:
        input_issues.append("price_stale")
    price_states = {"ma200_reclaim": "trend_transition", "above_ma200_near": "uptrend_continuation",
                    "above_ma200_extended": "overheated_wait", "below_ma200_basing": "basing_wait",
                    "below_ma200_downtrend": "downtrend_wait", "ma200_unknown": "unknown"}
    price_state = price_states.get(record.get("ma200_state"), "unknown")
    if record.get("below_ma200_downtrend") is True:
        price_state = "downtrend_wait"
    if record.get("above_ma200_extended") is True:
        price_state = "overheated_wait"
    adj_close = _number(record.get("adjusted_close"))
    price_cmp = adj_close if adj_close is not None else _number(record.get("price"))
    ma25, return21 = (_number(record.get(key)) for key in ("ma_25", "return_21d"))
    dist_ma200 = _number(record.get("distance_from_ma200"))
    is_pullback = (price_cmp is not None and ma25 is not None and return21 is not None
                   and price_cmp < ma25 and return21 < 0)
    if price_state in {"trend_transition", "uptrend_continuation"} and is_pullback:
        price_state = "pullback_wait"
    if price_state == "unknown":
        input_issues.append("price_condition:unknown")
    elif price_state in {"downtrend_wait", "pullback_wait"}:
        hold.append("price_condition:" + price_state)

    # External TradingBot (SMA50/SMA200 2-day & intraday ATR STOP) diagnostics
    extra_price_warnings = []
    if record.get("sma50_exit_2d") is True:
        extra_price_warnings.append("below_sma50_2d_external_bot_exit")
    atr_pct = _number(record.get("atr_14_pct"))
    vol_ann = _number(record.get("vol_annual_20d"))
    if atr_pct is not None and atr_pct >= .05:
        extra_price_warnings.append("high_intraday_stop_risk_atr")

    if price_state == "basing_wait":
        if count != 7 or passes is None or passes < 6:
            hold.append("basing_quality_requires_six_of_seven")
        if return21 is None:
            input_issues.append("basing_positive_return_unconfirmed")
        elif return21 <= 0:
            hold.append("basing_positive_return_unconfirmed")
        if record.get("recent_60d_low_update") is None:
            input_issues.append("basing_no_recent_low_update_unconfirmed")
        elif record.get("recent_60d_low_update") is not False:
            hold.append("basing_no_recent_low_update_unconfirmed")
        if record.get("market_regime") == "risk_off":
            hold.append("basing_market_risk_off")
    supply = _supply(record, rules)
    defense_units = _defense_units(record)
    observed_defense = [value for value in defense_units.values() if value is not None]
    out = {"registration_logic_version": UNIVERSE_LOGIC_VERSION,
           "registration_is_order_permission": False, "registration_price_state": price_state,
           "registration_price_warnings": sorted(set(
               [reason for reason in input_issues + hold if reason.startswith("price_") or reason == "earnings_blackout"]
               + (["price_condition:overheated_wait"] if price_state == "overheated_wait" else [])
               + extra_price_warnings)),
           "registration_supply_state": supply["state"], "registration_supply_reasons": supply["reasons"],
           "registration_supply_warnings": supply["warnings"],
           "registration_supply_observations": supply["observations"],
           "registration_supply_evidence": supply,
           "registration_horizon_primary": "6-12_months", "registration_horizon_secondary": "1-3_years"}
    quality = (None if count != 7 or passes is None or not passes.is_integer() or not 0 <= passes <= 7
               or record.get("op_income_stable") not in (True, False) or record.get("Q2") not in (True, False)
               else .6 * passes / 7 + .2 * int(record["op_income_stable"]) + .2 * int(record["Q2"]))
    ps, per = _number(record.get("ps")), _number(record.get("per"))
    per_fwd = _number(record.get("per_forward")) if guidance_ok else None
    special_profit_distorted = _has_forecast_special_profit(record, rules)
    use_fwd_per = per_fwd is not None and per_fwd > 0 and not special_profit_distorted
    eval_per = per_fwd if use_fwd_per else per
    eval_per_basis = ("forecast" if use_fwd_per
                      else (record.get("per_selected_basis") if eval_per is not None and record.get("per_selected_basis")
                            else "actual" if eval_per is not None else "unavailable"))
    out["registration_eval_per"] = eval_per
    out["registration_eval_per_basis"] = eval_per_basis
    out["registration_forecast_special_profit_distorted"] = special_profit_distorted
    sector_ps = _number(record.get("ps_vs_sector"))
    op_margin = _number(record.get("operating_margin"))
    pbr = _number(record.get("pbr"))
    fcf_yield = _number(record.get("fcf_yield"))
    scoring_fcf, fcf_basis = _scoring_fcf_yield(record, fcf_yield)
    pbr_unit = _unit(1. - pbr / 3.) if pbr is not None and pbr > 0 else None
    fcf_unit = _unit((scoring_fcf + .02) / .10) if scoring_fcf is not None else None
    out["registration_a_scoring_fcf_yield"] = scoring_fcf
    out["registration_a_scoring_fcf_basis"] = fcf_basis
    is_risk_off = record.get("market_regime") == "risk_off"
    inst_short = supply.get("institutional_short_ratio_sum")

    for route in ("a", "b"):
        prefix, upper = "registration_" + route + "_", route.upper()
        route_inputs, route_hold, route_excluded = list(input_issues), list(hold), list(excluded)
        route_warnings = list(warnings) + list(extra_price_warnings)
        if route == "b":
            route_inputs = [reason for reason in route_inputs if reason != "light_issues:sector_benchmark_insufficient"]
        if has_oneoff_warning:
            if route == "b" and b_core_growth_verified:
                route_warnings.append("high_growth_op_verified_oneoff_caution")
            else:
                route_hold.append("growth_oneoff_risk_review_required")

        # B can have a stricter or looser cap than the legacy MA200 classification.
        route_price_state = price_state
        if route == "b" and dist_ma200 is not None and price_state in {
                "trend_transition", "uptrend_continuation", "overheated_wait"}:
            cap = rules.B_MAX_MA200_DISTANCE
            if is_risk_off:
                cap = min(cap, rules.B_RISK_OFF_MAX_MA200_DISTANCE)
            if _above(dist_ma200, cap):
                route_price_state = "overheated_wait"
            elif price_state == "overheated_wait" and not is_pullback:
                route_price_state = "uptrend_continuation"
                route_warnings.append("momentum_extended_within_b_band")
        if route_price_state == "overheated_wait":
            route_hold.append("price_condition:overheated_wait")

        # External TradingBot alignment: during risk_off, hold stocks already in 2-day SMA50 EXIT state
        if is_risk_off and record.get("sma50_exit_2d") is True:
            route_hold.append("sma50_exit_2d_risk_off_wait")

        route_price_warnings = sorted(set(
            [reason for reason in route_inputs + route_hold if reason.startswith("price_") or reason == "earnings_blackout"]
            + extra_price_warnings))

        # Route A risk-off & institutional-short guards
        if route == "a":
            if inst_short is not None and _at_least(inst_short, rules.A_HIGH_INST_SHORT_WARN_RATIO):
                route_warnings.append("high_institutional_short_observed")
            if is_risk_off:
                if ((atr_pct is not None and atr_pct > rules.A_RISK_OFF_MAX_ATR_PCT)
                        or (vol_ann is not None and vol_ann > rules.A_RISK_OFF_MAX_VOL_ANNUAL)):
                    route_hold.append("high_volatility_risk_off_wait")
                if inst_short is not None and _at_least(inst_short, rules.A_RISK_OFF_MAX_INST_SHORT_RATIO):
                    route_hold.append("high_institutional_short_risk_off_wait")
                if eval_per is not None and eval_per > rules.A_RISK_OFF_MAX_PER:
                    route_hold.append("a_high_valuation_risk_off_wait")
                if sector_ps is not None and sector_ps > rules.A_RISK_OFF_MAX_PS_VS_SECTOR:
                    route_hold.append("sector_valuation_rich_risk_off_wait")
                if fcf_yield is not None and fcf_yield < 0:
                    route_warnings.append("negative_fcf_in_risk_off")
        elif is_risk_off:
            # Route B risk-off guards: prevent chasing high-PER / ultra-volatile momentum in down markets
            if ((atr_pct is not None and atr_pct > rules.B_RISK_OFF_MAX_ATR_PCT)
                    or (vol_ann is not None and vol_ann > rules.B_RISK_OFF_MAX_VOL_ANNUAL)):
                route_hold.append("high_volatility_risk_off_wait")
            if eval_per is not None and eval_per > rules.B_RISK_OFF_MAX_PER:
                route_hold.append("b_high_valuation_risk_off_wait")
            if inst_short is not None and _at_least(inst_short, rules.A_HIGH_INST_SHORT_WARN_RATIO):
                route_warnings.append("high_institutional_short_in_risk_off")

        growth = _growth(record, rules, upper, special_profit_distorted=special_profit_distorted)
        route_inputs.extend(growth["missing"])
        route_excluded.extend(growth["failed"])
        route_warnings.extend(growth["notes"])

        max_ps, max_per = getattr(rules, upper + "_MAX_PS"), getattr(rules, upper + "_MAX_PER")
        # High-margin relief on route A: profitable high-OPM companies are not killed by flat PS <= 2.0
        high_margin_relief = (
            route == "a"
            and op_margin is not None and op_margin >= rules.A_HIGH_MARGIN_MIN_OPM
            and eval_per is not None and 0 < eval_per <= rules.A_HIGH_MARGIN_MAX_FWD_PER
        )
        eff_max_ps = rules.A_HIGH_MARGIN_MAX_PS if high_margin_relief else max_ps
        if high_margin_relief and ps is not None and max_ps < ps <= eff_max_ps:
            route_warnings.append("high_margin_ps_relief_applied")

        if ps is None:
            route_inputs.append("ps_unknown")
        elif ps <= 0 or ps > eff_max_ps:
            route_excluded.append("ps_outside_route_range")

        if eval_per is None:
            route_inputs.append("per_unknown")
        elif eval_per <= 0 or eval_per > max_per:
            route_excluded.append("per_outside_route_range")

        if route == "a":
            base_val = None
            if pbr_unit is None:
                route_warnings.append("valuation_pbr_unavailable")
            if fcf_basis == "missing":
                route_warnings.append("valuation_fcf_unavailable")
            elif fcf_basis == "latest":
                route_warnings.append("valuation_fcf_latest_only")
            if sector_ps is None or sector_ps <= 0:
                route_inputs.append("sector_ps_comparison_unavailable")
                valuation = None
            elif ps is None or eval_per is None or ps <= 0 or eval_per <= 0:
                valuation = None
            else:
                # Nonlinear earnings-yield scoring preserves discrimination between PER 8 vs 15 vs 30
                ey_score = _unit((1. / eval_per) / .12)
                sec_ps_score = _unit(1. - sector_ps / 2.)
                ps_score = _unit(1. - ps / eff_max_ps)
                base_val = .40 * ey_score + .35 * sec_ps_score + .25 * ps_score
                # A missing input cannot transfer its weight to a higher-scoring one.
                valuation = .70 * base_val + .15 * ((pbr_unit or 0.) + (fcf_unit or 0.))
        else:
            valuation = None if ps is None or eval_per is None or ps <= 0 or eval_per <= 0 else (
                .5 * _unit(1. - ps / max_ps) + .5 * _unit(1. - eval_per / max_per))

        technical = {"uptrend_continuation": 1., "trend_transition": .9, "basing_wait": .65,
                     "overheated_wait": .2, "downtrend_wait": 0., "pullback_wait": 0.}.get(route_price_state)
        if route == "b":
            if supply["reasons"]:
                route_inputs.extend(supply["reasons"])
            if record.get("margin_frequency") != "daily":
                route_inputs.append("daily_margin_required")
            if supply["short_balance_positive"] is None:
                route_inputs.append("short_evidence_missing:short_balance")
            for key in ("short_to_volume_20bd", "short_change_pct"):
                if supply[key] is None:
                    route_inputs.append("short_evidence_missing:" + key)
            if not supply["reasons"]:
                if supply["short_balance_positive"] is False:
                    route_excluded.append("short_balance_not_positive")
                if supply["short_to_volume_20bd"] is not None and supply["short_to_volume_20bd"] < rules.B_MIN_SHORT_TO_VOLUME_20BD:
                    route_excluded.append("short_balance_to_volume_below_threshold")
                if supply["short_change_pct"] is not None and supply["short_change_pct"] <= rules.B_MIN_SHORT_CHANGE_PCT:
                    route_excluded.append("short_balance_not_accumulating")
            ret, relative, turnover = (_number(record.get(key)) for key in
                                       ("return_63d", "return_rel_topix_63d", "turnover_persistence"))
            for name, value, valid in (("return_63d", ret, ret is not None and ret > rules.B_MIN_RETURN_63D),
                                       ("return_rel_topix_63d", relative, relative is not None and relative >= rules.B_MIN_RELATIVE_RETURN_63D),
                                       ("turnover_persistence", turnover, turnover is not None and turnover >= rules.B_MIN_TURNOVER_PERSISTENCE)):
                if value is None:
                    route_inputs.append("momentum_unknown:" + name)
                elif not valid:
                    route_hold.append("momentum_wait:" + name)
            technical = None if any(value is None for value in (ret, relative, turnover)) else (
                .4 * _unit(ret / .30) + .3 * _unit(relative / .15) + .3 * _unit(turnover / 2))

        components = {"quality": None if quality is None else quality * getattr(rules, upper + "_WEIGHT_QUALITY"),
                      "growth": None if growth["unit_score"] is None else growth["unit_score"] * getattr(rules, upper + "_WEIGHT_GROWTH"),
                      "valuation": None if valuation is None else valuation * getattr(rules, upper + "_WEIGHT_VALUATION"),
                      "technical": None if technical is None else technical * getattr(rules, upper + "_WEIGHT_TECHNICAL")}
        if route == "a":
            components["defense"] = sum(observed_defense) / len(defense_units) * rules.A_WEIGHT_DEFENSE
            if len(observed_defense) < len(defense_units):
                route_warnings.append("defense_inputs_unverified")
        if route == "b":
            if (supply["reasons"] or supply["short_balance_positive"] is None
                    or supply["short_to_volume_20bd"] is None or supply["short_change_pct"] is None):
                components["supply"] = None
            else:
                lvl = _unit(supply["short_to_volume_20bd"] / 1.0)
                chg = _unit(supply["short_change_pct"] / 50.)
                inst = supply.get("institutional_short_ratio_sum")
                # Keep the base weights fixed when the optional institutional bonus is unavailable.
                bonus = _unit(inst / .05) if inst is not None and record.get("market_regime") in {"risk_on", "neutral"} else 0.
                components["supply"] = rules.B_WEIGHT_SUPPLY * (.45 * lvl + .40 * chg + .15 * bonus)
        score = None if any(value is None for value in components.values()) else sum(components.values())
        if score is None:
            route_inputs.append("score_components_unavailable")
        if route == "a":
            optional = {"pbr": pbr_unit, "fcf_yield": fcf_unit}
            missing = [key for key, value in {**optional, **defense_units}.items() if value is None]
            missing_weight = (.15 * rules.A_WEIGHT_VALUATION * sum(value is None for value in optional.values())
                              + rules.A_WEIGHT_DEFENSE * (1. - len(observed_defense) / len(defense_units)))
            out["registration_a_score_missing_inputs"] = missing
            out["registration_a_score_available_max"] = 100. - missing_weight if score is not None else None
            out["registration_a_score_upper_bound"] = min(100., score + missing_weight) if score is not None else None
            out["registration_a_score_previous"] = (
                _previous_a_score(components, rules, base_val, pbr_unit, fcf_yield, observed_defense)
                if score is not None and base_val is not None else None)
        route_hold.extend(route_inputs)
        status = "excluded" if route_excluded else "hold" if route_hold else "eligible"
        if route == "b":
            out.update(_b_reference(record, rules, route_hold, route_excluded, components, growth, status == "eligible", supply))
        out.update({prefix + "eligible": status == "eligible", prefix + "status": status,
                    prefix + "inputs_complete": not route_inputs,
                    prefix + "input_issues": sorted(set(route_inputs)),
                    prefix + "score": score, prefix + "components": components,
                    prefix + "reasons": sorted(set(route_excluded + route_hold)),
                    prefix + "warnings": sorted(set(route_warnings + supply["warnings"] +
                                                      (["supply_unassessed"] if supply["reasons"] else []))),
                    prefix + "price_state": route_price_state,
                    prefix + "price_warnings": route_price_warnings,
                    "registration_growth_" + route + "_state": growth["state"],
                    "registration_growth_" + route + "_evidence": growth,
                    prefix + "score_coverage": sum(value is not None for value in components.values()) / len(components)})
    out["registration_overlap"] = out["registration_a_eligible"] and out["registration_b_eligible"]
    out["registration_evidence"] = {key: record.get(key) for key in (
        "price_asof_date", "information_cutoff", "registration_price_age_bd", "financial_asof", "financial_disclosed_at",
        "sales_cagr", "op_income_yoy_pct", "interim_op_income_yoy_pct",
        "guidance_status", "guidance_target", "forward_guidance_disclosed",
        "forecast_net_income", "forward_np_change", "forward_op_change", "forecast_revision_rate",
        "forecast_op_revision_rate", "positive_cfo_years_3y", "cumulative_cfo_to_np_3y",
        "ps", "per", "per_forward", "ps_vs_sector", "pbr", "roe", "fwd_roe", "fcf_yield",
        "summary_quality_score", "summary_quality_available",
        "price", "ma_25", "ma_50", "distance_from_ma50", "distance_from_ma200",
        "atr_14_pct", "vol_annual_20d", "sma50_200_long_2d", "sma50_exit_2d",
        "return_21d", "return_63d", "return_rel_topix_63d", "turnover_persistence",
        "margin_long", "margin_short", "margin_short_std", "margin_short_neg", "margin_general_short_pct",
        "margin_ratio", "margin_ratio_state", "margin_reference_date", "margin_pub_date", "margin_available_at",
        "margin_frequency", "margin_application_age_bd", "margin_metric_reasons",
        "short_report_observed_ratio_sum", "short_report_active_holders", "short_report_status", "short_report_coverage_complete",
        "registration_margin_reference_date_mismatch")}
    return out


def reference_rank_key(record: dict) -> tuple:
    score = _number(record.get("registration_b_reference_score"))
    return (-(score if score is not None else -math.inf), str(record.get("code", "")))


def rank_key(record: dict, route: str = "a") -> tuple:
    """Deterministic within-route rank; never compare the two route scores."""
    if route not in {"a", "b"}:
        raise ValueError("Registration route must be 'a' or 'b'")
    prefix = "registration_" + route + "_"
    status = record.get(prefix + "status")
    score = _number(record.get(prefix + "score"))
    return ({"eligible": 0, "hold": 1, "excluded": 2}.get(status, 3),
            -(score if score is not None else -1.), str(record.get("code", "")))
