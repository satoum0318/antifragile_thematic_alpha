"""Read-only projections of the A/B registration-candidate results."""
from __future__ import annotations

import html
import math
from collections import Counter
from typing import Any

import jq_universe


_REVERSE_DCF_REASONS = {
    "out_of_scope": "評価対象外",
    "missing_market_cap": "時価総額を確認できません",
    "stale_financials": "財務情報が古い",
    "incomparable_history": "比較可能な財務履歴が不足（円建て3期が必要）",
    "missing_cash_flow": "キャッシュフローが不足",
    "unstable_cash_flow": "キャッシュフローが不安定（営業CFまたは営業CF＋投資CFが0以下の期あり）",
    "invalid_target": "評価対象額が無効",
    "out_of_range": "要求成長率が探索範囲外",
    "unavailable_as_of": "個別の前提が情報締切時点で利用不可",
    "missing_price": "株価を確認できません",
    "invalid_inputs": "入力値が無効",
}


LABELS = {
    "eligible": "適格", "hold": "保留", "excluded": "対象外",
    "confirmed": "成長根拠を確認", "insufficient": "成長根拠不足",
    "mixed": "成長指標が混在", "contradicted": "成長条件と矛盾",
    "unassessed": "未評価", "caution": "注意", "observed": "需給指標を確認",
    "trend_transition": "上昇への転換局面", "uptrend_continuation": "上昇継続",
    "basing_wait": "底固め・条件待ち", "overheated_wait": "過熱・条件待ち",
    "downtrend_wait": "下降・条件待ち", "pullback_wait": "反落・条件待ち",
    "quality": "財務品質", "growth": "成長", "valuation": "評価額", "defense": "ディフェンス", "technical": "価格局面", "supply": "信用需給",
    "supply_unassessed": "信用需給は未評価", "price_condition": "価格の条件待ち",
    "momentum_wait": "モメンタムの条件待ち", "momentum_unknown": "モメンタム未評価",
    "short_evidence_missing": "信用売残の根拠不足", "growth_below_threshold": "成長条件未達",
    "growth_unavailable": "成長指標の不足", "forward_np_change": "採点用予想成長率",
    "op_income_yoy_pct": "通期営業利益の前年比",
    "score_components_unavailable": "点数に必要な情報が不足",
    "short_balance_not_positive": "信用売残が正の値ではない",
    "short_balance_to_volume_below_threshold": "出来高に対する信用売残が条件未達",
    "short_balance_not_accumulating": "信用売残の積み上がりを未確認",
    "yutai_cross_suspected_general_short_dominant": "一般信用売残偏重（優待クロス疑い・制度売残で再評価）",
    "institutional_short_report_observed": "機関投資家の空売り残高報告あり（公表対象観測値）",
    "institutional_short_coverage_incomplete": "機関空売りの履歴未確認（保留・加点に使用せず）",
    "margin_short_breakdown_mismatch": "信用売残の総数と一般・制度の内訳が不一致",
    "below_sma50_2d_external_bot_exit": "2営業日連続SMA50割れ（外部Bot日足EXIT相当・要注意）",
    "high_intraday_stop_risk_atr": "日次ATR14>=5%（場中ストップ耐性に注意）",
    "high_volatility_risk_off_wait": "市場risk_off時の超高ボラ保留",
    "market_risk_off": "市場レジーム：risk_off（下落警戒）",
    "sma50_exit_2d_risk_off_wait": "市場risk_off時の2日連続SMA50割れ（外部Bot EXIT相当・保留）",
    "forecast_special_profit_distortion": "会社予想純利益が予想営業利益を大幅超過（特別利益偏重のため本業基準で評価）",
    "high_institutional_short_observed": "機関投資家の空売り残高報告が高水準（3%以上・需給警戒）",
    "high_institutional_short_risk_off_wait": "市場risk_off時の機関空売り集中（5%以上・保留）",
    "high_institutional_short_in_risk_off": "市場risk_off時の機関空売り報告が高水準（3%以上・加点停止）",
    "sector_valuation_rich_risk_off_wait": "市場risk_off時の業種比PS割高（2.5倍超・保留）",
    "a_high_valuation_risk_off_wait": "市場risk_off時のA枠高PER保留（20倍超）",
    "b_high_valuation_risk_off_wait": "市場risk_off時のB枠高PER保留（40倍超）",
    "negative_fcf_in_risk_off": "市場risk_off時のフリーキャッシュフロー赤字（投資流出を確認）",
    "forward_np_decline_offset_by_op_growth": "予想純利益は減益だが予想営業利益は増益（特損・税影響を確認）",
    "consolidation_scope_changed_review": "連結範囲・子会社異動あり（M&A等の比較影響を確認）",
    "ma_asset_expansion_watch": "連結範囲変更に伴う総資産大幅増（非オーガニック成長を確認）",
    "high_margin_ps_relief_applied": "高営業利益率・妥当PERによるPS上限緩和を適用",
    "earnings_quality_mild_caution": "純利益/経常利益比の軽微乖離（営業CF裏付け確認済）",
    "high_growth_op_verified_oneoff_caution": "高EPS成長（本業営業利益・CFの裏付け確認済）",
    "momentum_extended_within_b_band": "MA200乖離15%超（B枠モメンタム許容帯内）",
    "forward_op_contraction_vs_np_growth": "予想営業利益は減益だが予想純利益のみ増益（特益依存を確認）",
    "defense_inputs_unverified": "ディフェンス指標の一部未確認",
    "valuation_pbr_unavailable": "PBR未確認のため該当配点を留保",
    "valuation_fcf_unavailable": "3期のFCFを確認できず該当配点を留保",
    "valuation_fcf_latest_only": "旧形式の単年FCFで採点",
    "extreme_long_balance_growth_with_weak_price": "買残大幅増と株価の弱さ（株価基準日までの21営業日）",
    "long_balance_growth_with_weak_price": "買残増と株価の弱さ（株価基準日までの21営業日）",
    "short_balance_growth_with_weak_price": "売残増と株価の弱さ（株価基準日までの21営業日）",
    "short_balance_growth_with_nonnegative_price_return": "売残増と株価の横ばい・上昇（株価基準日までの21営業日）",
    "sales_cagr": "売上成長率", "return_63d": "63営業日の株価変化",
    "return_rel_topix_63d": "63営業日のTOPIX相対変化", "turnover_persistence": "売買代金の持続性",
    "short_balance": "信用売残の株数", "short_to_volume_20bd": "信用売残と20日平均出来高の比",
    "short_change_pct": "信用売残の変化率",
    "available": "確認可能", "unavailable": "未評価", "unknown": "未評価",
    "not_collected": "未取得", "no_rows": "該当する信用残なし",
    "not_applicable": "信用残の対象外", "collection_failed": "取得失敗",
    "invalid": "信用残の検証不合格", "conflicting_rows": "信用残の同一日付に矛盾",
    "unsupported_schema": "信用残の項目不一致", "price_window_incomplete": "期間中の終値欠測",
    "1Q": "第1四半期累計", "2Q": "上期累計", "3Q": "第3四半期累計",
    "no_current_interim": "当期の累計開示なし", "not_comparable": "会計期間・範囲の比較不可",
    "previous_comparable_period_unavailable": "比較可能な前年同期の開示なし",
    "profit_or_positive_baseline_unavailable": "営業利益欠測または前年同期がゼロ・赤字",
    "daily": "日次", "weekly": "週次", "finite": "倍率算出可能",
    "zero_short_balance": "売残ゼロ・倍率未定義", "both_zero": "買残・売残ともゼロ",
    "ma200_reclaim": "200日線を再奪還", "above_ma200_near": "200日線より上",
    "above_ma200_extended": "200日線から上方乖離", "below_ma200_basing": "200日線より下で底固め",
    "below_ma200_downtrend": "200日線より下で下降", "ma200_unknown": "価格局面未評価",
    "corporate_action_in_window": "対象期間に株数調整あり",
    "corporate_action_unverified": "対象期間の株数調整を未確認",
    "corporate_action_basis_unknown": "株数調整の基準不明",
    "daily_history_insufficient": "日次履歴不足", "margin_history_insufficient": "信用履歴不足",
    "margin_reference_date_mismatch": "信用残の申込日が共通比較日と不一致",
    "margin_attempt_unverified": "選択した信用残の銘柄別検証が未完了",
    "volume_history_insufficient": "出来高履歴不足", "zero_volume_denominator": "出来高の分母がゼロ",
    "zero_baseline": "比較開始時の残高がゼロ", "calendar_unverified": "営業日未確認",
    "not_available_by_cutoff": "締切時点では未確認", "not_observed_by_cutoff": "締切時点では未取得",
    "not_published_by_cutoff": "締切時点では未公表", "observation_time_unknown": "取得時刻不明",
    "financial_quality_failed": "財務品質の条件未達", "forward_decline_or_loss": "会社予想の悪化・赤字",
    "confirmed_severe_risk": "確認済みの重大リスク", "earnings_blackout": "決算前後の保留期間",
    "liquidity_failed": "流動性の条件未達", "market_cap_failed": "企業規模の条件未達",
    "model_scope_financial": "金融業のため一般企業モデル対象外",
    "accounting_risk_not_comprehensively_verified": "会計リスクの網羅的な確認は未実施",
    "governance_status_not_comprehensively_verified": "ガバナンスの網羅的な確認は未実施",
    "earnings_schedule_not_confirmed_pretrade_check_required": "決算予定は売買前に要確認",
}


def _items(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _label(value: Any) -> str:
    if value is None:
        return "未評価"
    text = str(value)
    if text in LABELS:
        return LABELS[text]
    if ":" in text:
        prefix, detail = text.split(":", 1)
        if prefix in LABELS:
            return LABELS[prefix] + "：" + LABELS.get(detail, detail)
    return text


def _escape(value: Any) -> str:
    text = str(value if value is not None else "未評価").replace("\r", " ").replace("\n", " ")
    return html.escape(text, quote=False).replace("|", "\\|").replace("`", "\\`")


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    number = _number(value)
    return "未評価" if number is None else f"{number:,.{digits}f}{suffix}"


def _percent(value: Any, *, fraction: bool = False) -> str:
    number = _number(value)
    return _fmt(number * 100 if number is not None and fraction else number, 1, "%")


def _reasons(value: Any) -> str:
    reasons = [_label(item) for item in _items(value)]
    return "、".join(reasons) if reasons else "記録なし"


def _valid_top(top: int) -> None:
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError("top must be a positive integer")


def _eligible(record: dict, lane: str) -> bool:
    return record.get(f"registration_{lane}_eligible") is True


def _review(record: dict) -> bool:
    return (not _eligible(record, "a") and not _eligible(record, "b")
            and any(record.get(f"registration_{lane}_status") == "hold" for lane in ("a", "b")))


def groups(records: list[dict], top: int = 10) -> dict[str, list[dict]]:
    """Filter and sort existing scores, without changing or scoring input rows."""
    _valid_top(top)
    result = {}
    for lane in ("a", "b"):
        candidates = sorted((row for row in records if _eligible(row, lane)),
                            key=lambda row: jq_universe.rank_key(row, lane))
        result[f"top_registration_{lane}.csv"] = candidates[:top]
        result[f"registration_candidates_{lane}.csv"] = candidates
    result["registration_review.csv"] = sorted((row for row in records if _review(row)),
                                                key=lambda row: str(row.get("code", "")))
    references = sorted((row for row in records if row.get("registration_b_reference_candidate") is True
                         and not _eligible(row, "b")), key=jq_universe.reference_rank_key)
    result["registration_reference_b.csv"] = references
    result["top_registration_reference_b.csv"] = references[:min(top, jq_universe.B_REFERENCE_LIMIT)]
    return result


def summarize(records: list[dict]) -> dict:
    """Return counts from stored decisions; unknown states remain unknown."""
    result = {"record_count": len(records), "review_count": sum(_review(row) for row in records),
              "overlap_count": sum(_eligible(row, "a") and _eligible(row, "b") for row in records)}
    for lane in ("a", "b"):
        prefix = f"registration_{lane}_"
        statuses = Counter(row.get(prefix + "status") or "unknown" for row in records)
        result[lane] = {
            "eligible_count": sum(_eligible(row, lane) for row in records),
            "hold_count": statuses["hold"], "excluded_count": statuses["excluded"],
            "status_counts": dict(sorted(statuses.items())),
            "reason_counts": dict(sorted(Counter(str(reason) for row in records
                                                  for reason in _items(row.get(prefix + "reasons"))).items())),
            "warning_counts": dict(sorted(Counter(str(reason) for row in records
                                                   for reason in _items(row.get(prefix + "warnings"))).items())),
        }
    result["b"]["reference_count"] = sum(row.get("registration_b_reference_candidate") is True
                                         and not _eligible(row, "b") for row in records)
    for field in ("supply", "price"):
        result[field + "_state_counts"] = dict(sorted(Counter(
            row.get(f"registration_{field}_state") or "unknown" for row in records).items()))
    return result


def _margin(record: dict) -> dict:
    selected = record.get("registration_margin_diagnostic")
    # An explicitly selected empty diagnostic must not revive old margin values.
    return selected if isinstance(selected, dict) else record


def _metric(margin: dict, key: str, *, digits: int = 0, suffix: str = "") -> str:
    value = _fmt(margin.get(key), digits, suffix)
    if value != "未評価":
        return value
    reason = (margin.get("margin_metric_reasons") or {}).get(key)
    return f"未評価（{_label(reason)}）" if reason else value


def _change(margin: dict, n: int, side: str) -> str:
    absolute = _metric(margin, f"margin_{side}_change_{n}bd_vol", suffix="株")
    percentage = _metric(margin, f"margin_{side}_change_{n}bd_pct", digits=1, suffix="%")
    if absolute == percentage:
        return absolute
    return f"{absolute}（{percentage}）"


def _growth(record: dict, lane: str) -> str:
    evidence = record.get(f"registration_growth_{lane}_evidence") or {}
    values = evidence.get("values") or {}
    state = evidence.get("state", record.get(f"registration_growth_{lane}_state"))
    sales = values.get("sales_cagr", record.get("sales_cagr"))
    text = f"{_label(state)} / 3年売上CAGR {_percent(sales, fraction=True)}"
    if "forward_growth_basis" in evidence:
        basis = {"forward_np_change": "純利益", "forward_op_change": "営業利益",
                 "forward_op_change_special_profit_adjusted": "営業利益・特別利益補正"}.get(
            evidence["forward_growth_basis"], "根拠未確認")
        # The stored value uses this key even when the evaluator selected operating profit.
        rate = _percent(values.get("forward_np_change"), fraction=True)
        text += f" / 採点用予想成長率 {rate}（{basis}）"
    return text


def _table(lines: list[str], headers: list[str], rows: list[list]) -> None:
    lines.append("|" + "|".join(_escape(value) for value in headers) + "|")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("|" + "|".join(_escape(value) for value in row) + "|" for row in rows)
    lines.append("")


def _eval_per_and_basis(record: dict) -> tuple[Any, str]:
    """Use the route-evaluated PER (forward-first in v1.5+) when present, else legacy PER."""
    if "registration_eval_per" in record:
        val = record.get("registration_eval_per")
        raw_basis = record.get("registration_eval_per_basis")
    else:
        val = record.get("per")
        raw_basis = record.get("per_selected_basis")
    basis = {"actual": "実績利益", "forecast": "予想利益", "both": "実績・予想同額"}.get(raw_basis, "未評価")
    return val, basis


def _revision(record: dict, evidence: dict) -> str:
    if "revision_basis" in evidence:
        basis = {"forecast_op_revision_rate": "営業利益", "forecast_revision_rate": "純利益"}.get(
            evidence["revision_basis"])
        if not basis:
            return "補正なし"
        revision = f"{basis} {_percent(evidence.get('revision_rate'), fraction=True)}（成長点補正）"
    else:
        # Older results did not record the adjustment basis. Show the observation only.
        revision = "純利益 " + _percent(record.get("forecast_revision_rate"), fraction=True)
    if record.get("previous_guidance_disclosed"):
        revision += "（前回 " + str(record["previous_guidance_disclosed"]) + "）"
    return revision


def _financial_table(lines: list[str], candidates: list[dict], lane: str) -> None:
    rows = []
    for record in candidates:
        evidence = record.get(f"registration_growth_{lane}_evidence") or {}
        values = evidence.get("values") or {}
        annual = record.get("financial_asof") or "期末不明"
        target = record.get("guidance_target") or "期末不明"
        annual_op = values.get("op_income_yoy_pct", record.get("op_income_yoy_pct"))
        interim_op = evidence.get("interim_op_income_yoy_pct", record.get("interim_op_income_yoy_pct"))
        interim = _percent(interim_op)
        if record.get("interim_period_end"):
            interim += (f"（{_label(record.get('interim_period_type') or '累計')} "
                        f"{record.get('interim_period_start') or '開始日不明'}～{record['interim_period_end']}）")
        if interim_op is None and record.get("interim_comparison_status"):
            interim += " " + _label(record["interim_comparison_status"])
        if "interim_op_income_yoy_pct" in evidence:
            interim += "（成長点補正）" if interim_op is not None else "（補正なし）"
        eval_per, basis = _eval_per_and_basis(record)
        cap_source = {"jquants_valuation_treasury_excluded": "valuation・自己株控除後",
                      "jquants_daily": "日足時価総額", "disclosed_shares_proxy": "開示株数から推計"}.get(
            record.get("market_cap_source"), "未評価")
        rows.append([record.get("code"), f"{_percent(annual_op)}（{annual}期）", interim,
                     f"{_percent(record.get('forward_np_change'), fraction=True)}（{target}期）",
                     _percent(record.get("forward_op_change"), fraction=True), _revision(record, evidence),
                     f"実績 {annual}期 {_fmt(record.get('per_actual'))} / 予想 {target}期 {_fmt(record.get('per_forward'))}",
                     f"{_fmt(record.get('pbr'))} / {_percent(record.get('roe'), fraction=True)} / {_percent(record.get('fcf_yield'), fraction=True)}",
                     f"{_fmt(eval_per)}（{basis}、{cap_source}）"])
    _table(lines, ["コード", "通期営業利益・前年比（採点）", "直近累計営業利益・前年同期比",
                   "会社予想純利益・前期実績比", "会社予想営業利益・前期実績比", "同一年度の前回公表予想比",
                   "実績・会社予想PER（倍）", "PBR / ROE / 単年FCF利回り", "採点用PER（倍）・時価総額基準"], rows)
    if lane == "a":
        _valuation_evidence(lines, candidates)
    _valuation_table(lines, candidates)
    _reverse_dcf_table(lines, candidates)


_VALUE_STATUS = {
    "ok": "算定済み", "no_dividend": "無配", "variable_dividend": "配当変動", "incomparable_history": "比較可能な3期不足",
    "unverified_dps": "配当の株式基準未確認", "stale_financials": "財務の鮮度未確認",
    "missing_payout": "配当総額等の不足", "unsustainable_payout": "配当性向の条件外", "forecast_cut": "減配予想",
    "invalid_inputs": "入力不備", "missing_price": "株価不足", "currency_unverified": "通貨未確認",
    "missing_market_cap": "時価総額不足", "missing_jpy_financials": "円建て財務不足",
    "missing_income_or_equity": "利益・期首自己資本不足", "missing_positive_equity": "正の自己資本を確認できず",
    "nonpositive_equity": "試算株主価値が0以下", "missing_cash_flow": "CF不足",
    "unstable_cash_flow": "営業CF・簡易FCFに非正の期あり", "financial_sector": "金融業対象外",
    "missing_capital_inputs": "投下資本等の前提なし", "missing_operating_income": "営業利益不足",
    "out_of_scope": "対象外", "future_disclosure": "締切後の開示", "unverified_disclosure": "開示日時未確認",
    "later_override_ignored": "締切後の個別設定を除外", "consolidation_change": "連結範囲の変更",
    "positive_investing_cash_flow": "投資CFが正の期あり", "shares_proxy": "株数は推定",
    "earnings_quality": "利益の持続性に注意", "financial_inputs_not_applicable": "金融業のためFCFF・ROICの指定を除外",
}


def _valuation_table(lines: list[str], candidates: list[dict], *, detailed: bool = False) -> None:
    items = [r for r in candidates if "valuation_status" in r]
    if not items:
        return
    lines += ["**1株の参考価値**（円）", "",
              "各列は異なる仮定での試算です。最高値や平均を採点には使いません。簿価は比較用です。", ""]
    rows = []
    notes = []
    for row in items:
        def amount(key, status):
            price = _number(row.get(key))
            if price is not None:
                return _fmt(price)
            reason = row.get(status) or row.get("valuation_status")
            return _VALUE_STATUS.get(reason, "未評価")

        name = f"{row.get('code')} {row.get('name', '')}"
        method = {"zero_growth": "一定", "two_stage": "二段階", "explicit": "指定配当"}.get(row.get("ddm_method"))
        div = amount("ddm_price", "ddm_status")
        cash = amount("cash_value_price", "cash_value_status")
        if row.get("cash_value_price") is not None:
            cash += "（FCFF）" if row.get("cash_value_basis") == "fcff_path" else "（簡易）"
        rows.append([name, _fmt(row.get("price")), _percent(row.get("valuation_equity_cost"), fraction=True),
                     div + (f"（{method}）" if method else ""), amount("residual_price", "residual_status"),
                     cash, _fmt(row.get("equity_book_per_share"))])
        alerts = [_VALUE_STATUS.get(k, k) for k in row.get("valuation_warnings") or []]
        if row.get("asset_status") == "adjusted":
            alerts.append("調整後の純資産価値 " + _fmt(row.get("adjusted_nav_per_share"), 2, "円"))
        if row.get("roic_status") == "ok":
            alerts.append(f"ROIC {_percent(row['roic'], fraction=True)}、WACC {_percent(row['wacc'], fraction=True)}、"
                          f"差 {row['roic_wacc_spread']*100:+.1f}ポイント")
        elif detailed and row.get("roic_status") != "financial_sector":
            alerts.append("ROIC " + _VALUE_STATUS.get(row.get("roic_status"), "未評価"))
        if row.get("cash_value_basis") == "fcff_path":
            alerts.append("FCFFのWACC " + _percent(row.get("wacc"), fraction=True))
        if alerts:
            notes.append(f"- {_escape(row.get('code'))} " + " ／ ".join(_escape(s) for s in alerts))
    _table(lines, ["銘柄", "株価", "株主資本コスト", "配当割引", "残余利益", "DCF", "自己資本簿価"], rows)
    lines += [f"残余利益は過去2期のROEを基に{items[0].get('valuation_years')}年で超過利益が縮小する想定です。"
              "簡易DCFは3期の営業CF＋投資CFの中央値を使い、成長率と純借入をゼロとしています。", ""]
    if notes:
        lines += notes + [""]


def valuation_report(records: list[dict], meta: dict, top: int, single: bool) -> str:
    counts = Counter(method for row in records for method in row.get("valuation_methods") or [])
    n = sum(r.get("valuation_status") == "ok" for r in records)
    financial = sum(r.get("model_scope") == "financial" for r in records)
    spreads = sum(r.get("roic_status") == "ok" for r in records)
    lines = ["# 銘柄別の参考価値", "",
             f"価格基準日 {_escape(meta.get('price_asof_date'))} ／ 情報締切 {_escape(meta.get('information_cutoff'))}",
             f"元の実行ID {_escape(meta.get('run_id'))} ／ 入力状態 {_escape(meta.get('run_status'))} ／ "
             f"選定仕様 {_escape(meta.get('registration_logic_version'))}", "",
             f"{len(records):,}件中 **{n:,}件** で少なくとも1方式を算定しました。"
             f"配当割引 {counts['ddm']:,}件、残余利益 {counts['residual']:,}件、DCF {counts['dcf']:,}件で重複があります。", "",
             f"ROICとWACCの差を計算できたのは{spreads:,}件です。期首投下資本、税率、WACCは個別設定が必要です。", "",
             "元の判定と順位を使用します。全件の前提・未評価理由は `valuation.csv` で確認できます。"
             f"金融業{financial:,}件は一般企業向けのA・Bと分け、`financial_valuations.csv` にも収録しています。", ""]
    if single:
        sections = [("指定銘柄", records)]
    else:
        selected = groups(records, top)
        sections = [("A 候補", selected["top_registration_a.csv"]),
                    ("B 候補", selected["top_registration_b.csv"]),
                    ("B 参考候補", selected["top_registration_reference_b.csv"])]
        lines += ["選定の偏りと算定できない銘柄の分布は [監査結果](screening_audit.md) にあります。", ""]
    for title, items in sections:
        lines += ["## " + title, ""]
        if not items:
            lines += ["該当なし", ""]
            continue
        _valuation_table(lines, items, detailed=single)
        _reverse_dcf_table(lines, items)
    return "\n".join(lines) + "\n"


def _valuation_evidence(lines: list[str], candidates: list[dict]) -> None:
    points = []
    for row in candidates:
        if "registration_a_score_previous" not in row:
            continue
        basis = {"median_3y": "3期中央値", "latest": "単年", "missing": "未確認"}.get(
            row.get("registration_a_scoring_fcf_basis"), "未確認")
        points.append([row.get("code"), basis, _percent(row.get("registration_a_scoring_fcf_yield"), fraction=True),
                       _fmt(row.get("registration_a_score_previous")), _fmt(row.get("registration_a_score")),
                       _fmt(row.get("registration_a_score_upper_bound"))])
    if points:
        lines += ["**Aの配点確認**　比較点は同じ成長判定に旧配点を適用した値です。上限は未確認項目を満点とした場合です。", ""]
        _table(lines, ["コード", "FCF根拠", "採点用利回り", "旧配点", "確認済み点", "上限"], points)


def _reverse_dcf_table(lines: list[str], candidates: list[dict], *, show_identity: bool = False) -> None:
    """Show frozen estimates only for displayed candidates with a diagnostic."""
    rows, bases, skipped, prices = [], set(), {}, []
    for record in candidates:
        status = record.get("reverse_dcf_status")
        if status is None or status == "disabled":
            continue
        code = record.get("code")
        if show_identity:
            code = f"{code} {record.get('name', '')}（{_fmt(record.get('price'), 2, '円')}）"
        if status != "ok":
            reason = _REVERSE_DCF_REASONS.get(status, "理由不明")
            skipped.setdefault(reason, []).append(_escape(code))
            continue
        basis = record.get("reverse_dcf_basis")
        bases.add(basis)
        label = {"equity_proxy": "株主CF近似", "fcff": "FCFF"}.get(basis, "基準不明")
        base = _fmt(record.get("reverse_dcf_base_cash_flow"), 0, "円")
        years = _fmt(record.get("reverse_dcf_years"), 0, "年")
        discount = _percent(record.get("reverse_dcf_discount_rate"), fraction=True)
        terminal = _percent(record.get("reverse_dcf_terminal_growth"), fraction=True)
        forecast = _number(record.get("reverse_dcf_forecast_growth"))
        gap = _number(record.get("reverse_dcf_growth_gap"))
        price = _number(record.get("reverse_dcf_forecast_price"))
        price_cell = None
        if forecast is not None and gap is not None:
            if record.get("reverse_dcf_forecast_price_status") == "nonpositive_equity":
                price_cell = "試算した株主価値が0以下"
            elif price is not None:
                price_cell = _fmt(price, 2, "円")
        prices.append(price_cell)
        past = _percent(record.get("reverse_dcf_historical_growth"), fraction=True) if basis == "equity_proxy" else "対象外"
        low = _percent(record.get("reverse_dcf_implied_growth_low_rate"), fraction=True)
        high = _percent(record.get("reverse_dcf_implied_growth_high_rate"), fraction=True)
        rows.append([code, f"{label} {base}", f"{years} / {discount} / {terminal}",
                     _percent(record.get("reverse_dcf_implied_growth"), fraction=True),
                     _percent(forecast, fraction=True) if forecast is not None else "未設定",
                     f"{gap * 100:+.1f}ポイント" if gap is not None else "未評価",
                     past, f"{low} / {high}"])
    if not rows and not skipped:
        return
    lines += ["**逆DCF参考診断**（適格判定・採点・順位に影響しません）", ""]
    if rows:
        lines += ["要求成長率は基準日の時価総額に見合うキャッシュフローの年平均成長率です。"
                  "予測成長率には銘柄ごとに指定した仮定を使います。", ""]
        headers = ["銘柄（基準日株価）" if show_identity else "コード", "基準CF", "期間 / 割引率 / 永続成長率", "要求成長率", "予測成長率",
                   "差（予測−要求）", "過去実績", "要求成長率（割引率−1 / ＋1ポイント）"]
        if any(price is not None for price in prices):
            headers.append("個別予測に基づく参考株価")
            for row, price in zip(rows, prices):
                row.append(price or "未評価")
        _table(lines, headers, rows)
    if "equity_proxy" in bases:
        lines.append("- 株主CF近似では純借入ゼロを仮定し、直近3期の営業CF＋投資CFの中央値を基準に株主資本コストで割り引きます。")
        lines.append("- 過去実績は直近3期の最初と最後を比べた年平均成長率（2年CAGR）で、将来の予測とは区別します。")
    if "fcff" in bases:
        lines.append("- FCFFでは時価総額に純有利子負債を加え、個別指定の企業全体のフリーキャッシュフローを加重平均資本コスト（WACC）で割り引きます。")
    for reason, codes in skipped.items():
        lines.append(f"- 未評価（{'、'.join(codes)}） {reason}")
    lines.append("")


def reverse_dcf_report(records: list[dict], meta: dict, counts: dict, top: int, single: bool) -> str:
    """Standalone view of frozen candidates with a new set of valuation assumptions."""
    lines = ["# 逆DCF診断", "",
             f"価格基準日 {_escape(meta.get('price_asof_date'))} ／ 情報締切 {_escape(meta.get('information_cutoff'))}",
             f"元の実行ID {_escape(meta.get('run_id'))} ／ 入力状態 {_escape(meta.get('run_status'))}", "",
             f"対象 {len(records):,}件のうち {counts.get('ok', 0):,}件を算定しました。"
             "保存時の判定と順位を使っています。各銘柄の明細は同じフォルダーの `reverse_dcf.csv` で確認できます。", ""]
    if single:
        selections = [("指定銘柄", records)]
    else:
        selected = groups(records, top)
        selections = [("A 候補", selected["top_registration_a.csv"]),
                      ("B 候補", selected["top_registration_b.csv"]),
                      ("B 参考候補", selected["top_registration_reference_b.csv"])]
    for title, rows in selections:
        if rows:
            lines += ["## " + title, ""]
            _reverse_dcf_table(lines, rows, show_identity=True)
    if counts.get("ok", 0) != len(records):
        lines += ["## 未評価の内訳", ""]
        _table(lines, ["理由", "件数"], [[_REVERSE_DCF_REASONS.get(key, key), n]
                                      for key, n in sorted(counts.items()) if key != "ok"])
    return "\n".join(lines) + "\n"


def _bot_alignment_table(lines: list[str], candidates: list[dict]) -> None:
    rows = []
    for record in candidates:
        long2d = record.get("sma50_200_long_2d")
        exit2d = record.get("sma50_exit_2d")
        pos = ("2日連続EXIT相当(SMA50割)" if exit2d is True
               else "2日連続LONG相当(SMA50&200上)" if long2d is True
               else "中立/未成立" if long2d is False else "未評価")
        supply = record.get("registration_supply_evidence") or {}
        inst_ratio = supply.get("institutional_short_ratio_sum", record.get("short_report_observed_ratio_sum"))
        inst = _percent(inst_ratio, fraction=True)
        if inst_ratio is not None and record.get("short_report_active_holders"):
            inst += f" ({record['short_report_active_holders']}社)"
        rows.append([
            record.get("code"), record.get("sector") or "業種不明",
            _percent(record.get("distance_from_ma50"), fraction=True),
            _percent(record.get("distance_from_ma200"), fraction=True),
            _percent(record.get("atr_14_pct"), fraction=True),
            _percent(record.get("vol_annual_20d"), fraction=True),
            pos, inst,
        ])
    _table(lines, ["コード", "業種", "MA50乖離", "MA200乖離", "日次ATR14%", "年率ボラ20d",
                   "日足SMA50/200参考位置（外部Bot整合）", "機関空売り観測合計"], rows)


def _sector_concentration_note(lines: list[str], candidates: list[dict]) -> None:
    if len(candidates) < 2:
        return
    counts = Counter(row.get("sector") or "業種不明" for row in candidates)
    top_sec, top_n = counts.most_common(1)[0]
    share = top_n / len(candidates)
    summary = "、".join(f"{sec} {n}件" for sec, n in counts.most_common())
    lines.append(f"業種構成: {_escape(summary)}。")
    if share > 0.30 and top_n >= 2:
        lines.append(f"業種偏り注意: {_escape(top_sec)} が候補の {share*100:.0f}%（{top_n}/{len(candidates)}件）を占めています。分散登録を検討してください。")
    lines.append("")


def _credit_window(margin: dict, n: int, *, show_std: bool = False) -> str:
    std = f"制度売 {_change(margin, n, 'std_short')} / " if show_std else ""
    return (f"{margin.get(f'margin_window_start_{n}bd') or '開始日不明'}～{margin.get('margin_reference_date') or '申込日不明'} / "
            f"買 {_change(margin, n, 'long')} / 売 {_change(margin, n, 'short')} / "
            f"{std}株価 {_metric(margin, f'margin_price_return_{n}bd_pct', digits=1, suffix='%')}")


def _credit_table(lines: list[str], candidates: list[dict], price_day: str | None) -> None:
    lines += ["信用残はJ-Quantsの銘柄別信用取引残高、株価は日足です。この表は申込日を終点に5・20営業日の残高増減と調整後終値の騰落率を比較します。",
              "需給警告では信用残の20営業日変化（未計算なら5営業日）と、ランキングの株価基準日を終点とする21営業日騰落率を使います。", ""]
    rows = []
    for record in candidates:
        margin = _margin(record)
        ratio = _metric(margin, "margin_ratio", digits=2) if margin.get("margin_ratio_state") == "finite" else _label(margin.get("margin_ratio_state"))
        freshness = (f"{_label(margin.get('margin_diagnostic_status'))} / {_label(margin.get('margin_frequency'))} / "
                     f"申込から {_fmt(margin.get('margin_application_age_bd'), 0)}営業日")
        if margin.get("margin_after_price_asof") is True:
            freshness += " / 価格基準日より後の残高・判定使用不可"
        vol_ratio = ("買 " + _metric(margin, "margin_long_to_volume_20bd", digits=2)
                     + " / 売 " + _metric(margin, "margin_short_to_volume_20bd", digits=2))
        supply_ev = record.get("registration_supply_evidence") or {}
        show_std = supply_ev.get("short_basis") == "standardized_margin_short_yutai_filtered"
        short_balance = _metric(margin, "margin_short", suffix="株")
        if show_std:
            short_balance += "（制度売 " + _metric(margin, "margin_short_std", suffix="株") + "）"
            vol_ratio += "（制度売 " + _metric(margin, "margin_std_short_to_volume_20bd", digits=2) + "）"
        rows.append([
            record.get("code"), _metric(margin, "margin_long", suffix="株"), short_balance, ratio,
            _credit_window(margin, 5, show_std=show_std), _credit_window(margin, 20, show_std=show_std), vol_ratio,
            f"申込 {margin.get('margin_reference_date') or '未評価'} / 公表 {margin.get('margin_pub_date') or '未評価'}"
            f" / 観測 {margin.get('margin_available_at') or '未評価'} / 株価基準 {record.get('price_asof_date') or price_day or '未評価'}", freshness])
    _table(lines, ["コード", "買残", "売残", "買残 / 売残", "5営業日・残高増減と株価", "20営業日・残高増減と株価",
                   "20日平均出来高との比（日）", "データの時点", "鮮度・確認状態"], rows)


def _reference_report(lines: list[str], candidates: list[dict], total: int, limit: int, meta: dict) -> None:
    rules = meta.get("registration_rules") or {}
    defaults = jq_universe.UniverseConfig()
    min_volume = rules.get("B_MIN_SHORT_TO_VOLUME_20BD", defaults.B_MIN_SHORT_TO_VOLUME_20BD)
    min_change = rules.get("B_MIN_SHORT_CHANGE_PCT", defaults.B_MIN_SHORT_CHANGE_PCT)
    max_score = sum(rules.get(key, getattr(defaults, key)) for key in ("B_WEIGHT_QUALITY", "B_WEIGHT_GROWTH", "B_WEIGHT_VALUATION"))
    lines += [f"### 人が確認するB参考候補 — 最大{limit}件", "",
              f"参考候補の条件を通過 {total}件 / 表示 {len(candidates)}件。正式なB適格判定は上記の件数です。",
              "財務・成長・流動性・評価額の条件と、価格・信用データの整合性を確認した銘柄です。"
              "信用売残の量・増減履歴、株価の弱さ・過熱は以下の確認事項として残し、投資適格かは人が判断します。",
              f"正式Bの信用条件は売残/20日平均出来高が{min_volume:g}以上、かつ有効な20日（未計算なら5日）の売残変化率が{min_change:g}%超です。",
              f"参考点は財務品質・成長・評価額の合計（{max_score:g}点満点）。信用需給・価格持続性は採点せず、欠測分の再配点もしません。", ""]
    if not candidates:
        lines += ["参考候補に必要な条件を確認できた銘柄はありません。", ""]
        return
    overview = []
    for index, record in enumerate(candidates, 1):
        margin = _margin(record)
        supply = record.get("registration_supply_evidence") or {}
        use_std = supply.get("short_basis") == "standardized_margin_short_yutai_filtered"
        # Earlier evaluations stored the total in short_balance even after switching to standardized shares.
        if use_std:
            balance = supply.get("std_short_balance", margin.get("margin_short_std"))
            level = supply.get("short_to_volume_20bd", margin.get("margin_std_short_to_volume_20bd"))
        else:
            balance = supply.get("short_balance", margin.get("margin_short"))
            level = supply.get("short_to_volume_20bd", margin.get("margin_short_to_volume_20bd"))
        window = supply.get("short_window_bd")
        change = f"{window}営業日 {_percent(supply.get('short_change_pct'))}" if window else "未評価"
        overview.append([index, record.get("code"), record.get("name"),
                         _fmt(record.get("registration_b_reference_score")) + " / "
                         + _fmt(record.get("registration_b_reference_score_max"), 0),
                         _growth(record, "b"), _label(record.get("registration_b_price_state") or record.get("registration_price_state")),
                         ("制度売残 " if use_std else "総売残 ") + _fmt(balance, 0, "株"), _fmt(level), change,
                         _reasons(record.get("registration_b_reference_cautions"))])
    _table(lines, ["順位", "コード", "銘柄", "参考点", "成長根拠", "価格局面", "B判定用の信用売残",
                   "売残 / 20日平均出来高", "判定用売残変化率", "投資判断前の確認事項"], overview)
    _financial_table(lines, candidates, "b")
    _credit_table(lines, candidates, meta.get("price_asof_date"))
    for record in candidates:
        eval_per, _ = _eval_per_and_basis(record)
        lines += [f"- **{_escape(record.get('code'))} {_escape(record.get('name'))}**："
                  f"財務品質 {_escape(record.get('summary_quality_score'))}/7、PS {_fmt(record.get('ps'))}、PER {_fmt(eval_per)}。"
                  f"63営業日騰落率 {_percent(record.get('return_63d'), fraction=True)}、"
                  f"TOPIX相対 {_percent(record.get('return_rel_topix_63d'), fraction=True)}、"
                  f"売買代金の持続性 {_fmt(record.get('turnover_persistence'))}。",
                  "  その他の確認事項: " + _escape(_reasons(record.get("registration_b_warnings"))) + "。"]
    lines += ["", "詳細は top_registration_reference_b.csv、参考候補の全件は registration_reference_b.csv に保存します。", ""]


def markdown_report(records: list[dict], meta: dict, top: int = 10) -> str:
    """Render independent A/B candidates and their observed evidence in Japanese."""
    selected, counts = groups(records, top), summarize(records)
    lines = ["# 売買Botへの登録検討候補", "",
             f"価格基準日: {_escape(meta.get('price_asof_date'))} / 情報締切: {_escape(meta.get('information_cutoff'))}",
             f"実行ID: {_escape(meta.get('run_id'))} / 入力状態: {_escape(meta.get('run_status'))}",
             f"登録候補仕様: {_escape(meta.get('registration_logic_version'))} / 旧比較仕様: {_escape(meta.get('legacy_logic_version'))}",
             f"信用入力: {_escape(meta.get('registration_margin_input_mode'))} / 信用snapshot: {_escape(meta.get('registration_margin_snapshot_id'))}",
             f"信用取得元snapshot: {_escape(meta.get('registration_margin_source_snapshot_id'))} / 価格経過営業日: {_escape(meta.get('registration_price_age_bd'))}",
             "", "銘柄選定と資金配分はご自身で管理し、売買タイミングは別の売買Botが判断します。候補入りは注文許可ではありません。",
             "主軸の評価期間は6〜12か月、補助は1〜3年です。最低保有期間や利益を保証するものではありません。",
             "初期RCの選定ルールで、運用成績の検証は未完了です。未評価・欠測は安全を意味しません。", "",
             f"A適格 {counts['a']['eligible_count']}件 / B適格 {counts['b']['eligible_count']}件 / 両枠適格 {counts['overlap_count']}件 / 保留のみ {counts['review_count']}件。上限まで候補を水増ししません。", ""]
    if meta.get("global_issues"):
        lines += ["入力全体の確認事項: " + _escape(_reasons(meta["global_issues"])), ""]
    coverage = meta.get("institutional_short_coverage") or {}
    unverified = _number(coverage.get("unverified_count"))
    if unverified is not None and unverified > 0:
        lines += [f"機関空売りの履歴未確認は{unverified:.0f}件です。該当銘柄では機関空売りによる保留・加点を停止しています。", ""]
    workflow = meta.get("screening_workflow") or {}
    if meta.get("screening_scope"):
        scope_counts = workflow.get("counts") or {}
        lines += [
            "対象: 一般投資家向け市場の普通株 / TOKYO PRO MARKETは対象外。",
            "収集対象 {}件 / 取得済み {}件 / 未取得 {}件 / 市場による対象外 {}件。".format(
                _escape(scope_counts.get("target_count")), _escape(scope_counts.get("complete_count")),
                _escape(scope_counts.get("unavailable_count")), _escape(scope_counts.get("scope_excluded_count"))),
            "信用取得: 完了 {}件 / 失敗 {}件 / 未処理 {}件。".format(
                _escape(scope_counts.get("credit_completed_count")), _escape(scope_counts.get("credit_failed_count")),
                _escape(scope_counts.get("credit_pending_count"))),
            "財務全履歴の最終取得（対象内の最古）: " + _escape(workflow.get("oldest_last_full_financial_at")),
            "入力不足の理由は screening_unavailable.csv、市場による対象外は scope_excluded.csv を参照してください。", ""]
    evaluable = meta.get("registration_evaluable_counts")
    if isinstance(evaluable, dict):
        lines += [f"必要な入力が揃った銘柄はA {_escape(evaluable.get('a'))}社、B {_escape(evaluable.get('b'))}社です。", ""]
    if meta.get("registration_margin_reference_date"):
        lines += ["信用残の共通比較日は " + _escape(meta["registration_margin_reference_date"])
                  + "（価格基準日の直前営業日）です。", ""]
    lines += ["信用取得の情報締切: " + _escape(meta.get("registration_margin_snapshot_cutoff")), ""]
    for lane, title in (("a", "A：割安で財務と成長根拠がある企業"),
                        ("b", "B：高成長と信用売残を確認するスイング候補")):
        candidates = selected[f"top_registration_{lane}.csv"]
        lines += [f"## {title} — 上位{top}件", ""]
        lines += [f"適格 {counts[lane]['eligible_count']}件 / 保留 {counts[lane]['hold_count']}件 / 対象外 {counts[lane]['excluded_count']}件。", ""]
        if lane == "b":
            _reference_report(lines, selected["top_registration_reference_b.csv"], counts["b"]["reference_count"],
                              min(top, jq_universe.B_REFERENCE_LIMIT), meta)
            lines += ["### 正式なB適格候補", ""]
        if not candidates:
            lines += ["候補なし。欠測や条件未達を埋めて推奨することはしません。", ""]
            reasons = sorted(counts[lane]["reason_counts"].items(), key=lambda item: (-item[1], item[0]))[:10]
            if reasons:
                lines += ["主な判定理由（銘柄は理由間で重複）: " + _escape("、".join(f"{_label(reason)} {count}件" for reason, count in reasons)), ""]
            else:
                lines += ["判定理由の記録なし。入力件数と採点済みデータを確認してください。", ""]
            continue
        overview = []
        for index, record in enumerate(candidates, 1):
            old = "旧適格" if record.get("eligible_new_entry") is True else "旧非適格" if record.get("eligible_new_entry") is False else "旧未評価"
            eval_per, _ = _eval_per_and_basis(record)
            lane_price_state = record.get(f"registration_{lane}_price_state") or record.get("registration_price_state")
            overview.append([
                record.get(f"registration_{lane}_rank") or index, record.get("code"), record.get("name"),
                _fmt(record.get(f"registration_{lane}_score")), _growth(record, lane),
                _fmt(record.get("ps")) + " / " + _fmt(eval_per),
                _label(lane_price_state), _label(record.get("registration_supply_state")),
                old + " / 点 " + _fmt(record.get("recommendation_score")) + " / " + _label(record.get("candidate_lane")),
            ])
        _table(lines, ["順位", "コード", "銘柄", "登録候補点", "成長根拠", "PS / 採点用PER", "価格局面", "信用需給", "旧方式との比較"], overview)
        _sector_concentration_note(lines, candidates)
        _financial_table(lines, candidates, lane)
        _bot_alignment_table(lines, candidates)
        lines += ["### 採用根拠と懸念点", ""]
        for record in candidates:
            warnings = []
            price_warn_field = (f"registration_{lane}_price_warnings"
                                if f"registration_{lane}_price_warnings" in record else "registration_price_warnings")
            for field in (f"registration_{lane}_warnings", "registration_supply_reasons", "registration_supply_warnings", price_warn_field):
                warnings.extend(str(item) for item in _items(record.get(field)))
            warnings = list(dict.fromkeys(warnings))
            components = record.get(f"registration_{lane}_components") or {}
            component_text = "、".join(f"{_label(key)} {_fmt(value)}" for key, value in components.items()) if isinstance(components, dict) else str(components)
            grounds = ("財務・成長・割安性の条件を通過" if lane == "a" else "財務・成長・信用売残・モメンタムの条件を通過")
            if record.get(f"registration_{lane}_reasons"):
                grounds += " / " + _reasons(record[f"registration_{lane}_reasons"])
            lines += [f"- **{_escape(record.get('code'))} {_escape(record.get('name'))}**：採用根拠 {_escape(grounds)}。"
                      f" 財務品質 {_escape(record.get('summary_quality_score'))}/7（確認項目 {_escape(record.get('summary_quality_available'))}/7）。"
                      f" 懸念・未評価: {_escape(_reasons(warnings))}。"]
            if component_text:
                lines += [f"  点数内訳: {_escape(component_text)}。"]
        lines += ["", "### 信用買残・売残の観測根拠", ""]
        _credit_table(lines, candidates, meta.get("price_asof_date"))
    lines += ["## 保留と読み方", "",
              f"A・Bとも不適格で、少なくとも一方が保留の銘柄: {counts['review_count']}件。詳細は registration_review.csv を参照してください。",
              "旧方式の適格・推奨点は比較用です。新しい登録候補点と同じ尺度ではありません。",
              "信用の時点不整合、履歴不足、株数調整、取得失敗は、それぞれの未評価理由を残します。", ""]
    return "\n".join(lines)
