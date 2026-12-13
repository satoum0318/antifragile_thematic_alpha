"""Describe coverage and selection in one frozen run, without rescoring its rows."""
from __future__ import annotations

import datetime as dt
import math
from collections import Counter, defaultdict


VERSION = "JQ-SCREENING-AUDIT-1.0"
_SOURCE_KEYS = ("run_id", "run_status", "price_asof_date", "information_cutoff", "next_trade_date",
                "code_version", "registration_logic_version")
_FLAGS = {
    "a_complete": "registration_a_inputs_complete", "b_complete": "registration_b_inputs_complete",
    "a_eligible": "registration_a_eligible", "b_eligible": "registration_b_eligible",
}
_SCOPES = {"nonfinancial": "非金融", "financial": "金融", "unknown": "対象区分不明"}
_DIVIDEND = {"paid": "有配", "zero": "無配", "unknown": "実績配当不明"}
_SIZE = {"both_pass": "両方通過", "cap_fail": "時価総額のみ未達", "liquidity_fail": "流動性のみ未達",
         "both_fail": "両方未達", "unknown": "いずれか不明"}
_CASH = {
    "missing_market": "価格・時価総額不足", "short_history": "3期未満",
    "incomparable": "比較可能性・円建て未確認", "missing_flow": "営業CF・投資CF不足",
    "nonpositive_cfo": "営業CFが1期以上ゼロ以下", "positive": "簡易FCFが全期プラス",
    "one_nonpositive": "簡易FCFが1期ゼロ以下", "two_nonpositive": "簡易FCFが2期ゼロ以下",
    "three_nonpositive": "簡易FCFが3期ゼロ以下",
}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _history(row):
    history = row.get("financial_history_audit")
    return history if isinstance(history, list) else []


def _dividend(row):
    history = _history(row)
    dps = history[0].get("dividend_per_share") if history and isinstance(history[0], dict) else None
    if not _finite(dps) or dps < 0:
        return "unknown"
    return "paid" if dps > 0 else "zero"


def _size(row):
    cap, liq = row.get("market_cap_ok"), row.get("liquidity_ok")
    if not isinstance(cap, bool) or not isinstance(liq, bool):
        return "unknown"
    if cap and liq:
        return "both_pass"
    return "cap_fail" if liq else "liquidity_fail" if cap else "both_fail"


def _cash(row):
    if any(not _finite(row.get(key)) or row[key] <= 0 for key in ("price", "market_cap")):
        return "missing_market"
    history = _history(row)[:3]
    if len(history) < 3:
        return "short_history"
    if (row.get("annual_comparable") is not True
            or any(not isinstance(fy, dict) or fy.get("currency") != "JPY" for fy in history)):
        return "incomparable"
    flows = [(fy.get("operating_cash_flow"), fy.get("investing_cash_flow")) for fy in history]
    if any(not _finite(cfo) or not _finite(cfi) for cfo, cfi in flows):
        return "missing_flow"
    if any(cfo <= 0 for cfo, _ in flows):
        return "nonpositive_cfo"
    n = sum(cfo + cfi <= 0 for cfo, cfi in flows)
    return ("positive", "one_nonpositive", "two_nonpositive", "three_nonpositive")[n]


def _counts(rows):
    sizes = Counter(_size(row) for row in rows)
    result = {"count": len(rows), "both_pass": sizes["both_pass"], "both_pass_unknown": sizes["unknown"]}
    for label, field in _FLAGS.items():
        result[label] = sum(row.get(field) is True for row in rows)
        result[label + "_unknown"] = sum(not isinstance(row.get(field), bool) for row in rows)
    for model in ("reverse_dcf", "valuation"):
        statuses = Counter(row.get(model + "_status") for row in rows)
        result[model + "_ok"] = statuses["ok"]
        result[model + "_ok_unknown"] = statuses[None] + statuses[""] + statuses["disabled"]
    return result


def _methods(rows):
    recorded = [r["valuation_methods"] for r in rows
                if r.get("valuation_status") == "ok" and isinstance(r.get("valuation_methods"), list)]
    return {name: {"used": sum(name in methods for methods in recorded),
                   "only": sum(methods == [name] for methods in recorded)}
            for name in ("ddm", "residual", "dcf")}


def _groups(rows, key, labels=None):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {name: _counts(groups[name]) for name in (labels if labels is not None else sorted(groups))}


def _timestamp(value):
    try:
        stamp = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        return None
    return stamp if stamp.tzinfo else None


def _timing(rows, meta):
    """Count a company once per check, prioritizing evidence after the cutoff over unknowns."""
    cutoff = _timestamp(meta.get("information_cutoff"))
    counters = defaultdict(Counter)
    mismatched = future = 0
    for row in rows:
        row_time = _timestamp(row.get("information_cutoff"))
        if cutoff and row_time and cutoff != row_time:
            mismatched += 1
        limit = min(cutoff, row_time) if cutoff and row_time else cutoff or row_time
        annual = [fy.get("disclosed_at") if isinstance(fy, dict) else None for fy in _history(row)]
        if not annual or row.get("financial_disclosed_at") is not None:
            annual.append(row.get("financial_disclosed_at"))
        credit = row.get("registration_margin_diagnostic")
        checks = {
            "annual": annual,
            "guidance": [row.get("forward_guidance_disclosed")],
            "margin": [credit.get("margin_available_at") if isinstance(credit, dict)
                       else row.get("registration_margin_available_at")],
        }
        if row.get("previous_guidance_disclosed") is not None:
            checks["guidance"].append(row["previous_guidance_disclosed"])
        for field in ("reverse_dcf_created_at", "valuation_created_at"):
            if row.get(field) is not None:
                checks[field] = [row[field]]
        after = False
        for key, raw in checks.items():
            stamps = [_timestamp(value) for value in raw]
            if limit and any(stamp and stamp > limit for stamp in stamps):
                counters[key]["after"] += 1
                after = True
            elif not limit or None in stamps:
                counters[key]["unknown"] += 1
            else:
                counters[key]["within"] += 1
        future += after
    return {"future_count": future, "cutoff_mismatch_count": mismatched,
            "checks": {key: {state: counts[state] for state in ("within", "after", "unknown")}
                       for key, counts in counters.items()}}


def _score_comparison(rows):
    deltas, missing = [], Counter()
    recorded = incomplete = 0
    for row in rows:
        previous, current = row.get("registration_a_score_previous"), row.get("registration_a_score")
        if _finite(previous) and _finite(current):
            deltas.append(current - previous if abs(current - previous) > 1e-9 else 0.)
        inputs = row.get("registration_a_score_missing_inputs")
        if isinstance(inputs, list):
            recorded += 1
            incomplete += bool(inputs)
            missing.update(set(str(name) for name in inputs))
    return {"paired": len(deltas), "increased": sum(d > 0 for d in deltas),
            "decreased": sum(d < 0 for d in deltas), "unchanged": deltas.count(0.),
            "mean_delta": math.fsum(deltas) / len(deltas) if deltas else None,
            "missing_inputs_recorded": recorded, "rows_with_missing_inputs": incomplete,
            "missing_input_counts": dict(sorted(missing.items()))}


def audit(records: list[dict], meta: dict) -> dict:
    """Use only the decisions, evidence and optional diagnostics supplied by the caller."""
    nonfinancial = [r for r in records if r.get("model_scope") == "nonfinancial"]
    mismatched = sum(any(meta.get(k) and r.get(k) and meta[k] != r[k]
                         for k in ("run_id", "code_version", "registration_logic_version", "price_asof_date"))
                     for r in records)
    return {
        "version": VERSION, "source": {k: str(meta[k]) if meta.get(k) is not None else None for k in _SOURCE_KEYS},
        "source_mismatch_count": mismatched,
        "overall": _counts(records),
        "scope": _groups(records, lambda r: r.get("model_scope") if r.get("model_scope") in _SCOPES
                         else "unknown", _SCOPES),
        "dividend": _groups(nonfinancial, _dividend, _DIVIDEND),
        "dividend_after_size": _groups([r for r in nonfinancial if _size(r) == "both_pass"], _dividend, _DIVIDEND),
        "size_liquidity": _groups(nonfinancial, _size, _SIZE),
        "cash_flow": _groups(nonfinancial, _cash, _CASH),
        "sectors": _groups(records, lambda r: str(r.get("sector") or r.get("S33") or "業種不明")),
        "valuation_methods": _methods(records),
        "timing": _timing(records, meta),
        "score_comparison": _score_comparison(records),
    }


def _text(value):
    return str(value or "不明").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _cell(row, key):
    unknown = row.get(key + "_unknown", 0)
    total, n = row["count"], row[key]
    if not total or unknown == total:
        return "—"
    if unknown:
        return f"{n:,}（不明{unknown:,}）"
    if key in ("valuation_ok", "reverse_dcf_ok"):
        return f"{n:,}（{n / total:.1%}）"
    return f"{n:,}"


def _table(lines, groups, labels=None):
    lines += ["|区分|総数|規模・流動性通過|A完備|B完備|A適格|B適格|逆DCF|いずれか算定|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in labels or groups:
        row = groups[key]
        name = labels[key] if labels else key
        values = [_cell(row, k) for k in ("both_pass", *_FLAGS, "reverse_dcf_ok", "valuation_ok")]
        lines.append(f"|{_text(name)}|{row['count']:,}|" + "|".join(values) + "|")
    lines.append("")


def markdown(data: dict) -> str:
    """Render the audit without reading the source run or rerunning the selection."""
    source = data["source"]
    lines = [
        "# スクリーニング監査", "",
        f"価格基準日 {_text(source['price_asof_date'])} ／ 情報締切 {_text(source['information_cutoff'])} ／ "
        f"次回取引日 {_text(source['next_trade_date'])}",
        f"元の実行 {_text(source['run_id'])} ／ {_text(source['run_status'])} ／ "
        f"コード版 {_text(source['code_version'])} ／ 登録判定 {_text(source['registration_logic_version'])}", "",
        "保存時のA・B判定を使い、再採点はしていません。単一時点の構成差から、選定の原因や将来の成績は判断できません。", "",
        "構成表の分母は各行の総数です。各列を独立に集計しています。規模・流動性は両条件の通過数、"
        "完備は各枠の必須入力がそろった件数、適格は正式候補数です。同じ銘柄が両枠に入る場合があります。",
        "「いずれか算定」は配当割引・残余利益・DCFのうち一つ以上が使える件数です。簿価だけの銘柄は含めません。"
        "「—」は対象なし・未記録・無効設定を示します。", "",
    ]
    if data["source_mismatch_count"]:
        lines += [f"**要確認**　実行ID・版・価格基準日のいずれかが実行記録と異なる行が"
                  f"{data['source_mismatch_count']:,}件あります。", ""]
    _table(lines, {"全体": data["overall"], **{label: data["scope"][k] for k, label in _SCOPES.items()}})
    methods = data["valuation_methods"]
    if any(item["used"] for item in methods.values()):
        names = {"ddm": "配当割引", "residual": "残余利益", "dcf": "DCF"}
        lines += ["算定方式別の件数（重複あり、括弧内はその方式だけで算定）", "",
                  " ／ ".join(f"{names[k]} {v['used']:,}件（{v['only']:,}件）" for k, v in methods.items()), ""]
    lines += ["## 非金融株の配当と規模", "",
              "直近通期の実績1株配当で分類します。ゼロは無配、欠測は不明です。", ""]
    _table(lines, data["dividend"], _DIVIDEND)
    if any(group["count"] for group in data["dividend_after_size"].values()):
        lines += ["時価総額と流動性の両方を通過した銘柄だけに絞った場合", ""]
        _table(lines, data["dividend_after_size"], _DIVIDEND)
    lines += ["非金融株全体の時価総額・流動性判定", ""]
    _table(lines, data["size_liquidity"], _SIZE)
    lines += ["## 非金融株のキャッシュフロー", "",
              "上から順に、最初に該当する区分に集計します。最後の4行は直近3期とも営業CFがプラスの銘柄です。"
              "簡易FCFは営業CF＋投資CFです。投資の中身や持続性は別途確認が必要です。", ""]
    _table(lines, data["cash_flow"], _CASH)
    score = data["score_comparison"]
    lines += ["## Aの配点変更と欠測", ""]
    if score["paired"]:
        lines.append(f"同じ入力で新旧両方の点がある{score['paired']:,}件のうち、上昇{score['increased']:,}件、"
                     f"低下{score['decreased']:,}件、同点{score['unchanged']:,}件です。"
                     f"平均差（新−旧）は{score['mean_delta']:+.2f}点です。")
    else:
        lines.append("新旧両方の点が記録された銘柄はありません。")
    if score["missing_inputs_recorded"]:
        lines.append(f"任意項目の確認記録がある{score['missing_inputs_recorded']:,}件中、"
                     f"{score['rows_with_missing_inputs']:,}件に欠測があります。")
        labels = {"pbr": "PBR", "fcf_yield": "簡易FCF利回り", "vol_annual_20d": "年率換算ボラティリティ",
                  "atr_14_pct": "ATR比率", "max_drawdown": "最大下落率", "equity_ratio": "自己資本比率"}
        lines.extend(f"- {_text(labels.get(key, key))}　{count:,}件"
                     for key, count in score["missing_input_counts"].items())
    timing = data["timing"]
    lines += ["", "## 情報締切の確認", "",
              f"締切後の時刻がある銘柄は{timing['future_count']:,}件、行と実行記録で締切が異なる銘柄は"
              f"{timing['cutoff_mismatch_count']:,}件です。記録された時刻だけを比較し、過去の訂正履歴は検証していません。", "",
              "個別仮定は作成時刻が記録されたものだけを集計しています。", "",
              "|記録|対象数|締切内|締切後|時刻不明|", "|---|---:|---:|---:|---:|"]
    names = {"annual": "通期決算の開示", "guidance": "会社予想の開示", "margin": "信用残の利用可能時刻",
             "reverse_dcf_created_at": "逆DCFの個別仮定", "valuation_created_at": "評価の個別仮定"}
    for key, counts in timing["checks"].items():
        lines.append(f"|{names[key]}|{sum(counts.values()):,}|{counts['within']:,}|{counts['after']:,}|{counts['unknown']:,}|")
    lines += ["", "## 業種別（金融を含む）", ""]
    _table(lines, data["sectors"])
    return "\n".join(lines)
