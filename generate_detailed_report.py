# -*- coding: utf-8 -*-
"""単銘柄または screening_offline.csv から詳細分析Markdownレポートを生成する汎用スクリプト。

J-Quants Standard v1.5.0（JQ-UNIVERSE-AB-2.0 / JQ-STD-CORRECTED-1.2）の出力列に対応。
過去の特定銘柄ハードコード解説は廃止し、CSV/JSON の実測値のみを整形出力する。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fmt(val: Any, digits: int = 2, suffix: str = "") -> str:
    v = _num(val)
    return "未評価" if v is None else f"{v:,.{digits}f}{suffix}"


def _pct(val: Any, *, fraction: bool = False) -> str:
    v = _num(val)
    if v is None:
        return "未評価"
    return f"{(v * 100 if fraction else v):.1f}%"


def _flag(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "未評価"
    s = str(val).strip().lower()
    if s in ("true", "1"):
        return "合格"
    if s in ("false", "0"):
        return "不合格"
    return str(val)


def generate_detailed_report_from_csv(csv_path: str, code: str | None = None) -> str:
    """screening_offline.csv または単銘柄CSVから詳細Markdownレポートを生成する。"""
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"code": str}, low_memory=False)
    if df.empty:
        return "データがありません"
    if code is not None:
        target = str(code).strip().upper()
        matched = df[df["code"].astype(str).str.strip().str.upper() == target]
        if matched.empty:
            raise ValueError(f"銘柄コード {target} が {csv_path} に見つかりません")
        row = matched.iloc[0]
    else:
        row = df.iloc[0]

    q_items = [
        ("Q1", "当期純利益 > 0"),
        ("Q2", "営業CF > 0"),
        ("Q3", "営業CF > 当期純利益"),
        ("Q4", "ROA (NP/TA) 前年比改善"),
        ("Q5", "営業CFマージン (CFO/Sales) 前年比改善"),
        ("Q6", "自己株控除後・調整済み株数が非増加（希薄化なし）"),
        ("Q7", "純資産比率 (Eq/TA) 前年比改善"),
    ]
    lines = [
        f"# 銘柄詳細分析レポート: {row.get('code', 'N/A')} {row.get('name', 'N/A')}",
        "",
        f"- 業種: {row.get('sector', 'N/A')} (S33: {row.get('S33', 'N/A')})",
        f"- 価格基準日: {row.get('price_asof_date', 'N/A')} / 情報締切: {row.get('information_cutoff', 'N/A')}",
        f"- 現在株価: {_fmt(row.get('price'), 1, '円')} / 時価総額: {_fmt((_num(row.get('market_cap')) or 0) / 1e8 if _num(row.get('market_cap')) else None, 1, '億円')} ({row.get('market_cap_source', 'N/A')})",
        f"- ロジック版: 登録候補 {row.get('registration_logic_version', 'N/A')} / 基礎データ {row.get('logic_version', 'N/A')}",
        "",
        "## A・B 登録候補判定サマリー",
        "",
        f"- A枠（割安・財務良好・成長）: 状態={row.get('registration_a_status', 'N/A')} / 順位={row.get('registration_a_rank', 'N/A')} / 点数={_fmt(row.get('registration_a_score'))}",
        f"- B枠（高成長・信用売残スイング）: 状態={row.get('registration_b_status', 'N/A')} / 順位={row.get('registration_b_rank', 'N/A')} / 点数={_fmt(row.get('registration_b_score'))}",
        f"- 価格局面: {row.get('registration_price_state', 'N/A')} / 信用需給: {row.get('registration_supply_state', 'N/A')}",
        f"- 旧方式比較: レーン={row.get('candidate_lane', 'N/A')} / FE={_fmt(row.get('fundamental_edge_score'))} / 推奨点={_fmt(row.get('recommendation_score'))}",
        "",
        "## バリュエーション・資本効率・キャッシュフロー",
        "",
        f"- PS: {_fmt(row.get('ps'))}（業種比PS: {_fmt(row.get('ps_vs_sector'))}）",
        f"- 実績PER: {_fmt(row.get('per_actual'))}倍 / 予想PER: {_fmt(row.get('per_forward'))}倍 / 保守PER: {_fmt(row.get('per_conservative'))}倍",
        f"- PBR: {_fmt(row.get('pbr'))}倍 / ROE: {_pct(row.get('roe'), fraction=True)} / 予想ROE: {_pct(row.get('fwd_roe'), fraction=True)}",
        f"- 営業利益率: {_pct(row.get('operating_margin'), fraction=True)} / FCF利回り: {_pct(row.get('fcf_yield'), fraction=True)} / 予想配当利回り: {_pct(row.get('forward_dividend_yield'), fraction=True)}",
        "",
        "## 成長性・予想修正",
        "",
        f"- 3年売上CAGR: {_pct(row.get('sales_cagr'), fraction=True)}",
        f"- 通期営業利益前年比: {_pct(row.get('op_income_yoy_pct'))} / 直近累計営業利益前年同期比: {_pct(row.get('interim_op_income_yoy_pct'))}",
        f"- 会社予想純利益前期比: {_pct(row.get('forward_np_change'), fraction=True)} / 会社予想営業利益前期比: {_pct(row.get('forward_op_change'), fraction=True)}",
        f"- 前回予想からの修正率: 純利益 {_pct(row.get('forecast_revision_rate'), fraction=True)} / 営業利益 {_pct(row.get('forecast_op_revision_rate'), fraction=True)}",
        "",
        "## 財務品質（summary_quality_7）",
        "",
        f"- 合格項目数: {row.get('summary_quality_score', 'N/A')}/7（取得 {row.get('summary_quality_available', 'N/A')}/7）",
        f"- 利益品質: {row.get('earnings_quality_flag', 'N/A')}（Accrual: {_fmt(row.get('accrual_ratio'), 3)} / NP÷OdP: {_fmt(row.get('np_to_ordinary'), 2)}）",
        "",
    ]
    for key, desc in q_items:
        lines.append(f"- {key}（{desc}）: {_flag(row.get(key))}")
    lines += [
        "",
        "## テクニカル・外部TradingBot整合参考",
        "",
        f"- MA25: {_fmt(row.get('ma_25'), 1)} / MA50: {_fmt(row.get('ma_50'), 1)} (乖離 {_pct(row.get('distance_from_ma50'), fraction=True)}) / MA200: {_fmt(row.get('ma_200'), 1)} (乖離 {_pct(row.get('distance_from_ma200'), fraction=True)})",
        f"- 日次ATR14%: {_pct(row.get('atr_14_pct'), fraction=True)} / 年率ボラ20d: {_pct(row.get('vol_annual_20d'), fraction=True)} / 最大DD: {_pct(row.get('max_drawdown'), fraction=True)}",
        f"- 日足SMA50/200 2日連続参考: LONG相当={row.get('sma50_200_long_2d', 'N/A')} / EXIT相当={row.get('sma50_exit_2d', 'N/A')}",
        f"- 騰落率: 21d {_pct(row.get('return_21d'), fraction=True)} / 63d {_pct(row.get('return_63d'), fraction=True)} / TOPIX相対63d {_pct(row.get('return_rel_topix_63d'), fraction=True)}",
        "",
        "## 需給（信用残・機関空売り）",
        "",
        f"- 買残: {_fmt(row.get('registration_margin_long'), 0, '株')} / 売残: {_fmt(row.get('registration_margin_short'), 0, '株')}（うち制度売残: {_fmt(row.get('registration_margin_short_std'), 0, '株')}、一般売残比率: {_pct(row.get('registration_margin_general_short_pct'))}）",
        f"- 売残/20日平均出来高: 総売残 {_fmt(row.get('registration_margin_short_to_volume_20bd'))} / 制度売残 {_fmt(row.get('registration_margin_std_short_to_volume_20bd'))}",
        f"- 売残20営業日変化: 総売残 {_pct(row.get('registration_margin_short_change_20bd_pct'))} / 制度売残 {_pct(row.get('registration_margin_std_short_change_20bd_pct'))}",
        f"- 機関空売り報告観測合計: {_pct(row.get('short_report_observed_ratio_sum'), fraction=True)}（対象主体数: {row.get('short_report_active_holders', 0)}）",
        "",
        "---",
        "*本レポートは保存済みオフライン分析結果の要約であり、注文指示ではありません。*",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="screening_offline.csv から単銘柄詳細レポートを生成")
    ap.add_argument("csv_path", help="screening_offline.csv または単銘柄CSVのパス")
    ap.add_argument("--code", help="対象銘柄コード（省略時は先頭行）")
    ap.add_argument("--out", help="出力Markdownパス（省略時は標準出力とファイル保存）")
    args = ap.parse_args(argv)
    report = generate_detailed_report_from_csv(args.csv_path, args.code)
    csv_file = Path(args.csv_path)
    suffix = f"_{args.code}" if args.code else ""
    out_path = Path(args.out) if args.out else csv_file.parent / f"{csv_file.stem}{suffix}_detailed_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"詳細レポートを生成しました: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
