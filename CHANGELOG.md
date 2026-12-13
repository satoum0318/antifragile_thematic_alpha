# Changelog

## 1.8.0 — 2026-12-14

- [配当割引・残余利益・DCFと選定監査](docs/JQuants_Valuation_Audit.md)を追加。無配、減配、投資負担、金融業に応じて利用可能な評価方法を併記し、個別の配当列、FCFF、資産調整、ROICとWACCの差に対応しました。参考価値による加点・除外はありません。
- 登録候補ロジック `JQ-UNIVERSE-AB-2.3` でAのPBR・簡易FCF・下落耐性の配点を固定。欠測時に残った項目の配点が増える問題を修正し、確認済み点・欠測時の上限・旧配点との比較を保存します。FCF利回りは正負を含む3期中央値を採用しました。予想成長率の30ポイント差と純利益予想の−30%境界の丸め誤差も修正しました。
- `--phase valuation` で保存済み結果の評価と監査を別フォルダーに出力できます。元の順位と情報締切は保持します。オフラインテスト640件成功。単一時点での試算と採点の比較で、将来の投資成績への効果は未検証です。

## 1.7.0 — 2026-12-14

- [逆DCF診断](docs/JQuants_Reverse_DCF.md)（`JQ-REVERSE-DCF-1.0`）を追加。3期の営業CF＋投資CFを使う自動計算と、FCFF・純有利子負債・WACCを指定する企業別の計算に対応しました。割引率を上下1ポイント変えた結果と、独自予測がある場合の成長率差・参考株価を表示します。
- A・Bの採点後に診断を加え、レポート・CSV・JSONへ保存します。`--phase reverse-dcf` では過去の保存結果を使い、元の実行結果から独立した診断ファイルを出力できます。追加のAPI通信はありません。
- 登録候補ロジック `JQ-UNIVERSE-AB-2.2`、基礎データロジック `JQ-STD-CORRECTED-1.4` と生キャッシュの形式は維持しました。投資成績への効果は未検証です。
- オフラインテスト516件成功（新規73件）。2026-12-10基準の保存結果3,690件のうち1,170件を自動算定し、割引率7%・8%・9%の計3,510通りで、逆算した成長率から元の時価総額を復元できることを確認しました。

## 1.6.1 — 2026-12-13

コード版 `1.6.1`、登録候補ロジック `JQ-UNIVERSE-AB-2.2`、基礎データロジック `JQ-STD-CORRECTED-1.4`。

- 機関空売りの取得範囲を価格・財務と独立に管理。価格基準日の90日前から基準日まで、取得した公表日と未確認日を銘柄別に記録します。旧版の取得範囲が不明な履歴や欠損日は日次更新で再取得します。最新報告の比率が同一名義・同一時点で矛盾する場合は行順で決めず、未確認として扱います。履歴未確認時は警告を表示し、Aの機関空売りによる保留とBの加点を停止します。
- Bの需給点を信用売残の出来高比45%、変化率40%、機関空売りの補助点15%に固定。下落警戒時や補助点を計算できない場合もほかの配点を維持します。BのMA200乖離上限を旧価格分類と独立に適用し、増益率などの境界で丸め誤差を考慮します。
- 優待クロス疑い時は売残株数・出来高比・変化率を制度信用で統一し、制度売残ゼロや内訳矛盾を正式B・B参考候補から除きます。レポートに実際に採用した予想成長率・利益の種類・修正率・中間営業利益の補正を表示し、B参考欄もB固有の価格局面を表示します。
- バックテストで評価期間後の欠測がMAE、MFE、SMA50退出、TOPIX超過リターンに影響しないよう修正。記録された評価開始営業日が収録範囲外なら未評価とし、同一入力の銘柄重複を統合します。同じコードで評価入力が異なる場合はエラーにします。
- 同日に同じ比率が再公表された場合も、時刻付きの空売り報告を公表時刻別に保持します。情報締切時点の比率が入力の並び順で変わる問題を修正しました。
- オフライン回帰テスト443件成功（新規49件）。実際の取得履歴の補完は次回の通常更新で行います。投資成績の改善は未検証です。

## 1.6.0 — 2026-12-11

コード版 `1.6.0`、登録候補ロジック `JQ-UNIVERSE-AB-2.1`、基礎データロジック `JQ-STD-CORRECTED-1.3`。2026年9〜12月の実運用20基準日バックテストおよび12月MSQ通過・先物下落局面の監査に基づき、下落相場（`risk_off`）での選定精度と防御力を強化。

### 市場レジーム・基礎データ（`JQ-STD-CORRECTED-1.3`）
- **`market_regime()` のチャタリング防止と急落初動検知（`JQuamtsScreeningBot.py`）**: MA200近傍で25日線が大きく下向き（`d200 < +2%` かつ `slope25 <= -2.5%`）の間は1日の一時反発で `risk_off` を解除しないヒステリシスを追加（実データ：12/02〜12/03のダマシ解除を解消）。併せてMA50割れかつ急落初動（`slope25 <= -3%` または `return_topix_21d <= -6%`）を早期 `risk_off` 検知し、`regime_d50`・`return_topix_21d` を診断列に追加。

### A・B登録候補・下落相場防御（`JQ-UNIVERSE-AB-2.1`）
- **会社予想の特別利益歪み（`FNP/FOP` 異常）の自動補正（`jq_universe.py`）**: `forecast_net_income / forecast_operating_income > 1.15` かつ「予想純利益成長率 − 予想営業利益成長率 > 30pt」または「実績PER / 予想PER > 1.5」を満たす一過性特別利益偏重銘柄（例：`7239 タチエス`、`2501 サッポロ`、`6875 メガチップス`）を検出。恒常的な持分法投資利益企業（海運・商社等）を誤爆せず、特益歪み銘柄のみ `eval_per` を実績/保守PERへ、予想成長率を本業 `forward_op_change` へ補正し `forecast_special_profit_distortion` を警告表示。
- **`risk_off` 時の外部Bot整合（`sma50_exit_2d` 保留）**: `market_regime == "risk_off"` 下で `sma50_exit_2d == True`（2営業日連続SMA50割れ＝外部TradingBotの日足EXIT状態）の銘柄をA・B両枠で自動保留（`sma50_exit_2d_risk_off_wait`）。実データ検証で 12/04→12/08 に `-10.12%` 下落した `2782 セリア` や 12/03 の `6258 平田機工`（`-3.84%`）の被弾を回避。
- **`risk_off` 時のB枠防御・A枠バリュエーション/機関空売り防御**:
  - **B枠**: `risk_off` 時に予想PER > 40倍（`b_high_valuation_risk_off_wait`）、MA200上方乖離 > 15%（過熱許容帯の通常30%→15%引き締め）、高ボラ（ATR > 5.5% / 年率ボラ > 65%）を保留。さらに `risk_off` 時は下落局面でマイナスIC（売り崩し圧力）となる機関空売りの需給加点を停止し、3%以上で `high_institutional_short_in_risk_off` を警告。
  - **A枠**: 機関空売り3%以上で警告（`high_institutional_short_observed`）、`risk_off` 時は機関空売り5%以上（`high_institutional_short_risk_off_wait`、例：`6877` 6.0%）、予想PER > 20倍（`a_high_valuation_risk_off_wait`）、業種比PS > 2.5倍（`sector_valuation_rich_risk_off_wait`）を保留、負のFCFに `negative_fcf_in_risk_off` を警告。
- **レポート改善（`jq_universe_report.py`）**: 全新規理由・警告の日本語ラベルを追加し、優待クロス疑い銘柄の信用テーブルに制度信用売残/20日出来高比（`（制度売 ...）`）を併記。

### 検証・高速化
- **`backtest_ic.py` の共有価格キャッシュ導入**: 複数スナップショット分析時に同一価格スナップショットの銘柄価格をメモリ共有（`price_cache`）し、ディスク再読込を削減。
- **実データ再シミュレーション（12/03・12/04・12/08）**: 12/03→12/08（TOPIX `-2.31%`）のA Top10平均リターンが `-2.32%` → **`-1.86%`**、12/04→12/08（TOPIX `-0.59%`）が `-1.75%`（最悪 `-10.12%`）→ **`-0.47%`**（最悪 `-3.45%`）へ改善。B枠は `risk_off` 中の勝率0%被弾を自動停止（`0件`）。
- **オフライン回帰テスト**: **394件全件合格**（既存388件＋v1.6.0新規6件）。

## 1.5.1 — 2026-12-03

コード版 `1.5.1`（登録候補ロジック `JQ-UNIVERSE-AB-2.0`、基礎データロジック `JQ-STD-CORRECTED-1.2`）。全コード・実キャッシュ（3,689銘柄）・最新実行結果（`r_20261201_130020_889457_2f5495`）の精密監査で検出したバグを修正。

### バグ修正履歴（基礎データ・収集・分析：`JQuamtsScreeningBot.py`）
- **決算予定の過去衝突による永久ブロック修正（`earnings_context`）**: ストリーム別の最新公表日時ごとに予定日集合を管理するよう改め、過去の重複公表（2021年等）で最新予定や `earnings_blackout` 保護が潰れるバグを解消（実データ：`3097 物語コーポレーション` の 2027-02-10 予定復旧、`7984 コクヨ` の誤 `conflicting_latest_schedule` 解消）。
- **自己株控除基準の2期統一（`summary_quality`・`valuation`）**: 当期・前期の片方だけ `TrShFY` が欠損している場合に「自己株控除後」と「発行済総数」を直接比較して `Q6` や `eps_proxy_endshares_yoy_pct` が歪むバグを修正（実データ56銘柄に影響；両期 `treasury_excluded` のときのみ控除後、それ以外は両期 `shares_adjusted` に統一し `q6_basis` に明示）。
- **決算予定取得失敗時の誤完了フラグ修正（`collect`）**: `fins/earnings-date` 取得失敗時に `required_errors` が立っていても `item['complete'] = True` になっていた不具合を修正し、未完了として再試行キューに残すよう変更。
- **利益品質の非連続期混入・通貨未確認修正（`earnings_quality`・`analyze_symbol`）**: `consecutive(history, 3)` の範囲を超えた非比較4〜5期目（会計基準変更前・非連結・変則決算等）が `op_margin_z` / `normalized_np` に混入し、4〜5期目欠損で全指標が `None` 落ちするバグを修正（実データ153銘柄で混入、7銘柄で欠測落ち）。併せて `normalized_per` にJPY確認済み時価総額（`mcap_ok`）を渡すよう修正。
- **株式分割後の予想配当利回り過大計算を防止（`analyze_symbol`）**: `forward_dividend_yield` に `guidance_status == 'valid'`・`currency == 'JPY'`・期末以降の非分割（`share_factor == 1.0`）チェックを追加し、分割前公表DPS÷分割後株価による3〜5倍の水増しを解消（実データ：`6474 不二越`・`4616 川上塗料`・`7921`・`7433 伯東`）。
- **会社予想の同時刻異四半期衝突・先祖返り・値漏れ修正（`guidance_row`・`guidance_publication`・`guidance`）**: 同一開示時刻に異四半期の訂正短信（例：`4507 塩野義製薬` の 1Q＋2Q 訂正）が出た場合は最新四半期を採用し、後日遅れて公表された旧四半期訂正での先祖返りを防止。`ambiguous` / `missing` 時に `forecast_operating_income` 等が漏れるバグ（実データ：`4565 ネクセラファーマ`）と、前回 `missing` のみの場合に `previous_guidance_disclosed` が残留するバグを解消。
- **空売りキャッシュ保護と履歴区別（`analyze_symbol`・`update_daily`）**: `short` キャッシュ読込に `try/except` 保護を追加し任意診断破損による銘柄分析失敗を防止。初期90日履歴を持たない日次更新のみの空売りキャッシュは `status='partial_daily_only'` として初期履歴ありの `complete` と区別。`update_daily()` の1行ごと全履歴マージを銘柄別バッチマージへ最適化し `Code` を `.strip().upper()` 正規化。
- **設定・リプレイ・堅牢性修正**: `Config.load()` で `JQ_RPD` 以外の必須整数項目に `null` がすり抜けて実行時クラッシュするバグと環境変数 `REGISTRATION_RULES` のJSON未パースを修正。`score_snapshot()` で `valuation` 付きスナップショットの過去 `--asof` リプレイ対応と `except DataError` 時の `global_issues` 引き継ぎを修正。`published_at()` の空白時刻フォールバック、ID検証のパストラバーサル（`..`/`.`）拒否、`write_run()` の Windows ディレクトリ置換リトライと `.latest_*` 掃除、`collect_all` の全バッチ累積 `terminal_failed_codes` 集計と終了コード `2` 返却、`collect_globals()` の過去 `asof` 基準窓、`scenario_values()` のゼロ除算ガード、`analyze_symbol()` の `roe` 自己資本ゼロ時フォールバック防止、`attach_registration()` の `selected_codes` セット化を適用。

### バグ修正履歴（A・B登録候補・レポート：`jq_universe.py`・`jq_universe_report.py`）
- **優待クロスフィルタの汚染変化率漏れ修正（`_supply`・`_b_reference`）**: 優待クロス疑い（`yutai_suspected`）で制度信用売残へ切り替えた際、`std_short_change` が `None`（基準残高ゼロ等）でも総売残の汚染変化率がそのまま残っていたバグを修正（実データ24銘柄）。`_b_reference()` の履歴不足許容判定も制度信用変化列へ整合。
- **レポートの「採点用PER」・B枠「価格局面」矛盾と日本語ラベル修正**: `jq_universe.py` から実評価PER（`registration_eval_per` / `registration_eval_per_basis`）とルート別価格局面・警告（`registration_{a,b}_price_state` / `registration_{a,b}_price_warnings`）を出力し、`jq_universe_report.py` がこれを表示するよう修正（実データ：`3397 トリドール` で実判定PER 66.24 に対し旧保守PER 200.63 や「過熱・条件待ち」と矛盾表示されていた問題を解消）。未翻訳だった `market_risk_off` および `forward_np_decline_offset_by_op_growth` の日本語ラベルを追加。
- **大幅最終減益の素通り防止と一過性解除の厳格化（`_growth`・`evaluate`）**: `forward_np_change <= -0.30`（大幅最終減益予想）の場合は `forward_op_change` による救済を禁止（実データ21銘柄の素通りを防止）。`b_core_growth_verified` で `accrual_ratio is None` / `forward_op_change is None`（未開示）を条件充足扱いしていたバグを修正し、解除対象を `eps_growth_too_high_oneoff_risk` のみに限定（`extremely_low_possible_oneoff` は保留維持、実データ17銘柄の誤解除を防止）。`UniverseConfig.validate()` に v1.5.0 新規パラメータの境界検証を追加。

### バグ修正履歴（信用差分・補助ツール：`jq_margin_workflow.py`・`runner.py`・`backtest_ic.py`）
- **信用残 `published_date` 高速差分取得のフォールバック・整合性修正（`jq_margin_workflow.py`）**: 新規上場銘柄（実運用 2026-12-01 の `667A` 1社）が増えただけで全3,689銘柄の高速差分を放棄し64分フル再収集していた欠陥を修正し、既存銘柄は高速差分更新・新規上場と破損キャッシュ銘柄のみ個別取得するハイブリッド経路へ改善。併せて `old` 破損時の過去履歴消失防止、同一 `(Code, Date)` 矛盾行の上書き防止（`conflicting_rows` 検出維持）、`daily_self_quota_reached` 再送出、検証失敗銘柄の `terminal_failed_codes` 計上漏れ修正、`margin_refresh()` での `screening_scope`（TPM除外）尊重、`margin_analyze()` でのドラフト価格参照警告、`write_margin_run()` の Windows リトライ置換を実装。
- **`runner.py`・`backtest_ic.py` 修正**: `runner.py` に `--apply-gc` 転送を追加。`backtest_ic.py` の `pool_lane_stats()` に `mean_excess_return`・`mean_mae`・`mean_mfe`・`mean_sma50_exit_return` の集計を追加。
- **検証**: オフライン回帰テスト **388件全件合格**（既存373件＋v1.5.1新規バグ修正回帰テスト15件）。

## 1.5.0 — 2026-11-30

コード版 `1.5.0`、登録候補ロジック `JQ-UNIVERSE-AB-2.0`、基礎データロジック `JQ-STD-CORRECTED-1.2`。全コード・ドキュメント・実キャッシュ（3,690銘柄・過去30ラン）の監査に基づく全面改訂。詳細は [v1.5.0 監査・改善レポート（HTML）](docs/Screening_Audit_and_Upgrade_Report_v1.5.0.html) を参照。

### 基礎データ・バグ修正（`JQ-STD-CORRECTED-1.2`）
- `consecutive()`・`interim_operating_growth()` で `SigChgInC` / `MatChgSub`（子会社異動・連結範囲変更）をハード除外から監査警告（`consolidation_scope_changed` / `consolidation_scope_flags` / 総資産YoY+40%超の `ma_asset_expansion_watch`）へ降格。会計基準変更・連結/非連結切替・変則決算・日付欠落のハード除外は維持。流動大型925社の比較可能率が 41.6%（385社）→ 94.5%（874社）へ回復。
- `EarnForecastRevision` で通期予想列が全空欄かつ2Q累計予想列または配当予想列のみ更新された行を通期予想ストリームから分離し、前回有効通期予想への遡及比較を修正（`6101 ツガミ` +32.4% 等、流動大型925社中で消失していた前回予想比を復元）。併せて本業の予想売上（`FSales`/`NxFSales`）・予想営業利益（`FOP`/`NxFOP`）・予想OP修正率・予想配当（`FDivAnn`/`NxFDivAnn`）を抽出。
- `/equities/valuation` から `MktCap` に加え `PBR`・`ROE`・`FwdROE`・`FwdPER`・`PER` を取り込み、`FCF = CFO + CFI`・`fcf_yield`・`cfo_yield`・`forward_op_yield`・`earnings_yield_forward`・`forward_dividend_yield` を追加（追加APIコストなし）。
- `Q6` を自己株式（`TrShFY`）控除後の分割調整済み実質流通株数ベース（非増加）へ改訂し、`eps_proxy` も自己株控除後株数へ整合（925社中Q6合格 109社 → 524社）。`earnings_quality()` を `watch`（ハード保留）と `caution`（キャッシュ裏付けあり・警告のみ）へ2段階分離。
- `technicals()` に `ma_50`・`distance_from_ma50`・`atr_14`・`atr_14_pct`・`sma50_200_long_2d`・`sma50_exit_2d` を追加（外部TradingBot整合参考指標）。
- `collect_globals()` のカレンダー先読みを `+45日` → `+150日` へ拡大。`update_daily()` へ `/markets/short-sale-report` のオプショナル日次更新を追加し、報告主体別最新残高の観測合計（`short_report_observed_ratio_sum` / `short_report_active_holders`）を算出。
- `price_frame()` / `share_factor()` の内部ループを `iterrows()` から NumPy 配列走査へ最適化し、オフライン分析を約4倍高速化。

### A・B登録候補ロジック刷新（`JQ-UNIVERSE-AB-2.0`）
- **A枠**：高マージン優良株のPS上限緩和（営業利益率15%以上かつ予想PER 25倍以下ならPS 4.5まで許容）、予想PER主評価＋益回り非線形採点＋業種相対PS＋PBR＋FCF利回りの複合バリュー、本業予想OP・中間OP・上方修正率の成長反映、低ボラ・DD・自己資本比率のディフェンス軸（10点）および `market_risk_off` 時の超高ボラ自動保留（`high_volatility_risk_off_wait`）を導入。配点は品質30 / 成長25 / 評価30 / ディフェンス10 / 価格局面5。
- **B枠**：流動大型株の実態に合わせ売残/20日平均出来高閾値を `1.0` → `0.15` へ改訂。`jq_margin.py` に制度信用売残ベース出来高比・変化率を追加し、一般信用売残偏重（75%以上）の優待クロス疑い（実測18社）を自動検出して制度信用売残で再判定。機関空売り観測合計を需給スコアへ補助統合。MA200上方乖離上限をB専用 `30%` へ分離し、本業営業利益・営業CF裏付けのある高成長銘柄の一過性誤除外を解消。配点は品質25 / 成長35 / 評価10 / 持続性20 / 需給10（B参考候補満点70点）。
- **レポート・外部Bot整合**：`jq_universe_report.py` にPBR/ROE/FCF利回り・予想OP比・外部TradingBot整合表（MA50乖離・ATR14%・2日連続SMA50/200参考位置）・Top10業種偏り警告を追加。同一2026-11-24スナップショット比較で A適格 3社 → 15社、B適格 0社 → 2社、B参考 6社 → 24社。

### 検証基盤・運用高速化・ストレージ・保守性
- `backtest_ic.py` に凍結TOPIX超過リターン、全ユニバース対象クロスセクションIC（`ic_universe_summary.csv`）、5分位スプレッド（`quintile_stats.csv`）、重複イベント排除集計（`lane_stats_dedup.csv`）、MAE/MFE、外部Bot SMA50-2日割れEXIT近似リターンを追加。
- `jq_margin_workflow.py` に `published_date` 指定の日次差分一括取得（`prefer_daily_diff=True`、通常一括実行から自動利用、未対応時は従来取得へフォールバック）を実装し、日々の信用残更新を約60分 → 1分未満へ短縮。
- `jq_screening_workflow.py` の30日全履歴更新を銘柄コードハッシュで20〜30日に分散ローリング化。
- `Store` に2文字サブディレクトリシャーディング（旧フラットオブジェクト自動フォールバック互換）と安全な `--phase cache-gc`（既定ドライラン、`--apply-gc` で削除）を実装。`write_run()` から完全重複の `screening_offline_{run_id}.csv` を削減。
- 死蔵していた `generate_detailed_report.py`（特定銘柄ハードコード）を現行 `screening_offline.csv` 対応の汎用単銘柄詳細レポート生成ツールへ刷新。
- オフライン回帰テスト **373件全件合格**（既存362件＋v1.5.0新規11件）。

## 1.4.0-rc3 — 2026-11-25

- 通期会社予想を会計範囲・対象年度・公表時刻で統合し、前回公表時点からの修正率を計算。部分訂正の比較可能性フラグには項目別の出典を保持。
- 既知の条件未達と入力不足を銘柄・枠別に集計。日次更新では今回の基準日終値を確認し、時価総額データ全体が欠ける場合は公開を停止。選択した信用データの銘柄別検証失敗を正式B・B参考に反映。
- 財務の対象期間、予想の比較元、PERの利益基準、信用申込日までの5・20営業日の株価騰落を表示。固定期間リターンの欠測理由と各枠・期間の評価可能数を出力。
- オフラインテスト362件成功。2026-11-25の保存入力3,690銘柄で、正式Aは7947・1980・1939の順、正式Bは0件。Aは対象外から保留へ209件、保留から対象外へ6件、Bは対象外から保留へ10件移動した。

## Code `1.4.0-rc2-swing-review` - 2026-11-20

- 非連結の決算短信と業績予想修正で異なる予想列を選択し、実績と予想の会計範囲を揃える。基礎データロジック版は `JQ-STD-CORRECTED-1.1-rc1`。
- 日付だけの当日決算予定を、保存した観測時刻に基づいて判定する。締切後の観測と、観測根拠のない過去入力を区別する。
- 新たな収集では `/equities/valuation` の時価総額を使う。自己株式控除後の定義と取得元を保存し、日足時価総額を持つ過去snapshotの再分析に対応する。
- 信用申込日を価格基準日より前の直近営業日に固定してBの残高・変化を比較する。引け後の新しい日次分より1営業日遅れる場合があり、共通日の欠測はB保留になる。
- MA200以上でも終値がMA25未満かつ21営業日騰落率が負なら、A/Bの正式候補を反落待ちとして保留する。B参考候補では確認事項を表示する。Bが使用しない業種比PSの不足をBの保留理由から除く。登録候補ロジック版は `JQ-UNIVERSE-AB-1.2-rc1`。
- 最新結果の公開直前に想定売買日を再確認し、分析中の寄り付き跨ぎを検出する。
- `backtest_ic.py` を現行A/B結果とStandard価格snapshotに対応させ、公開後の評価開始日、指定営業日数、未成熟期間の欠測を修正する。既定の評価窓は21・63・126・252営業日。
- README、A/B実装仕様、基礎データ計算の正本、マニュアル案内に処理と検証範囲を反映する。

コード実装タグは `code-v1.4.0-rc2-swing-review`、リリースタグは `release-v1.4.0-rc2-swing-review`。オフライン回帰テストは全335件成功。非連結予想の会計範囲、当日決算予定の観測時刻、共通信用申込日、日足時価総額がない入力、反落保留、コピー中の寄り付き跨ぎと前回結果の保持、固定期間リターンを検証した。実APIによる本番データの再収集は実施していない。

## 未リリース `1.4.0-rc1-b-reference` - 2026-10-01

- 正式なB適格が0件でも人が比較して判断できるよう、独立したB参考候補を最大2件表示。財務・成長・流動性・企業規模・評価額・鮮度の条件を保ち、売残の量・増減履歴、株価の弱さ・過熱を確認事項として表示する。
- 参考点は既存Bの財務品質・成長・評価額の合計（既定75点満点）。欠測分の再配点や適格扱いへの変更は行わない。財務不備・重大リスク・一過性警告・時点不整合などが残る銘柄で件数を補わない。
- Markdownに参考候補の欄を追加し、`top_registration_reference_b.csv` と `registration_reference_b.csv` を出力。正式A/B判定と旧採点は保持。登録候補ロジック版を `JQ-UNIVERSE-AB-1.1-rc1` に更新。
- 10月1日の保存済み3,695件を再判定し、既存の判定・点数・理由の変更0件を確認。参考候補条件の通過は4件、表示は2件。取得時点は9月30日価格・10月1日12:00情報締切を維持。
- 検証：オフラインテスト全307件成功。財務不合格や信用時点不整合の除外、履歴不足の限定的な許容、正式適格への混入防止、安定順位、最大2件の表示・CSV出力・保存hashを確認。実APIによる再収集は行わず、保存済みデータの確認用レポートを別途生成。

## Code `1.3.0-rc2-guided-screening` - 2026-10-01

- 通常メニュー「1」の価格・財務の履歴更新中、再開情報 `screening_workflow_resume.json` の置き換えが `WinError 5` で拒否され、更新が停止する事象に対応。
- Windowsで再開情報などのファイル置き換えが一時的に拒否された場合（`WinError 5/32/33`）、最大8回、合計4.55秒の待機を挟んで再試行。置き換えが成功するまで既存ファイルを保持する。
- 拒否が続く場合も、失敗・中断処理での再開情報保存エラーが元の停止理由を隠さないように修正。更新状態は別途保存を試み、前回のランキングを保持する。中断時に状態保存が失敗した場合は、その旨を表示する。
- 一時ファイルの削除失敗は警告として記録し、元の保存エラーを保持する。再起動後の通常メニュー「1」で保存済み情報から再開できる。
- 検証：オフラインテスト全257件成功。Windowsで実際にファイルを開いて置き換えを拒否させた後の復旧、一時的・継続的な保存失敗、前回結果の保持、中断・再開を確認。実APIでの再収集は行っていない。
- A/Bの採点式・閾値、API取得対象、キャッシュ形式は変更なし。起動中のプログラムは `q` で終了して再起動し、通常メニュー「1」で再開する。キャッシュの削除は不要。

コード実装タグ：`code-v1.3.0-rc2-guided-screening`。リリースタグ：`release-v1.3.0-rc2-guided-screening`。両タグは修正コードと文書を含む同じコミットを参照する。

## Code `1.3.0-rc1-guided-screening` - 2026-09-30

- 通常メニュー「1」を最新データの取得からA・B分析までの一括実行に変更。保存結果、単銘柄、更新状況を通常メニューに置き、旧1〜12を詳細操作へ移動。
- 初回・新規銘柄・日々の価格/財務/決算予定・日次信用残・30日を目安とした全履歴再取得を自動判定。財務全履歴の取得日を価格確認日と分離。
- 差分開始日を価格・財務・決算予定の最古の確認日から決め、直近7暦日を重複取得。財務の日付だけが新しい場合の価格欠落を修正。
- 一括実行の対象は一般投資家向け市場の普通株。TOKYO PRO MARKETは対象外として保存し、財務未提供・価格不足・通信失敗と区別。旧スナップショットの対象範囲は変更しない。
- 一括処理のチェックポイント、30秒のハートビート、正確な信用入力ID、更新状態を保存。古い価格・全体更新失敗ではランキングを公開せず、保存済み結果を前回分として表示。
- A/Bの採点式・閾値、売買注文、資金配分は変更なし。データ更新と対象市場の整理による結果差は発生する。
- 検証：全241件成功。模擬応答から実際の更新・信用診断・採点・公開までを統合検証。実APIでの全銘柄収集は開発中には実行していない。

操作は [README](README.md#普段の操作)、詳細は [実装仕様](docs/JQuants_Universe_AB_Implementation.md) を参照。

### 運用確認・文書追記（2026-09-30）

- 利用者による通常メニュー「1」の実行後、保存済み結果を確認。価格基準日 `2026-09-30`、情報締切 `2026-09-30T19:35:04.028077+09:00`、実行ID `r_20260930_201114_615548_c1908c`。
- 収集対象3,695件のうち取得済み3,686件、財務データ不足による未評価9件、市場による対象外190件。信用残の取得は3,695件完了、失敗・未処理とも0件。結果は `partial_universe` として公開されており、全件評価済みではない。
- A適格9件、B適格0件、両枠不適格で少なくとも一方が保留の銘柄26件。今回の件数は入力時点に依存する運用確認結果であり、投資成績や候補数の保証ではない。
- 信用残は全対象で9月29日申込分。診断可能な3,672件では5・20営業日変化の履歴が不足し、23件は銘柄区分が対象外。Bは有効な売残変化を必要とするため評価根拠がそろわず、他の成長・流動性等の条件未達も残る。履歴不足は同日の再取得では解消しない。
- 既存のターミナル表示とMarkdown保存の関係をREADMEに明記。メニュー「1」で作成した `output_standard/history/<実行ID>/report_registration_top10.md` を、完了時とメニュー「2」で表示する。過去の実行結果も各履歴フォルダーに保持する。
- 今回の追記は文書のみ。実行コード・コード版・採点条件は変更せず、上記241件はコード実装時の検証結果として保持する。今回、新たなAPI収集やテストの再実行は行っていない。

コード実装タグ：`code-v1.3.0-rc1-guided-screening`（`7d8f957`）。運用確認・文書更新を含むリリースタグ：`release-v1.3.0-rc1-guided-screening`。既存タグは移動しない。

## Code `1.2.0-rc1-universe-ab` - 2026-09-30

- 直前のrc2を本体・依存モジュール・復元手順とともにアーカイブ化。復元用ブランチ・注釈付きタグをGitHubへプッシュしてから開発を開始。
- A「割安・財務良好・成長」とB「高成長・信用売残」を別ロジック `JQ-UNIVERSE-AB-1.0-rc1` で追加。上昇継続を含め、各枠の採用・保留・除外理由を保存。
- 成長3条件、品質、評価水準、Bの信用売残と日足持続性を、明示した設定可能なRC初期値で判定。配点の欠測再配分なし。資金配分・数量・注文・外部Botの変更なし。
- 旧FE・推奨点・候補可否・旧順位を比較用に維持。新A/B CSV・根拠レポート・版/設定/入力/モジュールhashを完了履歴に保存。
- 信用買残対出来高と5/20営業日等の株数差分を追加。信用の未来情報、価格日後の信用、古い価格、履歴不足、株数比較不能は候補判定へ流さない。
- メニュー2でA・B分析、12で信用snapshotを明示選択した分析に対応。信用選択で通常snapshotの締切を延長せず、失敗時に古い成功値へ戻さない。通常収集・価格差分更新の仕様は維持。

詳細：[A・B初期実装仕様](docs/JQuants_Universe_AB_Implementation.md)。投資成績の検証・閾値最適化は未実施。

## Code `1.1.0-rc2-margin-daily` - 2026-09-30

- 信用残収集の準備から保存まで、30秒間隔のハートビートを表示。対象期間・全体完了数・未処理数・今回試行／失敗数・処理中銘柄・経過時間を表示し、銘柄処理の最初・20件ごと・最後にも進捗を出す。
- 信用診断Markdownに、取得済みの信用買残と信用売残を併記。買残・売残それぞれの5/20営業日変化と未計算理由を別表で表示。
- 信用診断CSVでは買残列を売残列の隣へ配置。取得項目、計算式、採点、新規買い可否、価格更新はrc1から変更なし。
- rc1で収集した信用snapshotを通信なしで再分析可能。収集中のプロセスは継続し、終了後の再起動で表示変更が有効になる。
- 主対象6〜12か月、補助1〜3年のスイング投資を、ファンダメンタル・需給・テクニカルで検討する計画を操作文書に記録。200日線上買い・50日線下決済は現行実装に存在せず、戦略実装・順位変更は行っていない。

## Code `1.1.0-rc1-margin-daily` - 2026-09-30

スクリプト内のコード版（下記の既存リリース番号とは別の識別子）。開発ブランチ：`feat/jquants-margin-daily-20260930`。

- 2026-09-28以降の信用残取得停止を、週次・日次の検証アダプタに置換。
- `margin_refresh` / `margin_analyze` を追加。価格基準日を保持し、信用残の取得履歴と診断出力を独立保存。
- 版別の初回観測、訂正履歴、欠測理由、信用倍率、信用売残、1/5/20営業日変化、週次から日次への橋渡しを診断。株数変更を確認できない期間の変化は空欄。
- 採点・新規買い可否・同点順位・`update_daily` は従来どおり。金額は原値で保存し、単位は未確認と表示。
- 旧版をアーカイブ化し、復元用ブランチ・タグを保持。旧APIを参照して失敗していたテストを現行APIへ移植し、オフラインで境界条件と採点不変性を検証。
- ランナーの存在しない定数参照による起動失敗を修正し、新フェーズと終了コードの受け渡しに対応。

詳細：[実装・運用手順](docs/JQuants_Margin_Daily_Implementation.md)。この開発版での全銘柄実配信による運用監査は未実施。

## [1.9.0-rc1] - 2026-09-11

### J-Quants Standard ロジック正本の交代（`JQ-STD-CORRECTED-1.0-rc1`）

- **新正本**: `docs/JQuants_Standard_Screening_Logic_Master.md` をスクリーニングロジックの正本とする。
- **旧正本**: `docs/スクリーニング仕様マニュアル.md` を `docs/archive/スクリーニング仕様マニュアル_pre-jq-std-1.0-rc1.md` へ退避。旧パスは案内のみ残す。
- **実装**: `JQuamtsScreeningBot.py` を Standard プラン（追加アドオンなし）向けに再構成。`LOGIC_VERSION=JQ-STD-CORRECTED-1.0-rc1`。
- 財務品質は summary の7項目で評価し、契約名だけの減点を廃止。金融4業種は一般事業会社モデルから分離。上昇余地・持続性は診断列として扱う。
- 不一致がある場合は新正本を実装対象とし、差分はコードか正本のどちらを改訂したかを記録する。

タグ: `v1.9.0-jq-std-corrected-rc1`

## [1.6.0] - 2026-04-28

### JQuamtsScreeningBot（MA200局面・candidate_lane・データレビュー）

- **200日線局面分類**（`evaluate_ma200_entry_state`）：reclaim / basing / extended / downtrend 等。`recent_60d_low_update`（直近N日での60日底更新）をレーン判定に利用。
- **`fundamental_edge_score`**（0–100）と **`compute_entry_score`** による生エントリー得点を分離。表示用 **`entry_score`** は **`cap_entry_score`** でレーン別上限（`LANE_ENTRY_CAP` / `LANE_CAP_*` 環境変数）。
- **`assign_entry_candidate_lane`**：`ma200_reclaim_core`、`bottom_reversal_core`、`weak_reclaim_watch`、`watch_fundamental_core`、`extended_above_ma200`、`data_review` / `data_review_light`、`cyclical_value_trap` 等。reclaim/core は Piotroski（生>3、調整≥6、カバレッジ≥0.6）、PEG警告、営業利益安定を要件化。bottom はファンダ≥75・basing・調整≥6.5・21日リターン正・60日底未更新など。
- **`compute_data_review_meta`**：`data_review_reason` / `data_review_level`（light/medium/severe）。フラットCSV・投資助言MD・トップMDに出力。
- **営業利益急落判定**：`OP_INCOME_DROP_FLOOR` デフォルト **0.6**（環境変数で上書き可）。レポート必須フィルタに明示。
- **セクター**：`Sector33Name` 優先、`normalize_sector` / `SECTOR_MEDIANS` 拡張で「その他」依存を低減。
- **推奨並び**：`_build_ranked` で **`rec_priority`** / **`rec_secondary`**（watch はファンダ優先）。`top_recommended_*.csv` と助言レポートで利用。MD表は `legacy_total` / `fundamental_edge` / `entry_timing_score` 表記と注記を追加。
- **ドキュメント**：`docs/スクリーニング仕様マニュアル.md` §7 に本仕様を記載。

タグ: `v1.6.0`

## [1.5.2] - 2026-05-01

### J-Quants V2 stock collection stabilization and collect smoke verification

（ETF/ETN/REIT/fund-like の分離・`instrument_type` 出力は [1.5.1] の instrument split に含む。本リリースは収集パイプラインと検証スナップショットにフォーカス。）

- 内部4桁コードの **正規化**（マスタ照合・曖昧コードの除外）を強化し、collect / pending / skiplist 周りの取りこぼしを低減。
- **force-refresh** によるキャッシュバイパス収集パスを追加し、検証用途で先頭 N 件のみ再取得可能に。
- **pending / skiplist** の無効・古いコードの衛生化。
- **transient / 認可系エラー** を永続 skiplist に載せない（再試行可能な失敗と永久欠損を分離）。
- V2 **summary-only** における **CFO / 営業キャッシュフロー** の別名・legacy 注入・監査を改善し、**`NetCashProvidedByUsedInOperatingActivities` の偽陽性 WARNING** を抑制。
- **検証（20 銘柄・force-refresh）**: `tried=20`, `success=20`, `transient_error=0`, exit 0。`NetCash…` を含む WARNING 0 件。
- **オフライン analyze**: `instrument_type=stock` のみ・ETF/ETN/REIT/投信系のランキング混入なしを確認（件数は当該マスタに依存）。
- **制限**: V2 summary-only のままでは Piotroski カバレッジは `fins/full` 系に比べ低め。全面な財務項目には fins/details（プラン依存）が必要。
- **100 件 / 800 件の網羅検証は未実施**。1379 / 1419 など一部銘柄で主要キー欠損 WARNING が残るが本タグのブロッカーではない。ETF 専用スコアは未実装（AUM・信託報酬・NAV 乖離等の外部データ想定）。

### J-Quants V2 instrument split and collect smoke verification (EN)

（ETF/ETN/REIT/fund-like の分離と `instrument_type` の詳細は上記 [1.5.1] の *instrument split* を参照。以下は本スナップショットの英語要約。）

- Added robust internal 4-digit code canonicalization for J-Quants V2 code handling.
- Separated ETF/ETN/REIT/fund-like instruments from individual-stock financial screening (details: [1.5.1]).
- Ensured ETF-like instruments do not flow into stock financial collection or stock ranking.
- Added force-refresh collect path for controlled verification.
- Sanitized pending / skiplist handling against stale or invalid codes.
- Prevented transient errors from being persisted into permanent skiplist.
- Improved V2 summary-only CFO / operating cash flow alias handling.
- Reduced false `NetCashProvidedByUsedInOperatingActivities` warnings in summary-only mode.
- Verified collect smoke test with 20 ordinary stocks: tried=20, success=20, transient=0.
- Verified offline analysis output with stock-only universe and no ETF/ETN/REIT/fund-like ranking contamination.
- Remaining limitation: V2 summary-only mode still has lower Piotroski coverage; fins/details access is required for full financial coverage.

タグ: `v1.5.2-jquants-v2-stock-collect-smoke`

## [1.5.3] - 2026-05-06

### J-Quants V2 data quality gates

- Added critical financial missing-field gates for V2 summary-only screening.
- Prevented stocks with critical missing financial fields from entering core candidate outputs.
- Added Piotroski coverage threshold for core eligibility.
- Added summary-only grade caps and `grade_capped_reason`.
- Routed critical missing cases to `data_review` outputs and low-coverage summary-only cases to `data_review_light`.
- Reduced noisy per-symbol summary-only expected-missing logs and added batch-level V2 financial audit summaries.
- Added `--max-batches` and `--once` to prevent unintended continuous collection loops.

タグ: `v1.5.3-jquants-v2-data-quality-gates`

## [1.5.1] - 2026-04-28

### JQuamtsScreeningBot（収集フィルタ・マスタ正規化・CF 別名）

- Normalized V2 `equities/master` using `CoName`, `CoNameEn`, `S33Nm`, `Mkt`, `MktNm` (fixes empty `CompanyName` in cached lists).
- Strengthened `filter_collectable_equities_df`: ETF segment (`Mkt=0109`), keyword exclusions, empty-name exclusion for batch flows, JP code-band fallbacks (`1300–1399`, `1450–1499`, `1550–1699`) when not prime-listed; single `--phase single` bypasses this filter.
- One-line INFO log with removal counts; new daily cache file `sector_stock_list_v2norm_{date}.csv`.
- Map V2 summary `CFO` into `NetCashProvidedByUsedInOperatingActivities` and `CashFlowsFromOperatingActivities` in aliases and legacy conversion.
- Default collect batch size via `JQ_DEFAULT_BUDGET` (unset → 800) for CLI and menus.
- Resolve `api.ini` beside the script directory; read `[DEFAULT] API_KEY` without relying on `has_section("DEFAULT")`.

タグ（収集フィルタ初版）: `v1.5.1-jquants-v2-collect-filter`

### J-Quants V2 instrument split snapshot

- Added `instrument_type` classification for stock / etf / etn / reit / fund / fund_like / unknown.
- Separated ETF/ETN/REIT/fund_like instruments from individual-stock financial screening.
- Preserved ETF-like instruments in an unscored ETF candidate lane (`output/reports/etf_candidates_unscored.csv`, gitignored) for future ETF-specific screening.
- Ensured Mkt/MktNm-based stock classification (`0105`, `0111`–`0113`, and MktNm hints) takes precedence over fallback code-band filtering, preventing false exclusion of ordinary stocks (e.g. 2002 band).
- Added/propagated `instrument_type` to analysis and flattened CSV output.
- Reduced noisy per-symbol legacy-statement warnings by aggregating missing financial statements for stocks.
- Improved CFO alias handling for V2 summary-only financial conversion.
- ETF scoring remains out of scope; future ETF scoring should use AUM, expense ratio, NAV deviation, liquidity, and trend/pullback metrics (and external data where J-Quants does not provide fields).

タグ（instrument split）: `v1.5.1-jquants-v2-instrument-split`

## [1.5.0] - 2026-04-28

### JQuamtsScreeningBot（J-Quants API V2 / summary-only 互換）

- Migrated J-Quants integration to API V2 using x-api-key authentication.
- Added V2 cache separation under `.jquants_cache_v2`.
- Added pagination support for V2 endpoints.
- Added V2 price normalization for equities/bars/daily.
- Added V2 summary-only compatible financial conversion.
- Added `financial_data_mode` / `fins_details_*` diagnostics.
- Added handling for fins/details 403 by disabling repeated detail requests in the same session.
- Added `api.ini.example` (committed template). Copy to local-only `api.ini` for `[DEFAULT] API_KEY`; `api.ini` stays gitignored.

## [1.4.0] - 2026-04-14

### JQuamtsScreeningBot（スクリーニング安定化）

- **EPS 成長率**: 当期・前期で**別々の株式数**を用いて定義。前期株数欠損時は計算しない。
- **バリュエーション**: PS / PER / PEG 入力の truthy 判定をやめ、`is not None` / `> 0` など明示化。
- **Piotroski**: 欠損を 0 とみなさない三値論理（True / False / None）とカバレッジメタデータ。
- **年次以外の決算系列**: `sales_cagr` と営業利益安定は**非計算**（annual 以外では混在回避）。
- **安全性 / 投機性**: `eps_growth_rate` を `calculate_safety_score_v3` / `detect_speculative_manipulation_v2` に接続。
- **CLI**: Windows cp932 等でも `--phase analyze` が落ちないよう `_cli_print` で表示を安全化。
- **レート制限**: `AuthSession.request` は `super().request` が返るたび `mark()`（認証 POST は limiter 外と明記）。
- **診断**: `valuation_input_complete` に前期株数条件、`eps_growth_input_complete` を追加。`growth_proxy_detached_from_scoring` は EPS が safety/spec に接続されたため **False** に更新。

タグ: `v1.4.0-jquants-screening-stability`
