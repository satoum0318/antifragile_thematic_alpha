# 保存したA・B候補のバックテストと順位相関

[`backtest_ic.py`](../backtest_ic.py) は、過去に保存した銘柄のスコア・適格判定と、その後の終値をオフラインで照合します。API通信や再採点は行いません。**過去のスクリーニング結果と、評価期間の終わりまで価格が入った後日のスナップショット**を用意してください。

## 1. 入力を選ぶ

[セットアップ](../README.md#セットアップ)後、プロジェクト直下で PowerShell を開きます。既定の保存先から、A・Bの実行履歴を古い順に並べ、最新の通常スナップショットのIDと価格基準日を確認します。

```powershell
$runs = @(Get-ChildItem '.\output_standard\history\r_*\run_manifest.json' -File |
    ForEach-Object { Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json } |
    Where-Object { $_.registration_logic_version -and $_.run_status -in 'complete','partial_universe' } |
    Sort-Object generated_at)
$runs | Format-Table run_id, price_asof_date, next_trade_date, registration_logic_version

$cache = '.\.jquants_cache_v2_standard'
$priceId = (Get-Content "$cache\latest_snapshot.json" -Raw -Encoding UTF8 | ConvertFrom-Json).snapshot_id
Get-Content "$cache\snapshots\$priceId.json" -Raw -Encoding UTF8 | ConvertFrom-Json |
    Select-Object snapshot_id, price_asof_date
```

一覧の先頭が `$runs[0]` です。後日価格の `price_asof_date` が評価期間末以降になる回を選びます。過去の検証を再現するには、当時の `run_meta.json` にある `price_snapshot_id` を `$priceId` に設定します。`run_manifest.json` は元のCSVと同じフォルダーに残してください。

## 2. まず1回分を集計する

同じ PowerShell で、先頭の実行から5・21営業日後を調べます。行を変えるには `[0]` の数字を変更します。

```powershell
$first = ".\output_standard\history\$($runs[0].run_id)\screening_offline.csv"
python -B .\backtest_ic.py --master $first --cache-dir $cache --price-snapshot-id $priceId --horizons "5,21" --outdir .\output\backtest\single
Import-Csv .\output\backtest\single\lane_stats_per_snapshot.csv |
    Format-Table lane, horizon_col, target_count, evaluated_count, missing_count, mean_return
```

**複数回をまとめる**には `--master` を繰り返します。次は先頭の回と、それより後の `next_trade_date` がある回を選ぶ例です。採点条件をそろえるときは `registration_logic_version` も確認してください。

```powershell
$later = $runs | Where-Object { $_.next_trade_date -gt $runs[0].next_trade_date } | Select-Object -First 1
if ($null -eq $later) { throw '次の取引日が異なる履歴が必要です' }
$second = ".\output_standard\history\$($later.run_id)\screening_offline.csv"
python -B .\backtest_ic.py --master $first --master $second --cache-dir $cache --price-snapshot-id $priceId --horizons "5,21" --dedup-days 28 --outdir .\output\backtest\multi
```

`--horizons` の既定値は21・63・126・252営業日です。`--outdir` の既定値は `output/backtest/` です。**同じ出力先で再実行すると、集計が空の場合もファイルを上書きします。**

## 3. 件数を確認してから結果を読む

| ファイル | 確認する内容 |
|---|---|
| `lane_stats_per_snapshot.csv` | 実行・枠・期間ごとの対象数、評価可能数、欠測数。A・Bの正式適格を別々に集計し、両方に適格な銘柄は両枠に含めます。 |
| `per_stock_returns.csv` | `run_id`・銘柄ごとの開始日、期間リターン、TOPIX超過リターン、欠測理由。リターンは小数表記です。 |
| `lane_stats.csv` | 件数は合計。平均リターン・中央値・勝率はそれぞれ各回の値を単純平均します。勝率はリターンが正の割合です。 |
| `lane_stats_dedup.csv` | 同じ枠・銘柄について、最後に採用した価格基準日から28暦日未満の再登場を除外します。`--dedup-days 0` でこの集計を無効化できます。他の表には影響しません。 |
| `ic_per_snapshot.csv` / `ic_summary.csv` | 各枠の適格銘柄について、スコアとリターンのスピアマン順位相関（IC）を実行別に計算し、有効な回を集約します。5組未満、または片方の値がすべて同じならICは空欄です。 |
| `ic_universe_summary.csv` | 適格外も含め、スコアとリターンがそろう全銘柄で計算した各回のICを集約します。 |
| `quintile_stats.csv` | 全実行を合わせた低得点群（1）から高得点群（5）までの比較。期間ごとに有効10件以上かつスコア5種類以上が必要です。 |
| `run_meta.json` | 入力CSVのパス、価格スナップショットのID・ハッシュ、評価期間と計算基準。 |

### 開始日と欠測の見方

価格基準日より後で、情報締切とレポート生成の両方を過ぎてから寄り付く最初の営業日を選び、その終値を起点にします。判定は日本時間の午前9時です。5営業日後の評価には起点を含めて6営業日分の終値が必要です。株式分割を調整し、配当や売買コストは含めません。

`missing_count` が多ければ、明細の `fwd_ret_5d_missing_reason` などを確認します。`horizon_not_reached` は末日までの価格が未収録です。`entry_session_unavailable` は開始営業日を確認できません。`price_history_missing` は銘柄の価格履歴がなく、`entry_close_missing` は開始日の行がありません。期間内の終値や調整係数が欠ける場合も未評価です。TOPIXの両端の値がそろわない場合、銘柄単独のリターンは残ります。

明細のMAE・MFEは起点翌日から期間末までの終値リターンの最小・最大です。`bot_sma50_exit_ret_5d` などは、起点翌日以降に終値が50日移動平均を2営業日連続で下回れば2日目の終値で退出する近似です。履歴不足などで条件を確認できなければ期間末の終値を使います。

**v1.6.1 の変更点**　評価期間後の欠測がMAE・MFE・SMA50退出・TOPIX超過に影響しなくなりました。有効な開始営業日が記録されていても価格カレンダーにない場合は未評価とします。同じCSV内で同一銘柄の評価入力が一致する重複行は1件にまとめ、異なる場合は該当コードを示して停止します。
