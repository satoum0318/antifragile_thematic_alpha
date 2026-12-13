# Antifragile Thematic Alpha

J-Quants API V2 Standard のデータから、日本株の登録候補を **A（割安成長）** と **B（高成長・信用売残）** に分けて比較します。候補の選定とレポート作成までを行い、発注・決済は行いません。

| コード | 登録候補の判定 | 基礎データと旧方式比較 |
|---|---|---|
| `1.8.0` | `JQ-UNIVERSE-AB-2.3` | `JQ-STD-CORRECTED-1.4` |

[操作と仕様の索引](docs/スクリーニング仕様マニュアル.md) · [A・Bの条件と配点](docs/JQuants_Universe_AB_Implementation.md) · [バックテスト](docs/JQuants_Backtest_IC.md) · [変更履歴](CHANGELOG.md)

## 普段の操作

設定済みの環境では、プロジェクト直下で次のコマンドを実行します。

```powershell
python runner.py
```

**通常メニューで「1」を選ぶと、データ更新から採点・レポート保存まで一括で実行します。** 中断した場合も「1」で再開できます。初回収集や履歴の補完には時間がかかります。処理段階と進捗が約30秒ごとに表示されます。

| 選択 | 操作 | API通信 |
|---|---|---|
| 1 | 価格・財務・決算予定・信用残・機関空売りを更新し、A・B候補を表示 | あり |
| 2 | 保存済みのA・Bレポートを再表示 | なし |
| 3 | 銘柄コードを入力して保存済みの判定と理由を確認 | なし |
| 4 | 収集状況と前回の更新状態を確認 | なし |
| 5 | 収集・再分析・信用診断などの詳細メニューを開く | 操作により異なる |
| q | 終了 | なし |

### 参考価値と選定の偏りを確認する（v1.8.0）

通常の更新で、配当割引・残余利益・DCFの参考値と選定の監査表を保存します。無配でも残余利益やDCFを試算できます。金融業は別表で評価します。新しい価格試算は順位に使いません。Aの採点には3期の簡易FCFの中央値を使い、PBR・FCF・下落耐性の欠測時は他の項目に配点を移しません。

```powershell
# 保存済みの全銘柄を評価し、選定の偏りを確認（API通信なし）
python runner.py --phase valuation

# 銘柄別の前提と価格を確認（1234は対象コードに変更）
python runner.py --phase valuation --code 1234
```

`output_standard/valuation/<診断ID>/` の `valuation.md` で候補の試算、`screening_audit.md` で配当・業種・規模別の分布を確認できます。保存済みの順位は維持します。新しい採点を適用するには通常の更新か `--phase analyze` を使用してください。[計算方法・個別設定・検証結果](docs/JQuants_Valuation_Audit.md)

### 逆DCFで株価に見合う成長率を調べる（v1.7.0）

通常の更新でA・B・B参考のレポートに逆DCFが加わります。**要求成長率**は、基準日の時価総額を説明するために必要な年平均キャッシュフロー成長率です。既定では直近3期の簡易FCFの中央値、5年間、株主資本コスト8%、永続成長率1%で試算します。順位や採点には影響しません。

過去の保存結果にも、通信や再採点をせずに適用できます。

```powershell
python runner.py --phase reverse-dcf
python runner.py --phase reverse-dcf --code 1234
```

出力先は `output_standard/reverse_dcf/<診断ID>/` です。全銘柄の明細は `reverse_dcf.csv`、候補や指定銘柄の見方は `reverse_dcf.md` にあります。予測成長率を指定した場合だけ、要求成長率との差や参考株価を試算します。[計算方法・限界・銘柄別設定](docs/JQuants_Reverse_DCF.md)も確認してください。

### v1.6.1 以前からの移行

起動中の旧版は `q` で終了し、再起動後に「1」を選びます。以前のキャッシュやレポートは残してください。「2」は保存当時のレポートを表示するため、新しいルールでの再採点は行いません。

- 機関空売りは価格基準日の90暦日前から基準日まで、営業日ごとに履歴を確認します。取得範囲を証明できない旧キャッシュは、公表日ごとに対象銘柄をまとめて再取得します。
- **「機関空売りの履歴未確認」** が出た銘柄では、機関空売りによるAの保留とBの加点を停止します。空売りゼロとは判断できません。未確認日は確認期間内なら次回の更新で再試行します。
- B需給点の既定配点は、信用売残の出来高比4.5点、変化率4点、機関空売りの加点1.5点です。下落警戒時も基礎点の重みを維持します。優待クロスが疑われるときは、制度信用の売残株数・出来高比・変化率を使用します。
- レポートの「採点用予想成長率」で、純利益・営業利益・特別利益補正のどれを採用したかを確認できます。会社公表値と採点値が異なる場合はここを参照してください。

## セットアップ

Python 3.10以上を使用します。データを新規取得するには J-Quants のAPIキーが必要です。以下の例はプロジェクト直下で実行します。

```powershell
python -m pip install pandas numpy requests
python JQuamtsScreeningBot.py --version
```

初回は [api.ini.example](api.ini.example) を `api.ini` にコピーし、`[DEFAULT]` の `API_KEY` に自分のキーを設定します。既に設定ファイルがある場合は上書きしないでください。

```powershell
if (-not (Test-Path -LiteralPath .\api.ini)) {
    Copy-Item -LiteralPath .\api.ini.example -Destination .\api.ini
}
```

環境変数 `JQUANTS_API_KEY`、`JQ_API_KEY`、`api.ini` の順に参照します。保存結果の表示やオフライン分析は認証情報を読みません。APIキー・キャッシュ・生成したレポートはGitの管理対象外です。

## 結果を読む

最初に**価格基準日・情報締切・実行ID・入力状態**を確認します。通常メニューの「1」はレポートを保存し、同じ内容をターミナルに表示します。正式適格が0件でも候補を追加して件数を埋めることはありません。

| 区分 | 選び方 |
|---|---|
| A | 財務品質・成長・割安性・下落耐性・価格局面を評価 |
| B | 財務品質・高成長・評価負担に加え、日足の持続性と信用売残の積み上がりを確認 |
| B参考 | 正式Bとは別枠。財務品質・成長・評価額の合計（既定70点満点）で最大2件を表示。信用や価格の未達理由を併記 |

正式Bの売残変化は有効な20営業日の変化率を優先し、未計算なら5営業日を使います。同日に繰り返し更新しても営業日数は増えません。AとBは独立に判定し、同じ銘柄が両方に入ることがあります。登録候補点は期待リターンを表しません。

### 出力ファイル

既定の `output_standard/latest_run.json` で直近の公開済み実行IDを確認できます。実行ごとのファイルは `output_standard/history/<実行ID>/` に保存されます。`--output-dir` を指定した場合はその配下です。

| 確認する内容 | ファイル |
|---|---|
| 順位、採点根拠、懸念点、信用需給 | `report_registration_top10.md` |
| 逆DCFの前提、要求成長率、感応度、未評価理由 | `reverse_dcf.csv`（有効時） |
| 参考価値と計算根拠、金融業の別表 | `valuation.md`、`valuation.csv`、`financial_valuations.csv` |
| 配当・規模・業種別の条件通過状況、情報締切、欠測 | `screening_audit.md`、`screening_audit.json` |
| 正式適格の全件と上位（既定10件） | `registration_candidates_a.csv`、`top_registration_a.csv` と各B版 |
| B参考の全件と表示分 | `registration_reference_b.csv`、`top_registration_reference_b.csv` |
| 保留・入力不足・市場による対象外 | `registration_review.csv`、`screening_unavailable.csv`、`scope_excluded.csv` |
| 全銘柄の判定、バックテストの入力 | `screening_offline.csv`、`screening_results.json` |
| 入力ID、時点、版、実効設定、空売りの確認件数 | `run_manifest.json` |
| 枠別の件数と理由 | `filter_summary.json` |

### うまく更新できないとき

| 症状 | 確認と対応 |
|---|---|
| 更新に失敗した、途中で止めた | 「4」で状態を確認し、「1」で再開します。「2」に表示される前回分の基準日を必ず確認します。 |
| `partial_universe` | 一部の銘柄や入力が未確認です。レポートの対象件数と `screening_unavailable.csv` を確認します。 |
| `diagnostic_only` | 入力全体の確認が必要です。`run_manifest.json` の `global_issues` を参照します。 |
| `WinError 5/32/33` | 保存時の一時的な拒否には自動再試行します。続く場合はファイルのロックや書き込み権限を確認し、キャッシュを残したまま再開します。 |

新しい開示と決算予定は日付指定で毎回確認し、履歴全体の再取得は銘柄別に20〜30日に分散します。「財務確認日時」と「財務全履歴の最終取得日時」は異なります。

### 下落相場（`risk_off`）防御・機関空売り警告ルール

| 対象 | 条件（既定値） | 動作 |
|---|---|---|
| 市場レジーム | `TOPIX < MA200`（`d200 <= -3%` または `slope25 < -1%`）、`d200 < +2%` かつ `slope25 <= -2.5%`、または `TOPIX < MA50` かつ急落初動（`slope25 <= -3%` / 21日 `-6%` 以下） | `risk_off` を維持・早期検知（MA200境界での1日反発チャタリング防止） |
| 会社予想の特別利益歪み | `FNP/FOP > 1.15` かつ（予想純利益成長 − 予想営業利益成長 `> 30pt` または 実績PER / 予想PER `> 1.5`） | 評価PERを実績/保守PERへ、成長率を本業予想OPへ自動補正し警告表示 |
| 機関空売り（A枠） | 機関空売り観測合計 `>= 3%`（常時） / `>= 5%`（`risk_off` 時） | 3%以上で警告、5%以上（`risk_off` 時）は保留 |
| 機関空売り（B枠） | `risk_off` 時 | 機関空売りの加点を停止し、観測合計3%以上で警告 |
| 外部Bot整合（A・B共通） | `risk_off` 時の `sma50_exit_2d == True`（2営業日連続SMA50割れ） | 自動保留（通常時は警告） |
| バリュエーション・ボラ（`risk_off` 時） | A枠：PER `> 20`・業種比PS `> 2.5`・ATR `> 5.5%`・年率ボラ `> 65%`／B枠：PER `> 40`・MA200乖離 `> 15%`・ATR `> 5.5%`・年率ボラ `> 65%` | 自動保留（A枠の負FCFは警告表示） |

## コマンドライン

通常メニューを使わず実行する場合も、既定の一括更新は `--phase screen` です。保存済みデータを別の条件で分析する場合は、通常の出力と区別できるよう `--output-dir` を指定できます。

```powershell
# API通信あり
python JQuamtsScreeningBot.py --phase screen

# 保存済みデータの確認（通信なし）
python JQuamtsScreeningBot.py --phase status
python JQuamtsScreeningBot.py --phase show-report
python JQuamtsScreeningBot.py --phase single --code 1234

# 最新の信用取得試行を明示して別の出力先へ再分析（通信なし）
python JQuamtsScreeningBot.py --phase analyze --margin-snapshot-id latest --top 10 --output-dir output/reanalysis
```

`analyze` で `--margin-snapshot-id` を省略すると通常スナップショット内の信用残を使います。過去の入力を再現する際は `run_manifest.json` に記録された `snapshot_id` と、明示指定されていた `registration_margin_snapshot_id` を使用し、コード版と設定も合わせます。

| 詳細操作（`--phase`） | API通信 | 目的 |
|---|---|---|
| `collect`、`collect_all`、`update` | あり | 収集単位を指定した実行、全件収集、日付更新 |
| `margin_refresh`、`margin_analyze` | 前者のみ | 信用残のみの更新と保存済み信用残の診断 |
| `fields-audit`、`cache-audit` | 前者のみ | 新規収集を含む項目監査と保存データの監査 |
| `cache-gc` | なし | 未参照オブジェクトの確認。`--apply-gc` を追加すると削除を実行 |

## バックテストと動作確認

[バックテスト手順](docs/JQuants_Backtest_IC.md)では、過去の候補と後日の価格を組み合わせて、正式A・Bの固定期間リターン、TOPIX超過リターン、スコアの順位相関を確認できます。既定期間は21・63・126・252営業日です。評価期間が満了していない場合は未評価になります。

以下は実装を検証するオフラインテストです。テストでは実APIへのHTTPリクエストを禁止しています。

```powershell
python -m pip install pytest
python -B -m pytest -q -p no:cacheprovider tests
```

## 関連資料

- [スクリーニング仕様マニュアルとファイルの索引](docs/スクリーニング仕様マニュアル.md)
- [信用残の操作・入力の扱い](docs/JQuants_Margin_Daily_Implementation.md)
- [基礎データと旧方式比較](docs/JQuants_Standard_Screening_Logic_Master.md)
- [Giteaへの保存・照合・過去の公開記録](docs/Gitea.md)
- [変更履歴](CHANGELOG.md) · [v1.5.0 監査・改善レポート](docs/Screening_Audit_and_Upgrade_Report_v1.5.0.html)

## ライセンス

このプロジェクトは個人利用を目的としています。
