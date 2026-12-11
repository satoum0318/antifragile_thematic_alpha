# Antifragile Thematic Alpha

J-Quants APIを使用した投資銘柄スクリーニングシステム

コード版 `1.6.0`。通常メニューの「1」でデータ更新からA・B候補の出力まで実行します。
登録候補ロジックは `JQ-UNIVERSE-AB-2.1`。基礎データ計算と旧方式比較は `JQ-STD-CORRECTED-1.3` で識別します。
[v1.5.0 監査・改善レポート（HTML）](docs/Screening_Audit_and_Upgrade_Report_v1.5.0.html) /
[A・Bの条件・初期値・操作](docs/JQuants_Universe_AB_Implementation.md) /
[A・B導入前のrc2版へ復元](archive/jquants-1.1.0-rc2-before-ab-20260930/README.md) /
[信用残の操作・実装範囲](docs/JQuants_Margin_Daily_Implementation.md) /
[採用計画の原文](doc/archive/JQuants_Margin_Daily_Migration_Plan.md) /
[旧版への復元](archive/jquants-1.0.3-rc1-cli3-all-20260930/README.md)。

## 概要

このプロジェクトは、J-Quants APIから取得した株式データを分析し、投資判断に役立つスクリーニングとランキングを提供します。

## 主な機能

- **データ収集**: レート制限を守り、チェックポイント保存と再開に対応
- **一括実行**: 初回収集、新規銘柄の補充、価格・財務の日付更新、30日を目安とした履歴再取得、信用残更新、時点確認、採点を順に実行
- **信用残の診断**: 買残・売残・変化を時点監査。B候補では有効な売残の積み上がりを確認
- **凍結キャッシュ**: 取得したデータをローカルに保存し、オフライン分析を可能に
- **投資分析**: Standard財務品質7項目（原著Piotroski F-Scoreとは別）、バリュエーション指標、安全性参考点などを計算
- **登録候補スクリーニング**: 成長根拠を確認し、上昇継続・条件待ちを含めてA・B別に比較。資金配分と銘柄登録は本人が管理
- **旧方式比較**: 従来のFE・新規候補条件・旧Topを保持。注文・決済・外部売買Botの変更なし

## セットアップ

### 必要な環境

- Python 3.10以上
- J-Quants APIアカウント

### インストール

```bash
pip install pandas numpy requests
```

### 設定

`api.ini`ファイルを作成し、J-Quants APIの認証情報を設定してください：

```ini
[DEFAULT]
API_KEY=your_v2_api_key
```

環境変数 `JQUANTS_API_KEY` または `JQ_API_KEY` でも指定できます。オフライン分析では認証情報を読みません。

## 使用方法

### 基本的な実行

```bash
# インタラクティブモード
python JQuamtsScreeningBot.py

# または、ランナーを使用
python runner.py
```

普段は **起動 →「1：最新データに更新してスクリーニング」→ 完了を待つ → A・B上位候補を確認** だけです。
毎日でも数日空いても同じ操作です。途中で中断した場合も同じ「1」で再開します。初回や履歴の定期再取得では時間がかかります。処理段階と30秒ごとのハートビートで稼働を確認できます。

Windowsで再開情報などの保存時に一時的なアクセス拒否（`WinError 5/32/33`）が起きた場合は、短い待機を挟んで自動再試行します。拒否が続く場合は更新を停止し、前回の保存済みファイルを保持します。この修正を反映するには、起動中のメニューを `q` で終了してプログラムを再起動し、「1」を選んでください。キャッシュを削除せず、保存済みの再開情報と取得済みデータを利用できます。

| 通常メニュー | 用途 |
|---|---|
| 1 | 最新データの取得からA・Bランキング作成まで一括実行（API通信あり） |
| 2 | 保存済みの前回ランキングを表示（通信なし） |
| 3 | 保存済みの単銘柄結果を表示（通信なし） |
| 4 | 更新状況・未評価の理由を確認（通信なし） |
| 5 | 詳細操作。旧メニュー1〜12はここへ移動 |

「財務確認日時」と「財務全履歴の最終取得日時」は別です。新しい決算・予想・決算予定は実行ごとの日付更新で取得し、過去の訂正は全履歴の定期再取得で確認します。30日はこのBotの運用設定であり、JPXの公表頻度ではありません。

実行時点で提供されているデータを使います。前営業日分を確認する翌朝が目安です。取得完了は利益や候補10件を保証しません。更新失敗時は前回の結果を残し、今回の最新結果として表示しません。個別の不足がある部分結果は件数と理由を明示します。

### 結果の表示とMarkdown保存

通常メニュー「1」で作成したA・Bレポートは、**Markdownファイルへ保存し、同じ内容をターミナルにも表示**します。保存のために別のメニューを選ぶ必要はありません。既定の保存先は次のとおりです。

```text
output_standard/
  latest_run.json                 最新の公開済み結果の参照先
  history/
    <実行ID>/
      report_registration_top10.md A・B候補、採用根拠、懸念点、信用需給
```

`--output-dir` を指定している場合は、その出力先の `history/<実行ID>/` に保存します。実行ごとに別のフォルダーを作るため、過去のレポートも残ります。Markdownファイルはエディターで開けます。VS Codeでは開いた後に `Ctrl+Shift+V` でプレビューできます。

完了後は「2」で保存済みレポートを再表示し、詳しく見たい銘柄は「3」で銘柄コードを入力します。選ぶ銘柄はご自身で判断して別の売買Botへ登録し、確認が終わったら `q` で終了してください。次回、最新情報で選び直すときは再び「1」です。

Bには、人が最終判断するための **参考候補を最大2件** 表示します。財務・成長・流動性・評価額を確認できた銘柄から、財務品質・成長・評価額の合計点（既定70点満点）で選び、信用売残の基準未達や履歴不足、株価の弱さ・過熱を併記します。正式なB適格件数・順位とは別欄です。参考候補の全件は `registration_reference_b.csv`、表示する最大2件は `top_registration_reference_b.csv` に保存します。財務不備や重大リスク等が残る銘柄で件数を埋めることはありません。

Bの正式な適格判定では、有効な20営業日の売残変化を優先し、未計算なら5営業日の変化を使います。日次信用残の開始直後は履歴が足りず、正式適格0件のまま参考候補だけが表示される場合があります。同日の「1」の繰り返しでは履歴の日数は増えません。変更を反映するには起動中のプログラムを終了・再起動してください。次回の「1」で新しい形式のレポートが保存され、「2」で再表示できます。過去の保存済みレポートは作成時の内容を保持します。

1.4.0-rc2では、非連結企業の会社予想、取得済みの当日決算予定、信用残の比較日、時価総額の取得元、公開時の想定売買日を修正しています。MA200以上でも終値がMA25未満かつ21営業日騰落率が負なら「反落・条件待ち」とし、正式A/Bの候補を保留します。B参考候補には、その価格条件を確認事項として表示します。長期の評価期間は主軸6〜12か月、補助1〜3年です。

1.4.0-rc3では、会社予想の前期実績比と前回公表予想比、実績・会社予想PER、最新累計期間の営業増益率を表示します。信用残は申込日を終点とする5・20営業日の株価と照合できます。取得済み件数と各枠で必要入力が揃った件数はレポートに表示します。

1.5.0では、コード・実キャッシュ監査に基づく全面改訂を実施しました。主な変更は、(1) `SigChgInC`/`MatChgSub`（子会社異動・連結範囲変更）をハード除外から監査警告へ降格し大型優良株の逆選択を解消、(2) 2Q単体・配当のみの予想修正で通期前回予想比が消失するバグを修正し本業の予想営業利益(`FOP`/`NxFOP`)・予想売上・FCF・`/equities/valuation`全列(`PBR`/`ROE`/`FwdROE`)を抽出、(3) A枠へ予想PER主評価・益回り非線形採点・高マージン優良株のPS上限緩和・PBR/FCF統合・ディフェンス(低ボラ)軸および`risk_off`超高ボラ保護を導入、(4) B枠の売残出来高比を市場実態(0.15)へ調整し一般信用偏重の優待クロスを制度信用売残へ自動分離・機関空売り報告を統合・B専用MA200乖離上限(30%)と本業裏付け付き高成長判定を導入、(5) `Q6`を自己株控除後実質株数ベースへ統一し`earnings_quality`を2段階化、(6) 外部TradingBot整合用の`SMA50`/`ATR14%`・セクター偏り警告を追加、(7) 信用残の日次差分一括取得(`published_date`)・30日全履歴ローリング分散・`short-sale-report`日次更新・カレンダー+150日先読み・キャッシュ2文字シャーディングと`--phase cache-gc`・`backtest_ic.py`のTOPIX超過リターン/MAE/MFE/重複排除/5分位分析を実装しています。詳細は [v1.5.0 監査・改善レポート（HTML）](docs/Screening_Audit_and_Upgrade_Report_v1.5.0.html) および [リリースノート](CHANGELOG.md) を参照してください。

1.5.1では、実キャッシュ（3,689銘柄）および全モジュールの精密監査で検出したバグを修正しました。主な修正は、(1) `earnings_context()` で過去の重複公表が最新決算予定を永久にブロックするバグを解消しブラックアウト保護を復旧、(2) `Q6`・`eps_proxy` で当期・前期の自己株控除基準を統一、(3) `collect()` で決算予定取得失敗時に `complete=True` になる不具合を修正、(4) B枠の優待クロス検出時に制度信用変化が欠測なら総売残変化へ戻らないよう厳格化、(5) レポートの「採点用PER」・B枠「価格局面」を実判定（`registration_eval_per`・B枠過熱許容帯）と一致させ `market_risk_off` の日本語ラベルを追加、(6) 信用残の `published_date` 高速差分取得が新規上場銘柄1社で全銘柄フル取得へフォールバックする欠陥・破損キャッシュ消失・衝突上書き・`screening_scope` 無視を修正、(7) `earnings_quality()` の非連続4〜5期目混入と通貨未確認、`forward_dividend_yield` の株式分割未調整、`guidance()` の同時刻異四半期訂正・`ambiguous` 値漏れ、A/B ゲートでの大幅純利益減益（-30%以下）素通りと一過性解除の `None` 通過、および `short` 例外保護・`Config.load()` 整数 `null` 拒否・過去 `--asof` リプレイ・Windows ディレクトリ置換リトライ・`runner.py --apply-gc`・`backtest_ic.py` 集計漏れを修正しています。詳細は [リリースノート（バグ修正履歴）](CHANGELOG.md) を参照してください。

1.6.0では、2026年11〜12月の下落・調整相場および12月MSQ通過・先物下落を踏まえた実測バックテストに基づき、下落耐性・選定精度を強化しました（`JQ-UNIVERSE-AB-2.1` / `JQ-STD-CORRECTED-1.3`）。主な改善は、(1) `market_regime()` にMA200境界チャタリング防止（`d200 < +2%` かつ `slope25 <= -2.5%` で `risk_off` 維持）とMA50割れ急落初動検知を追加、(2) 会社予想の特別利益歪み（`FNP/FOP > 1.15` かつ実績PER/本業OP成長から大幅乖離）を検出し本業営業利益成長率・実績PER基準へ自動補正、(3) `risk_off` 時の防御をA・B両枠へ拡充（A枠：PER>20倍・業種比PS>2.5倍・機関空売り>=5%・2日連続SMA50割れを保留、負FCFに警告；B枠：PER>40倍・MA200乖離>15%・高ボラ・2日連続SMA50割れを保留し、機関空売り加点を停止）、(4) レポートの優待クロス疑い行へ制度売残/出来高比の補足表示および全新規理由の日本語ラベル追加、(5) `backtest_ic.py` の複数スナップショット共有価格キャッシュによる高速化を実装しています。詳細は [リリースノート](CHANGELOG.md) を参照してください。

### 下落相場（`risk_off`）防御・機関空売り警告ルール（v1.6.0）

| 対象 | 条件（既定値・`REGISTRATION_RULES` で変更可） | 動作 |
|---|---|---|
| 市場レジーム | `TOPIX < MA200`（`d200 <= -3%` または `slope25 < -1%`）、`d200 < +2%` かつ `slope25 <= -2.5%`、または `TOPIX < MA50` かつ急落初動（`slope25 <= -3%` / 21日 `-6%` 以下） | `risk_off` を維持・早期検知（MA200境界での1日反発チャタリング防止） |
| 会社予想の特別利益歪み | `FNP/FOP > 1.15` かつ（予想純利益成長 − 予想営業利益成長 `> 30pt` または 実績PER / 予想PER `> 1.5`） | 評価PERを実績/保守PERへ、成長率を本業予想OPへ自動補正し警告表示 |
| 機関空売り（A枠） | 機関空売り観測合計 `>= 3%`（常時） / `>= 5%`（`risk_off` 時） | 3%以上で警告、5%以上（`risk_off` 時）は保留 |
| 機関空売り（B枠） | `risk_off` 時の機関空売り観測合計 `>= 3%` | 需給スコアの機関空売り加点を停止し警告表示 |
| 外部Bot整合（A・B共通） | `risk_off` 時の `sma50_exit_2d == True`（2営業日連続SMA50割れ） | 自動保留（通常時は警告） |
| バリュエーション・ボラ（`risk_off` 時） | A枠：PER `> 20`・業種比PS `> 2.5`・ATR `> 5.5%`・年率ボラ `> 65%`／B枠：PER `> 40`・MA200乖離 `> 15%`・ATR `> 5.5%`・年率ボラ `> 65%` | 自動保留（A枠の負FCFは警告表示） |

### コマンドラインオプション

```bash
# メニューを使わず、一括更新・スクリーニングを実行（API通信あり）
python JQuamtsScreeningBot.py --phase screen

# 前回の保存済みレポートを表示（通信なし）
python JQuamtsScreeningBot.py --phase show-report

# データ収集
python JQuamtsScreeningBot.py --phase collect --budget 800

# 分析実行
python JQuamtsScreeningBot.py --phase analyze --top 10

# 保存済み信用残の最新試行を明示してA・B分析（通信なし、価格・財務の締切は保持）
python JQuamtsScreeningBot.py --phase analyze --margin-snapshot-id latest --top 10

# 保存済み通常snapshotを元に、信用残だけを更新（実API通信あり）
python JQuamtsScreeningBot.py --phase margin_refresh

# 最新の信用残取得試行から診断を出力（通信なし）
python JQuamtsScreeningBot.py --phase margin_analyze

# fins/summary の生フィールド監査
python JQuamtsScreeningBot.py --phase fields-audit --budget 50

# 未参照キャッシュオブジェクトの安全な確認（ドライラン／--apply-gc で削除実行）
python JQuamtsScreeningBot.py --phase cache-gc
python JQuamtsScreeningBot.py --phase cache-gc --apply-gc
```

### 固定期間リターンの確認

`backtest_ic.py` は、保存済みA/Bのスコアと固定期間後のリターンをオフラインで照合します。現行キャッシュを使う場合は、将来の価格まで収録された価格用snapshotを指定できます。分析時の入力と、成績を測るための後日価格の入力を実行記録へ保存します。

```bash
python backtest_ic.py --master output_standard/history/<実行ID>/screening_offline.csv --cache-dir .jquants_cache_v2_standard --price-snapshot-id <後日価格snapshotのID>
```

評価開始日は、情報締切とレポート生成時刻の両方を過ぎた最初の寄り付きがある営業日に合わせ、その終値を起点にします。既定ではA・Bの正式適格をそれぞれ集計し、重複銘柄は両枠に含めます。スコアとのICも各枠の適格銘柄で計算します。既定の評価窓は21・63・126・252営業日です。先の価格が未収録の期間は欠測になります。配当再投資・売買コスト・外部売買BotのEXITを含めた成績は別途評価します。

各枠・期間の対象数、評価可能数、欠測数は `lane_stats_per_snapshot.csv` の `target_count`、`evaluated_count`、`missing_count` に記録します。`per_stock_returns.csv` に銘柄・期間別の欠測理由を保存します。

## ファイル構成

- `runner.py`: 便利なランナースクリプト
- `JQuamtsScreeningBot.py`: J-Quants V2 Standard オフライン一括スクリーニング
- `jq_universe.py` / `jq_universe_report.py`: A・Bの登録候補判定と根拠レポート
- `jq_screening_workflow.py` / `jq_screening_ui.py`: 一括更新・再開・定期再取得と通常メニュー
- `docs/Screening_Audit_and_Upgrade_Report_v1.5.0.html`: **v1.5.0 監査・改善レポート（HTML・実データ分析と定量比較）**
- `docs/JQuants_Universe_AB_Implementation.md`: **A・B登録候補の現行仕様**（`JQ-UNIVERSE-AB-2.1`）
- `docs/JQuants_Standard_Screening_Logic_Master.md`: **旧方式比較・基礎データ計算の正本**（`JQ-STD-CORRECTED-1.3`）
- `docs/スクリーニング仕様マニュアル.md`: 正本への案内
- `docs/archive/スクリーニング仕様マニュアル_pre-jq-std-1.0-rc1.md`: 旧正本アーカイブ
- `generate_detailed_report.py`: `screening_offline.csv` から任意の単銘柄詳細レポートを生成
- `backtest_ic.py`: 保存済み候補の固定期間リターン・TOPIX超過リターン・MAE/MFE・重複排除・5分位IC確認
- `.jquants_cache_v2_standard/`: 既定キャッシュ。信用残は専用 `margin_snapshots/` に保存
- `output_standard/`: 既定出力。信用診断は専用 `margin_history/` に保存

## スクリーナーのGitea公開

作業フォルダは `C:\project\antifragile_thematic_alpha`、公開先はリモート **`gitea`** の `http://192.168.11.11:3000/satoum0318/jquants-alpha-screener.git` です。この作業フォルダの `origin` はGitHubです。Giteaの `satoum0318/HeijoushinDev` は自動売買Bot用の別リポジトリです。

1. 対象ファイルだけをコミットし、公開するブランチ先端、コードのコミット、注釈付きタグ本体の完全SHAを控えます。rc3の対象ブランチは `feat/jquants-guided-screening-20260930` です。注釈付きタグ `code-v1.4.0-rc3` と `release-v1.4.0-rc3` は、コードコミット `ef66dffee959d0e23274054b40b71d90b0e4fd33` を指します。
2. LANへの送信には `MOTOKI\satou` のPowerShellを使います。人が操作できるPowerShellで次を実行し、Windowsパスワードを認証画面に入力します。

   ```powershell
   runas.exe /profile /user:MOTOKI\satou "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe -NoLogo -NoProfile"
   ```

3. 新しいPowerShellで対象を確認します。下の例では `remote get-url` の出力が上記の公開先1件であり、`$branchSha` とタグの表示が手順1の完全SHAに一致することを確認します。

   ```powershell
   if ((whoami) -ine 'MOTOKI\satou') { throw 'satouのPowerShellで実行してください' }
   $repo = 'C:/project/antifragile_thematic_alpha'
   function repoGit { & git -c "safe.directory=$repo" -C $repo @args; if ($LASTEXITCODE -ne 0) { throw 'Git操作失敗' } }
   $branch = 'refs/heads/feat/jquants-guided-screening-20260930'
   $code = 'refs/tags/code-v1.4.0-rc3'
   $release = 'refs/tags/release-v1.4.0-rc3'
   repoGit remote get-url --push --all gitea
   $branchSha = repoGit rev-parse --verify $branch
   $codeTagSha = repoGit rev-parse --verify "$code^{tag}"
   $releaseTagSha = repoGit rev-parse --verify "$release^{tag}"
   $branchSha
   repoGit show-ref --verify --dereference $code $release
   ```

4. 確認したブランチと2つのタグだけをまとめて送信し、Gitea上の完全SHAを取得します。

   ```powershell
   repoGit push --atomic --no-follow-tags gitea "${branchSha}:$branch" "${codeTagSha}:$code" "${releaseTagSha}:$release"
   repoGit ls-remote gitea $branch $code "$code^{}" $release "$release^{}"
   ```

   ブランチは公開する先端、各タグ本体はそのタグオブジェクト、各 `^{}` は対象コードのコミットと照合します。コードの後に文書をコミットした場合、ブランチには文書コミット、タグには元のコードコミットのSHAを使います。すべて一致した時点で公開完了です。

### 2026-12-11のv1.6.0公開手順

v1.6.0 のコードコミットは `923e0e9f06ff13070a7b96fd9c75c856e5913af9`、注釈付きタグは `code-v1.6.0`（`40d441caede0c7e9697e0cb6dfaea90f2dd2dcd0`）と `release-v1.6.0`（`58e5d8cde69c606e6b8dd5f32b46c967676dac53`）です。

`MOTOKI\\satou` のPowerShellで次を実行すると、ブランチ先端と両タグをGiteaへ一括プッシュし、`ls-remote` で完全SHAを照合して検証証跡を `output/gitea-publish-v1.6.0-verified.json` へ保存します。

```powershell
python -I C:\project\antifragile_thematic_alpha\output\gitea_publish_v1_6_0.py
```

### 2026-12-03のv1.5.1公開手順

v1.5.1 のコードコミットは `c00aab7e1c9aee2668245150f31000f496228bf1`、注釈付きタグは `code-v1.5.1`（`38b4c87c6da94c7eb9002d0715b5065fb51e86af`）と `release-v1.5.1`（`1f3b9bf5e7f702e87048fe781578e563c049a6a1`）です。

`MOTOKI\\satou` のPowerShellで次を実行すると、ブランチ先端と両タグをGiteaへ一括プッシュし、`ls-remote` で完全SHAを照合して検証証跡を `output/gitea-publish-v1.5.1-verified.json` へ保存します。

```powershell
python -I C:\project\antifragile_thematic_alpha\output\gitea_publish_v1_5_1.py
```

### 2026-11-30のv1.5.0公開手順

v1.5.0 のコードコミットは `b88745fb102c14aa12061139f0699bb45b47feb9`、注釈付きタグは `code-v1.5.0`（`b23dca42d2b5a9a67a241e73cecab065ae1507ff`）と `release-v1.5.0`（`aa43de2f8e6949a0597b7fb4c045981cf9894ec9`）です。

`MOTOKI\\satou` のPowerShellで次を実行すると、ブランチ先端と両タグをGiteaへ一括プッシュし、`ls-remote` で完全SHAを照合して検証証跡を `output/gitea-publish-v1.5.0-verified.json` へ保存します。

```powershell
python -I C:\project\antifragile_thematic_alpha\output\gitea_publish_v1_5_0.py
```

### 2026-11-25のrc3公開実績

`MOTOKI\\satou` のPowerShellで次を実行し、ブランチと注釈付きタグ2本をGiteaへ公開しました。

```powershell
python -I C:\project\antifragile_thematic_alpha\output\gitea_publish_rc3.py
```

公開後の `ls-remote` で、次の完全SHAを照合しました。

| 参照 | 完全SHA |
| --- | --- |
| `refs/heads/feat/jquants-guided-screening-20260930` | `dd6a2528a9848af756bab7d0980c949f07f1e173` |
| `refs/tags/code-v1.4.0-rc3` | `d0ec6951a336cb5d41ce781dbd7c288eee548373` |
| `refs/tags/code-v1.4.0-rc3^{}` | `ef66dffee959d0e23274054b40b71d90b0e4fd33` |
| `refs/tags/release-v1.4.0-rc3` | `9f0bb3ae344b60d89e438eb3f4b19284e4c3b7f2` |
| `refs/tags/release-v1.4.0-rc3^{}` | `ef66dffee959d0e23274054b40b71d90b0e4fd33` |

照合日時は `2026-11-25 15:44 JST`、公開先は `satoum0318/jquants-alpha-screener.git` です。タグ本体とタグが指すコードコミットを別々に照合しています。

## ライセンス

このプロジェクトは個人利用を目的としています。











