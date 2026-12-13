# 逆DCF診断の使い方

コード版 `1.7.0` ／ 診断仕様 `JQ-REVERSE-DCF-1.0`

## 何が分かるか

**要求成長率**は、現在の時価総額に見合うキャッシュフローの年平均成長率です。仮定した期間、割引率、永続成長率によって変わります。株価の上昇率や期待リターンとは区別してください。負の要求成長率もそのまま表示します。

たとえば、企業全体の基準キャッシュフローが100億円、時価総額2,000億円、純有利子負債ゼロ、割引率8%、永続成長率1%、予測期間5年なら、要求成長率は年率約 **8.70%** です。独自予測を同じ期間・基準で年率12%と置いた場合の差は **+3.30ポイント** です。差を売買判定に使う閾値は設けていません。

## 実行する

通常メニュー「1」や `--phase analyze` では、採点・順位の確定後に計算します。A、B、B参考の財務表に表示し、明細は実行ごとの `reverse_dcf.csv`、`screening_results.json` などに保存します。`run_manifest.json` の `reverse_dcf` に診断の版、共通設定、結果別の件数を記録します。

保存済みの価格・財務で仮定を変えて試す場合は、プロジェクト直下で次のコマンドを使います。APIキーや再収集は不要です。

```powershell
# 最新の保存結果で全銘柄を診断
python runner.py --phase reverse-dcf

# 1234 を対象の銘柄コードに変更
python runner.py --phase reverse-dcf --code 1234

# 実行IDと設定ファイルを固定して再計算
$run = (Get-Content -LiteralPath output_standard/latest_run.json -Raw -Encoding UTF8 | ConvertFrom-Json).run_id
python runner.py --phase reverse-dcf --run-id $run --config config.json --top 10
```

元の `screening_results.json` のハッシュと情報締切を照合し、指定した設定で逆DCFだけを再計算します。元の順位・履歴・最新実行IDは更新しません。設定を省略した場合も、元の実行に使った仮定を自動では復元しません。既存の `config.json`、環境変数、未指定項目の既定値を使います。

出力先は `output_standard/reverse_dcf/<診断ID>/` です。`--output-dir` を使うと、その配下の `history` から読み、同じ出力先の `reverse_dcf` に保存します。

| ファイル | 内容 |
|---|---|
| `reverse_dcf.md` | A・B上位とB参考、または指定銘柄の値。未評価理由の集計 |
| `reverse_dcf.csv` | 全銘柄または指定銘柄の明細。金額は円、率は小数 |
| `manifest.json` | 元の実行ID、入力状態、時点、設定、件数、ハッシュ |

保存済みのレポートを再表示する「2」や `--phase single` は保存時の値を使います。旧版の結果に逆DCFを追加して調べる場合は上記の `reverse-dcf` を使用してください。

## キャッシュフローと評価額を対応させる

| 項目 | 自動計算 `equity_proxy` | 個別指定 `fcff` |
|---|---|---|
| 基準CF | 直近3期の各年度の営業CF＋投資CFを計算し、その中央値を採用 | 企業全体の正常化した年間FCFFを円で指定 |
| 評価対象額 | 基準日の円建て時価総額 | 時価総額＋純有利子負債 |
| 割引率 | 株主資本コスト（既定8%） | 企業ごとのWACCを指定 |
| 過去実績 | 直近3期の最新値と最古値から算出する2年間の年平均成長率 | 同一基準の履歴がないため空欄 |

どちらも価格と時価総額が正の非金融普通株が対象です。自動計算は締切までに開示された比較可能な円建ての連続3通期を使い、全期で営業CFと営業CF＋投資CFがともに正の場合に限ります。通貨情報は既存のJPY仮定と銘柄別設定を引き継ぎます。

自動計算は純借入ゼロを仮定し、投資CF全体を使う**株主向けCFの近似**です。買収や資産売却、大型投資、借入構造の変化で値が歪みます。中央値を使っても影響は残ります。純有利子負債に既存の「現金−総負債」を流用しません。個別指定のFCFF方式では自動計算の3期条件を使わず、指定した金額を採用します。非事業資産や少数株主持分等の追加調整は自動化していません。

## 設定例

以下は架空の2社の例です。`config.json` に既存設定がある場合は `REVERSE_DCF` だけを追加してください。個別指定が不要なら設定ファイルを作成せずに使えます。

```json
{
  "REVERSE_DCF": {
    "enabled": true,
    "years": 5,
    "equity_cost": 0.08,
    "terminal_growth": 0.01,
    "overrides": {
      "1234": {
        "forecast_growth": 0.12,
        "source": "自社試算・株主CFの近似",
        "created_at": "2026-12-09T18:00:00+09:00"
      },
      "5678": {
        "basis": "fcff",
        "fcff": 10000000000,
        "net_debt": 0,
        "wacc": 0.08,
        "forecast_growth": 0.12,
        "source": "決算資料に基づくFCFF試算",
        "created_at": "2026-12-09T18:00:00+09:00"
      }
    }
  }
}
```

- `years` は1〜30年の整数です。割引率は0超1以下、永続成長率は−1超かつ割引率未満です。差が極めて小さい場合も計算できません。個別の `terminal_growth`、自動計算の `equity_cost` は共通設定を上書きできます。
- 個別設定は4文字の銘柄コードをキーとし、出所とタイムゾーン付きの作成日時を指定します。必ず実際に入手・作成した日時を使ってください。情報締切より後の設定は `unavailable_as_of` とし、共通値への置き換えも行いません。
- `fcff` は正の年間額、`net_debt` は有利子負債から現預金等を控除した額で、ネットキャッシュの場合は負の値です。どちらも円単位です。WACCの自動推定は行いません。
- `forecast_growth` は明示期間中の独自予測で、−1超10以下の年率を小数で指定します。未設定の場合は予測、差、参考株価を空欄にします。過去実績や会社の利益成長率は自動転用しません。
- 環境変数 `REVERSE_DCF` にJSONオブジェクトを設定するとファイル内の同項目全体に優先します。`enabled` が `false` の場合、通常分析の逆DCF表示と専用CSVを無効にします。

## 逆算と検証

基準CFを `F`、明示期間を `N`、割引率を `r`、永続成長率を `g` とします。要求成長率 `x` に対し、次の現在価値が評価対象額に一致するよう二分法で解きます。

```text
q = (1 + x) / (1 + r)
現在価値 = F × (q + q² + … + qᴺ) + F × qᴺ × (1 + g) / (r − g)
```

永続部分はN年目の末に評価し、最初の支払いはN+1年目です。探索範囲は年率−100%超から+1,000%まで。範囲外や検算不一致は `out_of_range` です。割引率を±1ポイント変えた値も計算し、前提が成立しない側は空欄にします。

CSVでは列名の先頭に `reverse_dcf_` が付きます。`implied_growth` が要求成長率、`growth_gap` が予測−要求です。例えば `0.033` は3.3ポイントです。予測がある場合は同じ式に予測値を入れ、FCFF方式では純有利子負債を引き、株式数一定の仮定で「基準日株価×試算株主価値÷時価総額」を `forecast_price` に出します。株主価値が0以下なら価格は空欄、`forecast_price_status` は `nonpositive_equity` です。

計算方式は [CFA InstituteのFCFF・FCFE評価](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/free-cash-flow-valuation) と [逆DCFの計算式](https://www.jeroenbouma.com/projects/financetoolkit/docs/models/reverse-discounted-cash-flow) を参照してください。自動計算の近似、既定値、対象条件はこのスクリーナーの設計です。実装は [計算処理](../jq_reverse_dcf.py)、検証は [数式・時点・順位のテスト](../tests/test_reverse_dcf.py) と [表示テスト](../tests/test_reverse_dcf_report.py) にあります。
