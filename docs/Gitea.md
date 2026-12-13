# Giteaへの保存と照合

この作業フォルダーのスクリーン結果とGitの保存先は別々に管理しています。Gitでは、スクリーナーのコード、テスト、説明書を管理します。

| 項目 | 対象 |
|---|---|
| 作業フォルダー | `C:\project\antifragile_thematic_alpha` |
| リモート | `gitea` |
| Giteaのプロジェクト | [satoum0318/jquants-alpha-screener](http://192.168.11.11:3000/satoum0318/jquants-alpha-screener) |
| 作業ブランチ | `feat/jquants-guided-screening-20260930` |

`origin` はGitHub、`gitea-legacy` は旧リポジトリです。自動売買Bot用のリポジトリは別に管理しています。

## 作業ブランチを保存する

1. 対象のコード、テスト、文書だけをコミットします。`api.ini`、キャッシュ、実行結果は含めません。`git status --short` と `git show --stat HEAD` で対象を確認します。
2. Giteaに接続できるWindowsアカウントでPowerShellを開きます。このPCで使用してきたアカウントは `MOTOKI\satou` です。別ユーザーで実行する場合は、手元のWindows認証画面で認証します。
3. 次の例は、送信先とブランチを確認し、現在のコミットを1ブランチにだけ送信します。サーバーに別の変更がある場合は強制送信せず、履歴を確認します。

```powershell
$repo = 'C:/project/antifragile_thematic_alpha'
$target = 'http://192.168.11.11:3000/satoum0318/jquants-alpha-screener.git'
$branch = 'refs/heads/feat/jquants-guided-screening-20260930'
function Invoke-ScreenerGit {
    & git -c "safe.directory=$repo" -C $repo @args
    if ($LASTEXITCODE -ne 0) { throw "Git操作に失敗しました ($LASTEXITCODE)" }
}
if ((Invoke-ScreenerGit symbolic-ref HEAD) -cne $branch) { throw '作業ブランチを確認してください' }
if ((Invoke-ScreenerGit remote get-url --all gitea) -join ',' -cne $target) { throw '取得先が異なります' }
if ((Invoke-ScreenerGit remote get-url --push --all gitea) -join ',' -cne $target) { throw '送信先が異なります' }
$commit = Invoke-ScreenerGit rev-parse --verify "$branch^{commit}"
Invoke-ScreenerGit push --no-follow-tags gitea "${commit}:$branch"
$line = Invoke-ScreenerGit ls-remote --exit-code --refs gitea $branch
if ($line -cne "$commit`t$branch") { throw 'リモートのコミットが一致しません' }
"照合済み $commit"
```

ローカルの `gitea/…` は前回取得した情報です。送信済みかどうかは上の `ls-remote` でリモートに問い合わせます。接続できない場合はLANへの接続と実行中のWindowsアカウントを確認してください。

## リリース時のタグ

過去のリリースでは、コードのコミットに `code-vX.Y.Z` と `release-vX.Y.Z` の注釈付きタグを作成しました。リリースを行う場合は、対象のコードとタグの完全SHAを控え、ブランチと両タグに限定して `git push --atomic --no-follow-tags` で送信します。`git ls-remote` でタグ本体と `^{}` の参照先を別々に照合します。文書更新でブランチが先へ進む場合も、タグは元のコードのコミットを指します。

## 過去の記録

以下の識別子は履歴の照合用です。各版の変更内容は[変更履歴](../CHANGELOG.md)にあります。

v1.6.0 のコードコミットは `923e0e9f06ff13070a7b96fd9c75c856e5913af9`、注釈付きタグは `code-v1.6.0`（`40d441caede0c7e9697e0cb6dfaea90f2dd2dcd0`）と `release-v1.6.0`（`58e5d8cde69c606e6b8dd5f32b46c967676dac53`）です。

v1.5.1 のコードコミットは `c00aab7e1c9aee2668245150f31000f496228bf1`、注釈付きタグは `code-v1.5.1`（`38b4c87c6da94c7eb9002d0715b5065fb51e86af`）と `release-v1.5.1`（`1f3b9bf5e7f702e87048fe781578e563c049a6a1`）です。

v1.5.0 のコードコミットは `b88745fb102c14aa12061139f0699bb45b47feb9`、注釈付きタグは `code-v1.5.0`（`b23dca42d2b5a9a67a241e73cecab065ae1507ff`）と `release-v1.5.0`（`aa43de2f8e6949a0597b7fb4c045981cf9894ec9`）です。

### 2026-11-25 の v1.4.0-rc3

公開後の `ls-remote` で、次の完全SHAを照合しました。

| 参照 | 完全SHA |
| --- | --- |
| `refs/heads/feat/jquants-guided-screening-20260930` | `dd6a2528a9848af756bab7d0980c949f07f1e173` |
| `refs/tags/code-v1.4.0-rc3` | `d0ec6951a336cb5d41ce781dbd7c288eee548373` |
| `refs/tags/code-v1.4.0-rc3^{}` | `ef66dffee959d0e23274054b40b71d90b0e4fd33` |
| `refs/tags/release-v1.4.0-rc3` | `9f0bb3ae344b60d89e438eb3f4b19284e4c3b7f2` |
| `refs/tags/release-v1.4.0-rc3^{}` | `ef66dffee959d0e23274054b40b71d90b0e4fd33` |

照合日時は `2026-11-25 15:44 JST`、公開先は `satoum0318/jquants-alpha-screener.git` です。タグ本体とタグが指すコードコミットを別々に照合しています。
