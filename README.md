# stay-watch-predict

滞在ウォッチの来訪・在室・活動の予測を計算する Go モジュール。stay-watch-backend（人の予測）と stay-watch-slackbot（活動・グループ・成立スコア）の両方が、タグで版を指定して取り込む。

DB には依存しない。入力は日付と時刻の列だけで、外部依存は持たない。

## 構成

| パッケージ | 内容 |
| --- | --- |
| `days` | 開室日の判定と、新しさの重み |
| `rate` | 層 1：その日に起こる確率（重み付き Beta 事前分布） |
| `gmm` | 層 2：時刻分布（GMM）と代表時刻 |
| `session` | 活動ログのセッション化と、グループの合成 |
| `score` | メンバーごとの在室確率、成立スコア、「もう来ない」の確率 |
| `pattern` | 層 3（試作）：1 日の型（来訪時刻 × 滞在時間の 2 次元 GMM）と、曜日ごとの型の割合 |
| `cmd/backtest` | 過去データでの検証コマンド（別モジュール） |

## 開発

```sh
go vet ./...
go test ./...
```

テストには合成データだけを使う。個人のデータを扱う検証コマンドは、CI では動かさない。

## 検証コマンド（`cmd/backtest`）

過去の各開室日 d について、d より前のデータだけで予測し、実際と比べる。手法は `legacy`（現行の「件数 ÷ 週数 × GMM」）、`layer12`（層 1 × 層 2）、`weekday-mean`（その曜日の平均）、`last-week`（先週と同じ）。

```sh
cd cmd/backtest
go run . \
  -backend-dsn 'user:pass@tcp(host:3306)/app' \
  -slackbot-dsn 'user:pass@tcp(host:3306)/slackbot' \
  -from 2026-04-01 -to 2026-12-20 -out out
```

| 出力 | 内容 |
| --- | --- |
| `out/predictions.csv` | 手法、量、匿名 ID（`u001`、`e12`、`g:遊び`）、日付、時刻、予測、実際 |
| `out/summary.csv` | 手法 × 量ごとの n・Brier スコア・対数損失と、キャリブレーションの区間（10 区間）ごとの件数・予測の平均・実際の割合 |

量は `presence`（人 × 10 分の在室）、`activity`（活動・グループ × 1 時間に行っている）、`noshow`（H:00 までに来ていない人が、その後来るか）、`temporary_exit`（退室ごとに、同じ日に戻るか）。

主なフラグ：`-train-weeks`（学習に使う期間、0 は全期間）、`-weighting halflife|window|uniform`、`-half-life`、`-window-weeks`、`-alpha` / `-beta`、`-from-hour` / `-to-hour`（評価する時間帯、既定 8〜22 時）、`-active-weeks`（直近 K 週に来ていない人は評価しない）。

個人のデータを扱うので、研究室のマシンで DB のコピーに対して手動で実行する。CI では合成データの単体テストだけを動かす。
