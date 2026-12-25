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
| `activity` | 活動・グループの時間帯ごとの確率（始まる・終わる・20 分以上続けて行っている）。1 日に何回も行われる場合も扱う |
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
  -from 2026-06-01 -to 2026-12-20 -out out
```

| 出力 | 内容 |
| --- | --- |
| `out/predictions.csv` | 手法、量、範囲、匿名 ID（`u001`、`e12`、`g:遊び`）、日付、時刻、予測、実際、学習データの週数、その日の r |
| `out/summary.csv` | 手法 × 量 × 範囲ごとの n・Brier スコア・対数損失と、キャリブレーションの区間（10 区間）ごとの件数・予測の平均・実際の割合 |
| `out/times.csv` | 来た日ごとの、代表時刻（来訪・退室）の予測と実際の時刻（分） |

量は次のとおり。

| 量 | 1 件 | 実際（正） |
| --- | --- | --- |
| `presence` | 人 × 10 分 | その時刻に在室している |
| `activity_start` | 活動・グループ × 1 時間 | その 1 時間にセッションが始まった（日付またぎの 0:00 は数えない） |
| `activity_end` | 活動・グループ × 1 時間 | その 1 時間にセッションが終わった（日付またぎの 24:00 は数えない） |
| `activity_ongoing` | 活動・グループ × 1 時間 | その 1 時間の中で、20 分以上続けて行われた（前の時間から続いていても、次の時間まで続いてもよい） |
| `noshow` | H:00 までに来ていない人 × 毎正時 | その後、その日に来た |
| `temporary_exit` | 退室 1 回 | 同じ日にもう一度入室した |
| `success_start` / `success_ongoing` | 関心者のいる活動・グループ × 1 時間 | その 1 時間に始まった / 20 分以上続けて行われた（予測は翌日の成立スコア） |

範囲（`scope`）は、人の量では `all`、個別の活動（麻雀など）では `individual`、グループではグループ名（`遊び`、`ボドゲ`、`Switch`）。活動の結果は範囲ごとに別に集計する。`legacy` は個別の活動の `activity_start` だけを予測する（窓は他の手法と同じ [H:00, H+1:00) に揃える）。

実際のセッションは、評価期間の最終日（`-to`）までのログだけで作る。終了の記録がないセッションを補う長さ（中央値）が、後から増えたログで変わらないようにするため。

主なフラグ：`-train-weeks`（学習に使う期間、0 は全期間）、`-weighting halflife|window|uniform`、`-half-life`、`-window-weeks`、`-alpha` / `-beta`、`-group-alpha` / `-group-beta`（グループだけ別の事前分布にする）、`-from-hour` / `-to-hour`（評価する時間帯、既定 8〜22 時）、`-active-weeks`（直近 K 週に来ていない人は評価しない）。

個人のデータを扱うので、研究室のマシンで DB のコピーに対して手動で実行する。CI では合成データの単体テストだけを動かす。

手法どうしの差が偶然でないかは、`brier_ci.py` で確かめる。標準ライブラリだけで動く。

```sh
python3 brier_ci.py out/predictions.csv                                   # 全評価日
python3 brier_ci.py out/predictions.csv --from 2026-10-01 --to 2026-12-20 # 期間を絞る
python3 brier_ci.py out/predictions.csv --by-month                        # 月ごとの差も出す
```

出すもの：

- 手法 × 量 × 範囲ごとの Brier スコア
- 「layer12 − 比較手法」の差と、その 95% 区間。評価日を週（月曜始まり）ごとにまとめて復元抽出（ブロック・ブートストラップ、2000 回）して出す。隣り合う日は学習データがほとんど同じで、外れ方も似るため、日ごとに抽出すると区間が狭く出すぎる（`--block day` で日ごとの抽出に戻せる）。週が 8 個より少ないときは注意を出す。
- `--by-month` を付けると、月ごとの差（区間なし）。時期によって勝ち負けが入れ替わらないかを見る。
- 誰も在室しなかった評価日（閉室日の候補）

### 予測の妥当性の評価（評価実験 1〜5）

手法どうしの比較ではなく、最終的な手法の予測が確率として信頼できるかを確かめるには、`validity.py` を使う。`-out` のディレクトリを渡すと、`predictions.csv` と `times.csv` を読む。

```sh
# 最終的な設定：在室と個別の活動は α = 0.5、β = 2、グループは α = β = 1
go run . -backend-dsn "$B" -slackbot-dsn "$S" -from 2026-10-01 -to 2026-12-20 \
  -methods layer12 -alpha 0.5 -beta 2 -group-alpha 1 -group-beta 1 -out validity
python3 validity.py validity > validity/report.md
```

| 実験 | 出すもの |
| --- | --- |
| 1. 較正 | ECE、較正の傾きと切片（実際の 0/1 を予測の logit でロジスティック回帰した係数）、10 区間の較正表 |
| 2. 識別 | AUC、Brier の分解（較正のずれ・識別力・不確かさ）、改善率（その日より前の評価日の、同じ時間帯の発生率を毎回言う予測と比べた Brier の減り方） |
| 3. 安定性 | 月・時間帯・来訪や発生の多さ（r の 3 分位）・学習データの週数ごとの Brier・改善率・ECE |
| 4. 判定 | もう来ない（しきい値 0.05・0.1・0.2 の誤判定率）、通知（成立スコアのしきい値 0.3〜0.7 の適合率と数）、board / schedule の下限（上位 3 件の適合率と表示数） |
| 5. 代表時刻 | 代表時刻と、実際の最初の入室・最後の退室との差の絶対値（中央値・75 パーセンタイル） |

- 95% 区間は、評価日を週ごとにまとめて復元抽出して出す。最後に、評価実験計画の合格の基準（案）に照らした結果を出す。
- 成立スコア（`success_start`・`success_ongoing`）は、翌日の予測として計算する。今日の状況（在室中・一時退室中など）による補正は再現しない。そのため、board の下限の評価は、当日の朝の時点の予測についての評価になる。
- 成立スコアの関心者は、slackbot の `event_users` と `users.stay_watch_id` から読む。backend の `user_id` と同じ ID であることを前提にしている。
- `predictions.csv` には、学習データの週数（`history_weeks`）と、その日の r（`rate`）の列がある。

### 検証の進め方

検証は、評価日ごとにその日より前のデータだけで学習し直して、その日を予測する（起点を 1 日ずつ進める walk-forward validation）。学習期間は、データの最初の日から評価日の前日まで伸びていく（expanding window）。さらに、新しい週ほど重くする（半減期 8 週）。backend と slackbot も、予測のたびに今日より前の全データを同じ重みで使うので、検証はアプリの動きをそのまま過去の各日で再現したものになる。`-train-weeks K` を付けると、直近 K 週だけを使う（rolling window）。

設定（`-alpha` / `-beta`、`-half-life`、`-weighting`、`-train-weeks` など）を選ぶ期間と、手法を比べる期間は分ける。同じ期間の結果で設定を選ぶと、その期間に合わせた設定になり、結果が実際より良く見えるため。

| 期間 | 使い方 |
| --- | --- |
| 選択期間（例：6〜9 月） | 設定の候補ごとに検証を回し、`layer12` の Brier スコアが小さい設定を選ぶ |
| 評価期間（例：10〜12 月） | 選んだ設定で 1 回だけ回し、`brier_ci.py` で手法を比べる。ここで設定を選び直さない |

評価期間の始まりは、データの最初の日から 8 週以上あとにする（各曜日に 8 回分の学習データがあるように）。学習データの少ない時期を評価に入れると、どの手法も当たらず差が見えにくくなるため。評価期間を短くしすぎない（2 週間では各曜日が 2 回しかなく、活動はほとんど起きないので、差を区別できない）。

```sh
cd cmd/backtest
B='user:pass@tcp(host:3306)/app'; S='user:pass@tcp(host:3306)/slackbot'

# 1. 選択期間で設定の候補を比べる（下の候補は例）
for opt in "-alpha 1 -beta 1" "-alpha 0.5 -beta 0.5" "-alpha 0.5 -beta 2" \
           "-weighting window -window-weeks 15" "-weighting uniform"; do
  o="tune/$(echo $opt | tr -d ' -')"
  go run . -backend-dsn "$B" -slackbot-dsn "$S" -from 2026-06-01 -to 2026-09-30 \
    -methods layer12 $opt -out "$o" && echo "== $opt" && grep -E '^layer12,(presence|activity_ongoing),' "$o/summary.csv" | grep ',brier,'
done

# 2. 選んだ設定で、評価期間を 1 回だけ回す
go run . -backend-dsn "$B" -slackbot-dsn "$S" -from 2026-10-01 -to 2026-12-20 <選んだ設定> -out eval
python3 brier_ci.py eval/predictions.csv --by-month
```

評価期間の各日も、学習にはその日より前の全データ（選択期間を含む）を使う。分けるのは評価する日だけ。
