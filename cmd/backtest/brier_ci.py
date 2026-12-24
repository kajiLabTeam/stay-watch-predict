#!/usr/bin/env python3
"""predictions.csv から、手法ごとの Brier スコアの差と 95% 信頼区間を出す。

使い方: python3 brier_ci.py out/predictions.csv

- 差は「layer12 − 比較手法」。負なら layer12 のほうが良い。
- 同じ日の予測どうしは似た外れ方をするので、日を単位に
  復元抽出（ブートストラップ、2000 回）して区間を出す。
- 量（quantity）と範囲（scope：individual・遊び・ボドゲ・Switch など）
  ごとに比べる。legacy は個別の活動の開始だけを予測するので、
  そこでだけ legacy と比べる。
- 最後に、評価日のうち誰も在室しなかった日を出す（閉室日の候補）。
"""
import csv
import random
import sys
from collections import defaultdict

B = 2000
random.seed(0)

# (quantity, scope) -> method -> date -> [sum of squared error, count]
acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0])))
present = defaultdict(int)  # date -> presence records with actual=1

with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        q, m, d = row["quantity"], row["method"], row["date"]
        p, y = float(row["predicted"]), int(row["actual"])
        a = acc[(q, row.get("scope", "all"))][m][d]
        a[0] += (p - y) ** 2
        a[1] += 1
        if q == "presence" and m == "layer12" and y:
            present[d] += 1
        if q == "presence" and m == "layer12":
            present.setdefault(d, 0)


def brier(days, by_day):
    s = sum(by_day[d][0] for d in days)
    n = sum(by_day[d][1] for d in days)
    return s / n if n else float("nan")


print(f"{'quantity':17} {'scope':11} {'比較手法':13} layer12   比較手法  差(layer12−比較)  95%区間              判定")
for (q, s), methods in sorted(acc.items()):
    if "layer12" not in methods:
        continue
    for other in ("weekday-mean", "last-week", "legacy"):
        if other not in methods:
            continue
        days = sorted(set(methods["layer12"]) & set(methods[other]))
        L, O = methods["layer12"], methods[other]
        diff = brier(days, L) - brier(days, O)
        boots = []
        for _ in range(B):
            smp = [random.choice(days) for _ in days]
            boots.append(brier(smp, L) - brier(smp, O))
        boots.sort()
        lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
        verdict = "layer12 が良い" if hi < 0 else ("比較手法が良い" if lo > 0 else "差があるとは言えない")
        print(f"{q:17} {s:11} {other:13} {brier(days, L):.5f}  {brier(days, O):.5f}  {diff:+.5f}        [{lo:+.5f}, {hi:+.5f}]  {verdict}")

zero = sorted(d for d, n in present.items() if n == 0)
print(f"\n誰も在室しなかった評価日（閉室日の候補）: {len(zero)} 日")
for d in zero:
    print(" ", d)
