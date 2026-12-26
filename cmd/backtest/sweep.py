#!/usr/bin/env python3
"""共通の設定（GMM の σ の下限・半減期など）の候補を、選択期間の結果で比べて 1 つ選ぶ。

使い方:
  python3 sweep.py sweep/std15_hl8 sweep/std30_hl8 ... --reference sweep/std15_hl8 \\
      --from 2026-06-01 --to 2026-09-30

各ディレクトリは cmd/backtest の -out（predictions.csv があるもの）。名前がそのまま候補の名前になる。

選び方（結果を見る前に決めておく）:
  - 量 × 範囲（presence、noshow、temporary_exit、activity_start / end / ongoing の
    individual・遊び・Switch・ボドゲ）ごとに、layer12 の Brier を基準の候補で割る（相対 Brier）。
  - 相対 Brier を、量 × 範囲について単純に平均し、いちばん小さい候補を選ぶ。
    件数の多い在室だけで決まらないように、量 × 範囲を同じ重さで扱う。
  - 設定はすべての対象で共通の 1 つなので、量ごとに別の候補を選ぶことはしない。
    表で、選んだ候補が特定の量を大きく悪くしていないか（相対 Brier が 1.05 を超えないか）も見る。

board_start / board_ongoing は活動の確率と在室の予測から作るので、ここでは使わない。
標準ライブラリだけで動き、外部への通信はしない。
"""
import argparse
import csv
import math
import os
from collections import defaultdict

QUANTITIES = ("presence", "noshow", "temporary_exit", "activity_start", "activity_end", "activity_ongoing")
WORSE = 1.05


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", help="候補ごとの -out のディレクトリ")
    p.add_argument("--reference", help="基準の候補（既定: 最初のディレクトリ）")
    p.add_argument("--from", dest="date_from")
    p.add_argument("--to", dest="date_to")
    p.add_argument("--method", default="layer12")
    return p.parse_args()


def brier(path, method, date_from, date_to):
    """(量, 範囲) → (件数, Brier)。"""
    acc = defaultdict(lambda: [0, 0.0])
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] != method or r["quantity"] not in QUANTITIES:
                continue
            d = r["date"]
            if (date_from and d < date_from) or (date_to and d > date_to):
                continue
            a = acc[(r["quantity"], r.get("scope", "all"))]
            a[0] += 1
            a[1] += (float(r["predicted"]) - int(r["actual"])) ** 2
    return {k: (n, s / n) for k, (n, s) in acc.items() if n}


def name(d):
    return os.path.basename(os.path.normpath(d))


def main():
    args = parse_args()
    ref = args.reference or args.dirs[0]
    if ref not in args.dirs:
        args.dirs.insert(0, ref)
    res = {d: brier(os.path.join(d, "predictions.csv"), args.method, args.date_from, args.date_to) for d in args.dirs}
    keys = sorted(set.intersection(*(set(r) for r in res.values())))
    keys = [k for k in keys if res[ref][k][1] > 0]
    if not keys:
        print("比べられる量がない（期間・手法を確かめる）")
        return
    span = f"{args.date_from or '最初'} 〜 {args.date_to or '最後'}"
    print(f"# 共通の設定の比較（{args.method}、評価日 {span}、基準 {name(ref)}）\n")
    print("相対 Brier（候補の Brier ÷ 基準の Brier）。1 より小さいほど基準より良い。\n")
    print("| 量 | 範囲 | 件数 | 基準の Brier | " + " | ".join(name(d) for d in args.dirs) + " |")
    print("| --- | --- | --- | --- | " + " | ".join("---" for _ in args.dirs) + " |")
    mean = {}
    for d in args.dirs:
        mean[d] = sum(res[d][k][1] / res[ref][k][1] for k in keys) / len(keys)
    for k in keys:
        cells = []
        for d in args.dirs:
            v = res[d][k][1] / res[ref][k][1]
            cells.append(f"{v:.3f}" + (" ⚠" if v > WORSE else ""))
        print(f"| {k[0]} | {k[1]} | {res[ref][k][0]} | {res[ref][k][1]:.5f} | " + " | ".join(cells) + " |")
    print("| **平均** | | | | " + " | ".join(f"**{mean[d]:.4f}**" for d in args.dirs) + " |")
    best = min(args.dirs, key=lambda d: (mean[d], args.dirs.index(d)))
    worse = [f"{k[0]} {k[1]}" for k in keys if res[best][k][1] / res[ref][k][1] > WORSE]
    print(f"\n選ぶ候補：**{name(best)}**（相対 Brier の平均 {mean[best]:.4f}）")
    if worse:
        print(f"\n注意：この候補は次の量で基準より {round((WORSE - 1) * 100)}% 以上悪い：" + "、".join(worse))
    if any(math.isnan(v) for v in mean.values()):
        print("\n注意：計算できない候補がある")


if __name__ == "__main__":
    main()
