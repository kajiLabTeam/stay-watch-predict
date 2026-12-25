#!/usr/bin/env python3
"""predictions.csv から、手法ごとの Brier スコアと、その差の 95% 信頼区間を出す。

使い方:
  python3 brier_ci.py out/predictions.csv
  python3 brier_ci.py out/predictions.csv --from 2026-10-01 --to 2026-12-20
  python3 brier_ci.py out/predictions.csv --by-month

- 差は「layer12 − 比較手法」。負なら layer12 のほうが良い。
- 区間は、評価日を週（月曜始まり）ごとにまとめて復元抽出（ブロック・
  ブートストラップ、2000 回）して出す。隣り合う日は学習データがほとんど
  同じで外れ方も似るので、日ごとに抽出すると区間が狭く出すぎるため。
  --block day で日ごとの抽出に戻せる。
- 量（quantity）と範囲（scope：individual・遊び・ボドゲ・Switch など）
  ごとに比べる。legacy は個別の活動の開始だけを予測するので、そこでだけ
  legacy と比べる。
- --from / --to で評価日を絞る（両端を含む）。検証を回し直さずに、
  直近の期間や、設定を選ぶ期間と評価する期間を分けて見るのに使う。
- --by-month で、月ごとの Brier と差も出す（区間は出さない。1 か月は
  4〜5 週しかなく、区間の推定には少なすぎるため）。
- 最後に、評価日のうち誰も在室しなかった日を出す（閉室日の候補）。

標準ライブラリだけで動き、外部への通信はしない。
"""
import argparse
import csv
import datetime
import random
from collections import defaultdict

COMPARE = ("weekday-mean", "last-week", "legacy")
MIN_BLOCKS = 8  # これより少ないブロックでは区間が当てにならないので注意を出す


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", help="cmd/backtest が出力した predictions.csv")
    p.add_argument("--from", dest="date_from", help="最初の評価日 YYYY-MM-DD（含む）")
    p.add_argument("--to", dest="date_to", help="最後の評価日 YYYY-MM-DD（含む）")
    p.add_argument("--block", choices=("week", "day"), default="week", help="復元抽出の単位（既定: week）")
    p.add_argument("--by-month", action="store_true", help="月ごとの Brier と差も出す")
    p.add_argument("--iterations", type=int, default=2000, help="復元抽出の回数（既定: 2000）")
    p.add_argument("--seed", type=int, default=0, help="乱数の種（既定: 0）")
    return p.parse_args()


def block_of(date, unit):
    if unit == "day":
        return date
    d = datetime.date.fromisoformat(date)
    return (d - datetime.timedelta(days=d.weekday())).isoformat()  # その週の月曜日


def load(path, date_from, date_to):
    # (quantity, scope) -> method -> date -> [sum of squared error, count]
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0])))
    present = {}  # date -> presence records with actual=1 (layer12)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = row["date"]
            if (date_from and d < date_from) or (date_to and d > date_to):
                continue
            q, m = row["quantity"], row["method"]
            p, y = float(row["predicted"]), int(row["actual"])
            a = acc[(q, row.get("scope", "all"))][m][d]
            a[0] += (p - y) ** 2
            a[1] += 1
            if q == "presence" and m == "layer12":
                present[d] = present.get(d, 0) + y
    return acc, present


def brier(by_block, blocks):
    s = n = 0
    for b in blocks:
        bs, bn = by_block.get(b, (0.0, 0))
        s += bs
        n += bn
    return s / n if n else float("nan")


def to_blocks(by_day, days, unit):
    out = defaultdict(lambda: [0.0, 0])
    for d in days:
        x = out[block_of(d, unit)]
        x[0] += by_day[d][0]
        x[1] += by_day[d][1]
    return out


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    acc, present = load(args.predictions, args.date_from, args.date_to)
    if not acc:
        print("指定の期間に評価日がない")
        return

    all_days = sorted({d for methods in acc.values() for by_day in methods.values() for d in by_day})
    n_blocks = len({block_of(d, args.block) for d in all_days})
    unit = "週" if args.block == "week" else "日"
    print(f"評価日: {all_days[0]} 〜 {all_days[-1]}（{len(all_days)} 日、{n_blocks} {unit}）")
    if n_blocks < MIN_BLOCKS:
        print(f"注意: 復元抽出の単位が {n_blocks} {unit}しかない。区間は当てにならない")

    # 1. 手法ごとの Brier（設定どうしを比べるときは、この表の layer12 を見る）
    print("\n手法ごとの Brier スコア")
    print(f"{'quantity':17} {'scope':11} {'method':13} {'n':>8}  brier")
    for (q, s), methods in sorted(acc.items()):
        for m in sorted(methods):
            by_day = methods[m]
            n = sum(v[1] for v in by_day.values())
            print(f"{q:17} {s:11} {m:13} {n:8d}  {brier(by_day, by_day):.5f}")

    # 2. layer12 − 比較手法 の差と 95% 区間
    how = "週単位のブロック・ブートストラップ" if args.block == "week" else "日単位の復元抽出"
    print(f"\nlayer12 − 比較手法（95% 区間は{how}、{args.iterations} 回）")
    print(f"{'quantity':17} {'scope':11} {'比較手法':13} layer12   比較手法  差(layer12−比較)  95%区間              判定")
    for (q, s), methods in sorted(acc.items()):
        if "layer12" not in methods:
            continue
        for other in COMPARE:
            if other not in methods:
                continue
            days = sorted(set(methods["layer12"]) & set(methods[other]))
            L = to_blocks(methods["layer12"], days, args.block)
            O = to_blocks(methods[other], days, args.block)
            blocks = sorted(L)
            diff = brier(L, blocks) - brier(O, blocks)
            boots = []
            for _ in range(args.iterations):
                smp = [rng.choice(blocks) for _ in blocks]
                boots.append(brier(L, smp) - brier(O, smp))
            boots.sort()
            lo = boots[int(0.025 * args.iterations)]
            hi = boots[int(0.975 * args.iterations) - 1]
            verdict = "layer12 が良い" if hi < 0 else ("比較手法が良い" if lo > 0 else "差があるとは言えない")
            print(f"{q:17} {s:11} {other:13} {brier(L, blocks):.5f}  {brier(O, blocks):.5f}  {diff:+.5f}        [{lo:+.5f}, {hi:+.5f}]  {verdict}")

    # 3. 月ごと
    if args.by_month:
        print("\n月ごとの layer12 − 比較手法（区間なし）")
        months = sorted({d[:7] for d in all_days})
        print(f"{'quantity':17} {'scope':11} {'比較手法':13} " + " ".join(f"{m:>9}" for m in months))
        for (q, s), methods in sorted(acc.items()):
            if "layer12" not in methods:
                continue
            for other in COMPARE:
                if other not in methods:
                    continue
                L, O = methods["layer12"], methods[other]
                cells = []
                for mo in months:
                    ds = [d for d in O if d.startswith(mo) and d in L]
                    cells.append(f"{brier(L, ds) - brier(O, ds):+9.5f}" if ds else f"{'-':>9}")
                print(f"{q:17} {s:11} {other:13} " + " ".join(cells))

    zero = sorted(d for d, n in present.items() if n == 0)
    print(f"\n誰も在室しなかった評価日（閉室日の候補）: {len(zero)} 日")
    for d in zero:
        print(" ", d)


if __name__ == "__main__":
    main()
