#!/usr/bin/env python3
"""システムの運用の前後で、活動の頻度・時間と在室が変わったかを比べる。

使い方:
  python3 effect.py <dir> --change 2026-08-03 [--prev <前年の dir>]

<dir> は cmd/backtest の -out（predictions.csv があるもの）。運用の前後を両方含む
期間で回しておく（例：-from 2026-02-02 -to 2026-12-25 -methods layer12）。

比べるもの（どれも評価した時間帯 8〜22 時の、開室日 1 日あたり）:
  在室（人・時間）、来た人の数、遊び・Switch・ボドゲの実施中（時間）、遊びの開始（回）、
  個別の活動の開始（回）、遊びが行われた日の割合、在室あたりの遊び（10 人・時間あたり）、
  遊びの実施中の「実際 − 予測」（予測は、その日より前のデータだけで作ったもの）

- 差の 95% 区間は、前後それぞれの期間で評価日を週ごとにまとめて復元抽出して出す。
- 実施中は「その 1 時間に 20 分以上続けて行われた」時間帯の数なので、分単位の長さではない。
- 前後の差には、季節（夏休み・学期）や在籍者の入れ替わりの影響も入る。在室あたりの値と、
  --prev（前年の同じ期間を回した dir）による在室の季節の比較で、その影響を見る。
- 「実際 − 予測」は、予測が運用前のやり方を学んでいるとき、運用で活動が増えれば正に出る。
  ただし予測は新しい週ほど重く学び直すので、効果が続くと 0 に戻っていく。

標準ライブラリだけで動き、外部への通信はしない。
"""
import argparse
import csv
import datetime
import os
import random
from collections import defaultdict

GROUPS = ("遊び", "Switch", "ボドゲ")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--change", required=True, help="運用を始めた日 YYYY-MM-DD（この日から後）")
    p.add_argument("--prev", help="前年の同じ時期を回した dir（在室の季節の比較に使う）")
    p.add_argument("--method", default="layer12")
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weekly", help="週ごとの値を書き出す CSV（グラフ用）")
    return p.parse_args()


def week_of(d):
    x = datetime.date.fromisoformat(d)
    return (x - datetime.timedelta(days=x.weekday())).isoformat()


def new_day():
    return defaultdict(float)


def load(path, method):
    """日付 → 指標の合計。"""
    days = defaultdict(new_day)
    present = defaultdict(set)
    with open(os.path.join(path, "predictions.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] != method:
                continue
            d, q, s = r["date"], r["quantity"], r.get("scope", "all")
            y, p = int(r["actual"]), float(r["predicted"])
            day = days[d]
            day["_seen"] = 1
            if q == "presence":
                # 在室は 10 分ごとの 1 件（1/6 時間）
                day["presence_rows"] += y
                if y:
                    present[d].add(r["subject"])
            elif q == "activity_ongoing" and s in GROUPS:
                day[f"ongoing:{s}"] += y
                if s == "遊び":
                    day["pred:遊び"] += p
            elif q == "activity_start" and s == "遊び":
                day["start:遊び"] += y
            elif q == "activity_start" and s == "individual":
                day["start:individual"] += y
    for d, day in days.items():
        day["people"] = len(present[d])
    return days, present


def metrics(days, dates):
    """日付の集まり → 指標（1 日あたり）。"""
    n = len(dates)
    if n == 0:
        return None
    tot = defaultdict(float)
    play_days = 0
    for d in dates:
        day = days[d]
        tot["在室（人・時間）"] += day["presence_rows"] / 6
        tot["来た人の数"] += day["people"]
        for g in GROUPS:
            tot[f"{g}の実施中（時間）"] += day[f"ongoing:{g}"]
        tot["遊びの開始（回）"] += day["start:遊び"]
        tot["個別の活動の開始（回）"] += day["start:individual"]
        tot["遊びの実施中の 実際 − 予測（時間）"] += day["ongoing:遊び"] - day["pred:遊び"]
        play_days += 1 if day["ongoing:遊び"] > 0 else 0
    out = {k: v / n for k, v in tot.items()}
    out["遊びが行われた日の割合"] = play_days / n
    out["在室 10 人・時間あたりの遊び（時間）"] = (
        10 * tot["遊びの実施中（時間）"] / tot["在室（人・時間）"] if tot["在室（人・時間）"] else float("nan"))
    return out


ORDER = ["在室（人・時間）", "来た人の数", "遊びの実施中（時間）", "Switchの実施中（時間）", "ボドゲの実施中（時間）",
         "遊びの開始（回）", "個別の活動の開始（回）", "遊びが行われた日の割合", "在室 10 人・時間あたりの遊び（時間）",
         "遊びの実施中の 実際 − 予測（時間）"]


def by_week(dates):
    w = defaultdict(list)
    for d in dates:
        w[week_of(d)].append(d)
    return list(w.values())


def boot_diff(days, before, after, iters, rng):
    wb, wa = by_week(before), by_week(after)
    res = defaultdict(list)
    for _ in range(iters):
        sb = [d for w in (rng.choice(wb) for _ in wb) for d in w]
        sa = [d for w in (rng.choice(wa) for _ in wa) for d in w]
        mb, ma = metrics(days, sb), metrics(days, sa)
        for k in ORDER:
            res[k].append(ma[k] - mb[k])
    ci = {}
    for k, v in res.items():
        v.sort()
        ci[k] = (v[int(0.025 * len(v))], v[max(0, int(0.975 * len(v)) - 1)])
    return ci


def fmt(x, nd=2):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    days, _ = load(args.dir, args.method)
    dates = sorted(d for d in days if days[d]["_seen"])
    before = [d for d in dates if d < args.change]
    after = [d for d in dates if d >= args.change]
    if not before or not after:
        print("運用の前か後に評価日がない（-from / -to と --change を確かめる）")
        return
    mb, ma = metrics(days, before), metrics(days, after)
    ci = boot_diff(days, before, after, args.iterations, rng)

    print(f"# システムの運用の前後の比較（運用開始 {args.change}）\n")
    print(f"- 運用前：{before[0]} 〜 {before[-1]}（開室日 {len(before)} 日、{len(by_week(before))} 週）")
    print(f"- 運用後：{after[0]} 〜 {after[-1]}（開室日 {len(after)} 日、{len(by_week(after))} 週）")
    print("- 値は評価した時間帯（既定 8〜22 時）の、開室日 1 日あたり。区間は週単位のブロック・ブートストラップ\n")
    print("| 指標 | 運用前 | 運用後 | 差（後 − 前）[95%] | 判定 |")
    print("| --- | --- | --- | --- | --- |")
    for k in ORDER:
        lo, hi = ci[k]
        judge = "増えた" if lo > 0 else ("減った" if hi < 0 else "差があるとは言えない")
        nd = 3 if "割合" in k or "あたり" in k else 2
        print(f"| {k} | {fmt(mb[k], nd)} | {fmt(ma[k], nd)} | {fmt(ma[k] - mb[k], nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}] | {judge} |")

    print("\n## 月ごと（開室日 1 日あたり、区間なし）\n")
    months = sorted({d[:7] for d in dates})
    keys = ["在室（人・時間）", "遊びの実施中（時間）", "遊びの開始（回）", "個別の活動の開始（回）",
            "在室 10 人・時間あたりの遊び（時間）", "遊びの実施中の 実際 − 予測（時間）"]
    print("| 月 | 開室日 | " + " | ".join(keys) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in keys) + " |")
    for m in months:
        md = [d for d in dates if d.startswith(m)]
        mm = metrics(days, md)
        mark = "（運用）" if m >= args.change[:7] else ""
        print(f"| {m}{mark} | {len(md)} | " + " | ".join(fmt(mm[k], 3 if 'あたり' in k else 2) for k in keys) + " |")

    if args.prev:
        print("\n## 在室の季節の比較（前年の同じ時期）\n")
        pdays, _ = load(args.prev, args.method)
        pdates = sorted(d for d in pdays if pdays[d]["_seen"])
        cm = args.change[5:]  # MM-DD
        pb = [d for d in pdates if d[5:] < cm]
        pa = [d for d in pdates if d[5:] >= cm]
        if pb and pa:
            k = "在室（人・時間）"
            yb, ya = metrics(pdays, pb)[k], metrics(pdays, pa)[k]
            print(f"| 年 | {cm} より前 | {cm} から後 | 後 ÷ 前 |")
            print("| --- | --- | --- | --- |")
            print(f"| 前年（{pdates[0][:4]}） | {fmt(yb)} | {fmt(ya)} | {fmt(ya / yb if yb else None, 3)} |")
            print(f"| 今年（{dates[0][:4]}） | {fmt(mb[k])} | {fmt(ma[k])} | {fmt(ma[k] / mb[k] if mb[k] else None, 3)} |")
            print("\n前年も同じくらい変わっていれば、在室の変化は季節によるものと考えられる。")
        else:
            print("前年の dir に、比べられる日がない")

    if args.weekly:
        with open(args.weekly, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["week", "open_days", "period"] + ORDER)
            for ws in sorted(by_week(dates), key=lambda x: x[0]):
                mm = metrics(days, ws)
                w.writerow([week_of(ws[0]), len(ws), "after" if ws[0] >= args.change else "before"]
                           + [f"{mm[k]:.4f}" for k in ORDER])
        print(f"\n週ごとの値：{args.weekly}")

    print("\n読み方の注意：運用の前後の差には、季節（夏休み・学期）や在籍者の入れ替わりの影響も入る。"
          "対照群がないので、差がシステムの効果だとは言い切れない。")


if __name__ == "__main__":
    main()
