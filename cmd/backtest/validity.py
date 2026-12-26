#!/usr/bin/env python3
"""最終的な予測が確率として信頼できるかを確かめる（評価実験 1〜5）。

使い方:
  python3 validity.py out                         # out/predictions.csv と out/times.csv を読む
  python3 validity.py out --from 2026-10-01 --to 2026-12-20

入力は cmd/backtest の出力。手法は layer12 だけを見る（--method で変えられる）。

  実験 1 較正      ECE、較正の傾きと切片、10 区間の較正表
  実験 2 識別      AUC、Brier の分解（較正のずれ・識別力・不確かさ）、改善率
                   （改善率の基準は、その日より前の評価日の、同じ時間帯の発生率を毎回言う予測。未来は使わない）
  実験 3 安定性    月・時間帯・来訪の多さ（r の 3 分位）・学習データの週数ごとの Brier と改善率
  実験 4 判定      もう来ない（0.05・0.1・0.2）、通知（0.3〜0.7）、board / schedule の下限
  実験 5 代表時刻  代表時刻と実際の時刻の差の絶対値（中央値・75 パーセンタイル）と、
                   25〜75 パーセンタイルの幅に実際の時刻が入った割合（50% に近いほど良い）・幅の長さ

成立スコアは、翌日（通知）では活動の確率そのもの（activity_*）になる。当日の board の
成立スコアは board_start / board_ongoing（各時間帯の H:00 の在室状況で補正したもの）で見る。

95% 区間は、評価日を週（月曜始まり）ごとにまとめて復元抽出して出す（既定 1000 回）。
最後に、評価実験計画の合格の基準（案）に照らした結果を出す。
標準ライブラリだけで動き、外部への通信はしない。
"""
import argparse
import csv
import datetime
import math
import os
import random
from collections import defaultdict

LOGIT_STEP = 0.05  # 較正の傾きは、logit(p) をこの幅でまとめてから回帰する
AUC_BINS = 1000    # AUC は p を 0.001 刻みでまとめて数える
CAL_BINS = 10
EPS = 1e-4  # logit を取るときに p をこの範囲に収める（0 や 1 ちょうどの予測が回帰を振り回さないように）

HOUR_BANDS = [("朝 8〜11", 8, 11), ("昼 11〜14", 11, 14), ("午後 14〜18", 14, 18), ("夜 18〜22", 18, 22)]
HISTORY_BANDS = [("〜4 週", 0, 4), ("5〜8 週", 5, 8), ("9〜16 週", 9, 16), ("17 週〜", 17, 10**9)]
NOSHOW_THRESHOLDS = [0.05, 0.1, 0.2]
NOTIFY_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
FLOORS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
TOP_N = 3
BOARD_HOURS = (11, 20)  # ダッシュボードに出る時間帯（11〜19 時）
# 実験 1〜3 で見る量（成立スコアも確率として見る）
PROB_QUANTITIES = ["presence", "activity_start", "activity_end", "activity_ongoing",
                   "noshow", "temporary_exit", "board_start", "board_ongoing"]
RANGE_TARGET = (0.4, 0.6)  # 25〜75 パーセンタイルの幅に入る割合の合格の範囲（理想は 0.5）


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", help="cmd/backtest の -out のディレクトリ")
    p.add_argument("--from", dest="date_from")
    p.add_argument("--to", dest="date_to")
    p.add_argument("--method", default="layer12")
    p.add_argument("--min-history-weeks", type=int, default=0,
                   help="学習データがこの週数以上の予測だけを見る（データの少ない対象を除いた結果を見るため）")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def week_of(date):
    d = datetime.date.fromisoformat(date)
    return (d - datetime.timedelta(days=d.weekday())).isoformat()


def clip(p):
    return min(1 - EPS, max(EPS, p))


def logit(p):
    p = clip(p)
    return math.log(p / (1 - p))


class Stats:
    """1 つのまとまり（週など）の十分統計量。足し合わせられる。"""

    def __init__(self):
        self.n = 0
        self.sp = 0.0  # Σp
        self.sy = 0    # Σy
        self.bs = 0.0  # Σ(p − y)²
        self.ref_n = 0
        self.ref_bs = 0.0  # 基準（過去の発生率）の Σ(b − y)²
        self.model_bs_on_ref = 0.0  # 基準がある行だけの Σ(p − y)²
        self.cal = [[0, 0.0, 0] for _ in range(CAL_BINS)]  # n, Σp, Σy
        self.pos = defaultdict(int)  # p のビン → y=1 の件数
        self.neg = defaultdict(int)
        self.lg = defaultdict(lambda: [0, 0])  # logit のビン → n, Σy

    def add(self, p, y, ref):
        self.n += 1
        self.sp += p
        self.sy += y
        e = (p - y) ** 2
        self.bs += e
        if ref is not None:
            self.ref_n += 1
            self.ref_bs += (ref - y) ** 2
            self.model_bs_on_ref += e
        b = min(CAL_BINS - 1, int(p * CAL_BINS))
        c = self.cal[b]
        c[0] += 1
        c[1] += p
        c[2] += y
        k = min(AUC_BINS, int(p * AUC_BINS))
        (self.pos if y else self.neg)[k] += 1
        g = self.lg[round(logit(p) / LOGIT_STEP)]
        g[0] += 1
        g[1] += y

    def merge(self, o):
        self.n += o.n
        self.sp += o.sp
        self.sy += o.sy
        self.bs += o.bs
        self.ref_n += o.ref_n
        self.ref_bs += o.ref_bs
        self.model_bs_on_ref += o.model_bs_on_ref
        for a, b in zip(self.cal, o.cal):
            a[0] += b[0]
            a[1] += b[1]
            a[2] += b[2]
        for k, v in o.pos.items():
            self.pos[k] += v
        for k, v in o.neg.items():
            self.neg[k] += v
        for k, v in o.lg.items():
            g = self.lg[k]
            g[0] += v[0]
            g[1] += v[1]


def combine(parts):
    s = Stats()
    for x in parts:
        s.merge(x)
    return s


def metrics(s):
    """Stats から指標を出す。"""
    if s.n == 0:
        return {}
    base = s.sy / s.n
    out = {"n": s.n, "base": base, "mean_pred": s.sp / s.n, "brier": s.bs / s.n}
    # 較正（ECE）と Brier の分解
    ece = rel = res = 0.0
    for n, sp, sy in s.cal:
        if n:
            mp, ob = sp / n, sy / n
            ece += n / s.n * abs(mp - ob)
            rel += n / s.n * (mp - ob) ** 2
            res += n / s.n * (ob - base) ** 2
    out.update(ece=ece, rel=rel, res=res, unc=base * (1 - base))
    # 改善率（過去の発生率を毎回言う予測と比べた Brier の減り方）
    out["bss"] = 1 - s.model_bs_on_ref / s.ref_bs if s.ref_bs > 0 else float("nan")
    # AUC（同点は 0.5）
    npos, nneg = s.sy, s.n - s.sy
    if npos and nneg:
        auc = 0.0
        neg_below = 0
        for k in range(AUC_BINS + 1):
            pk, nk = s.pos.get(k, 0), s.neg.get(k, 0)
            auc += pk * (neg_below + 0.5 * nk)
            neg_below += nk
        out["auc"] = auc / (npos * nneg)
    else:
        out["auc"] = float("nan")
    out["slope"], out["intercept"] = calibration_fit(s.lg)
    return out


def calibration_fit(lg):
    """y を logit(p) でロジスティック回帰したときの傾きと切片（理想は 1 と 0）。
    ニュートン法に、対数尤度が下がらないときの歩幅の半減を付けて安定させる。"""
    pts = [(k * LOGIT_STEP, n, y) for k, (n, y) in lg.items() if n]
    if len(pts) < 2 or all(y == 0 for _, _, y in pts) or all(y == n for _, n, y in pts):
        return float("nan"), float("nan")

    def loglik(a, b):
        ll = 0.0
        for x, n, y in pts:
            z = a + b * x
            # log(1 + e^z) を桁あふれなしで
            sp = z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
            ll += y * z - n * sp
        return ll

    a, b = 0.0, 1.0  # 切片、傾き
    ll = loglik(a, b)
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for x, n, y in pts:
            z = max(-30, min(30, a + b * x))
            q = 1 / (1 + math.exp(-z))
            w = n * q * (1 - q)
            ga += y - n * q
            gb += (y - n * q) * x
            haa += w
            hab += w * x
            hbb += w * x * x
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = 1.0
        while step > 1e-6:
            na, nb = a + step * da, b + step * db
            nll = loglik(na, nb)
            if nll >= ll - 1e-12:
                break
            step /= 2
        if step <= 1e-6:
            break
        a, b, prev, ll = na, nb, ll, nll
        if abs(ll - prev) < 1e-10:
            break
    if abs(b) > 20:  # ほぼ分離していて、傾きが定まらない
        return float("nan"), float("nan")
    return b, a


def bootstrap(weeks, keys, rng, iterations):
    """週ごとの Stats を復元抽出して、指標 keys の 95% 区間を返す。"""
    ws = list(weeks.values())
    if len(ws) < 2:
        return {k: (float("nan"), float("nan")) for k in keys}
    vals = {k: [] for k in keys}
    for _ in range(iterations):
        m = metrics(combine(rng.choice(ws) for _ in ws))
        for k in keys:
            v = m.get(k, float("nan"))
            if not math.isnan(v):
                vals[k].append(v)
    out = {}
    for k, v in vals.items():
        v.sort()
        out[k] = (v[int(0.025 * len(v))], v[max(0, int(0.975 * len(v)) - 1)]) if v else (float("nan"), float("nan"))
    return out


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def ci(c, nd=4):
    return f"[{fmt(c[0], nd)}, {fmt(c[1], nd)}]"


def load_predictions(path, method, date_from, date_to):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] != method:
                continue
            d = r["date"]
            if (date_from and d < date_from) or (date_to and d > date_to):
                continue
            rows.append((r["quantity"], r.get("scope", "all"), r["subject"], d, int(r["time"][:2]),
                         float(r["predicted"]), int(r["actual"]),
                         int(r["history_weeks"]) if r.get("history_weeks") not in (None, "") else -1,
                         float(r["rate"]) if r.get("rate") not in (None, "") else float("nan")))
    return rows


def past_base_rates(rows):
    """(量, 範囲, 時, 日付) → その日より前の評価日の、同じ時間帯（時）の発生率。最初の日は None。
    時間帯ごとにするのは、時刻による違いだけで改善率が高く出ないようにするため。"""
    by = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for q, s, _, d, h, _, y, _, _ in rows:
        x = by[(q, s, h)][d]
        x[0] += 1
        x[1] += y
    out = {}
    for key, per_day in by.items():
        n = y = 0
        for d in sorted(per_day):
            out[key + (d,)] = y / n if n else None
            n += per_day[d][0]
            y += per_day[d][1]
    return out


def rate_terciles(rows):
    """量ごとに、行の r の 3 分位の境目。"""
    rs = defaultdict(list)
    for q, s, _, _, _, _, _, _, r in rows:
        if not math.isnan(r):
            rs[q].append(r)
    out = {}
    for q, v in rs.items():
        v.sort()
        out[q] = (v[len(v) // 3], v[2 * len(v) // 3])
    return out


def section(title):
    print(f"\n## {title}\n")


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    rows = load_predictions(os.path.join(args.dir, "predictions.csv"), args.method, args.date_from, args.date_to)
    if args.min_history_weeks > 0:
        rows = [r for r in rows if r[7] >= args.min_history_weeks]
    if not rows:
        print("指定の期間・手法の予測がない")
        return
    dates = sorted({r[3] for r in rows})
    cond_note = f"、学習データ {args.min_history_weeks} 週以上だけ" if args.min_history_weeks > 0 else ""
    print(f"# 予測の妥当性（{args.method}、評価日 {dates[0]} 〜 {dates[-1]}、{len(dates)} 日、"
          f"{len({week_of(d) for d in dates})} 週{cond_note}）")
    base_rates = past_base_rates(rows)
    terciles = rate_terciles(rows)

    # 量 × 範囲 × 週、と条件ごとの Stats
    weekly = defaultdict(lambda: defaultdict(Stats))
    cond = defaultdict(lambda: defaultdict(lambda: defaultdict(Stats)))  # (q, s) → 条件名 → 値 → Stats
    for q, s, subj, d, h, p, y, hw, r in rows:
        if q not in PROB_QUANTITIES:
            continue
        ref = base_rates.get((q, s, h, d))
        weekly[(q, s)][week_of(d)].add(p, y, ref)
        c = cond[(q, s)]
        c["月"][d[:7]].add(p, y, ref)
        for name, lo, hi in HOUR_BANDS:
            if lo <= h < hi:
                c["時間帯"][name].add(p, y, ref)
        for name, lo, hi in HISTORY_BANDS:
            if lo <= hw <= hi:
                c["学習データの週数"][name].add(p, y, ref)
        if q in terciles and not math.isnan(r):
            t1, t2 = terciles[q]
            c["来訪・発生の多さ（r）"]["少" if r < t1 else ("中" if r < t2 else "多")].add(p, y, ref)

    results = {}
    section("実験 1・2：較正と識別")
    print("| 量 | 範囲 | n | 発生率 | 予測の平均 | Brier | 改善率 [95%] | ECE [95%] | 傾き [95%] | 切片 | AUC [95%] | 較正のずれ | 識別力 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key in sorted(weekly):
        m = metrics(combine(weekly[key].values()))
        b = bootstrap(weekly[key], ["bss", "ece", "slope", "auc"], rng, args.iterations)
        results[key] = (m, b)
        print(f"| {key[0]} | {key[1]} | {m['n']} | {fmt(m['base'])} | {fmt(m['mean_pred'])} | {fmt(m['brier'])} | "
              f"{fmt(m['bss'], 3)} {ci(b['bss'], 3)} | {fmt(m['ece'])} {ci(b['ece'])} | "
              f"{fmt(m['slope'], 2)} {ci(b['slope'], 2)} | {fmt(m['intercept'], 2)} | "
              f"{fmt(m['auc'], 3)} {ci(b['auc'], 3)} | {fmt(m['rel'], 5)} | {fmt(m['res'], 5)} |")

    section("実験 1：較正表（区間ごとの 予測の平均 / 実測 / 件数）")
    for key in sorted(weekly):
        s = combine(weekly[key].values())
        cells = []
        for i, (n, sp, sy) in enumerate(s.cal):
            if n:
                cells.append(f"{i / CAL_BINS:.1f}〜: {sp / n:.3f}/{sy / n:.3f}/{n}")
        print(f"- {key[0]} {key[1]}：" + "、".join(cells))

    section("実験 3：条件ごとの安定性（Brier / 改善率 / ECE / 件数）")
    for key in sorted(cond):
        print(f"### {key[0]} {key[1]}\n")
        for cname, groups in cond[key].items():
            cells = []
            order = sorted(groups) if cname == "月" else list(groups)
            for g in order:
                m = metrics(groups[g])
                cells.append(f"{g}：{fmt(m['brier'])} / {fmt(m['bss'], 3)} / {fmt(m['ece'])} / {m['n']}")
            print(f"- {cname}：" + "、".join(cells))
        print()

    pass_rows = []
    section("実験 4：もう来ない（これから来る確率がしきい値未満なら「もう来ない」）")
    nos = [(d, p, y) for q, s, _, d, h, p, y, _, _ in rows if q == "noshow"]
    if nos:
        print("| しきい値 | 判定した件数 | 誤判定率（判定後に来た割合）[95%] | 来なかった場面のうち判定できた割合 |")
        print("| --- | --- | --- | --- |")
        not_came = sum(1 for _, _, y in nos if y == 0)
        best = None
        for th in NOSHOW_THRESHOLDS:
            flagged = defaultdict(lambda: [0, 0])
            for d, p, y in nos:
                if p < th:
                    f = flagged[week_of(d)]
                    f[0] += 1
                    f[1] += y
            n = sum(v[0] for v in flagged.values())
            came = sum(v[1] for v in flagged.values())
            boots = []
            ws = list(flagged.values())
            for _ in range(args.iterations if ws else 0):
                smp = [rng.choice(ws) for _ in ws]
                sn = sum(x[0] for x in smp)
                if sn:
                    boots.append(sum(x[1] for x in smp) / sn)
            boots.sort()
            c = (boots[int(0.025 * len(boots))], boots[max(0, int(0.975 * len(boots)) - 1)]) if boots else (float("nan"),) * 2
            rate = came / n if n else float("nan")
            caught = (n - came) / not_came if not_came else float("nan")
            print(f"| {th} | {n} | {fmt(rate, 3)} {ci(c, 3)} | {fmt(caught, 3)} |")
            if n and rate <= 0.05:
                best = th
        pass_rows.append(("「もう来ない」の誤判定率が 5% 以下になるしきい値がある", best is not None,
                          f"最大の値：{best}" if best is not None else "なし"))

    section("実験 4：通知（翌日の成立スコア＝実施中の確率の、その日の最大がしきい値以上なら通知）")
    so = defaultdict(list)  # (scope, subject, date) → [(h, p, y)]
    for q, s, subj, d, h, p, y, _, _ in rows:
        if q == "activity_ongoing":
            so[(s, subj, d)].append((h, p, y))
    if so:
        nweeks = max(1, len({week_of(d) for d in dates}))
        print("| しきい値 | 通知する活動・日の数 | 1 週あたり | 適合率（最大の時間帯に行われた）| 適合率（しきい値以上の時間帯のどこかで行われた） |")
        print("| --- | --- | --- | --- | --- |")
        for th in NOTIFY_THRESHOLDS:
            n = hit_peak = hit_any = 0
            for hs in so.values():
                peak = max(hs, key=lambda x: x[1])
                if peak[1] >= th:
                    n += 1
                    hit_peak += peak[2]
                    hit_any += 1 if any(y for _, p, y in hs if p >= th) else 0
            print(f"| {th} | {n} | {n / nweeks:.1f} | {fmt(hit_peak / n if n else float('nan'), 3)} | "
                  f"{fmt(hit_any / n if n else float('nan'), 3)} |")
        print("\n通知の数は活動・グループごとの数。1 人に届く数は、その人が関心を持つ活動の数で変わる。")

    for q, title in (("board_start", "board（その時間帯に始まりそうな活動）"),
                     ("board_ongoing", "schedule（その時間帯に行われていそうな活動、当日）")):
        section(f"実験 4：{title}の下限（個別の活動は上位 {TOP_N} 件）")
        ind = defaultdict(list)  # (date, hour) → [(p, y, subject)]
        grp = []  # (scope, p, y)
        grp_days = []  # (date, hour, scope, p, y)
        for qq, s, subj, d, h, p, y, _, _ in rows:
            if qq != q:
                continue
            if s == "individual":
                ind[(d, h)].append((p, y, subj))
            else:
                grp.append((s, p, y))
                grp_days.append((d, h, s, p, y))
        if not ind and not grp:
            print("データなし（活動の関心者のデータが読めていない）")
            continue
        print("| 下限 | 1 時間あたりの表示数（個別） | 適合率（個別） | 表示した時間帯の割合（遊び） | 適合率（遊び） | 適合率（Switch） | 適合率（ボドゲ） |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        daily_rows = []
        lo_h, hi_h = (BOARD_HOURS if q == "board_start" else (0, 24))
        ndays = len({d for (d, _h) in ind} | {d for d, *_ in grp_days})
        for fl in FLOORS:
            day_ind = defaultdict(int)
            day_act = defaultdict(set)
            for (d, h), items in ind.items():
                if lo_h <= h < hi_h:
                    top = sorted([x for x in items if x[0] >= fl and x[0] > 0], key=lambda x: -x[0])[:TOP_N]
                    day_ind[d] += len(top)
                    for x in top:
                        day_act[d].add(x[2])
            gcount = defaultdict(int)
            for d, h, g, p, y in grp_days:
                if lo_h <= h < hi_h and p >= fl and p > 0:
                    gcount[g] += 1
            n = max(1, ndays)
            daily_rows.append((fl, sum(day_ind.values()) / n, sum(len(v) for v in day_act.values()) / n,
                               sum(1 for d in {d for d in day_ind} if day_ind[d] > 0) / n,
                               gcount["遊び"] / n, gcount["Switch"] / n, gcount["ボドゲ"] / n))

            shown = hit = 0
            for items in ind.values():
                top = sorted([x for x in items if x[0] >= fl and x[0] > 0], key=lambda x: -x[0])[:TOP_N]
                shown += len(top)
                hit += sum(x[1] for x in top)
            cells = []
            for g in ("遊び", "Switch", "ボドゲ"):
                gs = [(p, y) for s, p, y in grp if s == g]
                sel = [y for p, y in gs if p >= fl and p > 0]
                cells.append((len(sel) / len(gs) if gs else float("nan"), sum(sel) / len(sel) if sel else float("nan")))
            print(f"| {fl} | {shown / max(1, len(ind)):.2f} | {fmt(hit / shown if shown else float('nan'), 3)} | "
                  f"{fmt(cells[0][0], 3)} | {fmt(cells[0][1], 3)} | {fmt(cells[1][1], 3)} | {fmt(cells[2][1], 3)} |")
        span = f"{lo_h}〜{hi_h - 1} 時" if q == "board_start" else "評価した時間帯すべて"
        print(f"\n1 日あたり（{span}、{ndays} 日の平均）\n")
        print("| 下限 | 個別の活動の表示（延べ、時間帯 × 活動） | 表示された個別の活動の種類 | 個別の活動が 1 つでも出た日の割合 | 遊びが出た時間帯 | Switch が出た時間帯 | ボドゲが出た時間帯 |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for fl, a1, a2, a3, g1, g2, g3 in daily_rows:
            print(f"| {fl} | {a1:.2f} | {a2:.2f} | {a3:.2f} | {g1:.2f} | {g2:.2f} | {g3:.2f} |")

    section("実験 5：代表時刻と幅（実際の最初の入室・最後の退室と比べる）")
    tpath = os.path.join(args.dir, "times.csv")
    if os.path.exists(tpath):
        by = defaultdict(lambda: defaultdict(list))  # kind → week → [(abs err, in range, width)]
        has_range = False
        with open(tpath, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                d = r["date"]
                if (args.date_from and d < args.date_from) or (args.date_to and d > args.date_to):
                    continue
                a = float(r["actual_min"])
                lo, hi = r.get("predicted_lo_min"), r.get("predicted_hi_min")
                if lo not in (None, "") and hi not in (None, ""):
                    has_range = True
                    lo, hi = float(lo), float(hi)
                    inside, width = (1 if lo <= a <= hi else 0), hi - lo
                else:
                    inside, width = None, None
                by[r["kind"]][week_of(d)].append((abs(float(r["predicted_min"]) - a), inside, width))

        def boot(ws, stat):
            vals = []
            for _ in range(args.iterations):
                smp = [x for w in (rng.choice(ws) for _ in ws) for x in w]
                v = stat(smp)
                if v is not None:
                    vals.append(v)
            vals.sort()
            return (vals[int(0.025 * len(vals))], vals[max(0, int(0.975 * len(vals)) - 1)]) if vals else (float("nan"),) * 2

        def median(v):
            v = sorted(v)
            return v[len(v) // 2] if v else None

        print("| 種類 | 件数 | 代表時刻との差の中央値 [95%] | 差の 75 パーセンタイル | 幅に入った割合 [95%] | 幅の長さの中央値 [95%] |")
        print("| --- | --- | --- | --- | --- | --- |")
        for kind in ("visit", "departure"):
            weeks = by.get(kind)
            if not weeks:
                continue
            ws = list(weeks.values())
            allx = [x for w in ws for x in w]
            errs = sorted(x[0] for x in allx)
            p75 = errs[int(0.75 * (len(errs) - 1))]
            c_err = boot(ws, lambda smp: median([x[0] for x in smp]))
            cover = width = None
            c_cov = c_wid = (float("nan"),) * 2
            if has_range:
                cover = sum(x[1] for x in allx) / len(allx)
                width = median([x[2] for x in allx])
                c_cov = boot(ws, lambda smp: sum(x[1] for x in smp) / len(smp) if smp else None)
                c_wid = boot(ws, lambda smp: median([x[2] for x in smp]))
                pass_rows.append((f"代表時刻の幅（{'来訪' if kind == 'visit' else '退室'}）：幅に入った割合の 95% 区間が "
                                  f"{RANGE_TARGET[0]}〜{RANGE_TARGET[1]} に入る",
                                  c_cov[0] >= RANGE_TARGET[0] and c_cov[1] <= RANGE_TARGET[1], f"{fmt(cover, 3)} {ci(c_cov, 3)}"))
            print(f"| {'来訪' if kind == 'visit' else '退室'} | {len(allx)} | {median(errs):.0f} [{c_err[0]:.0f}, {c_err[1]:.0f}] | {p75:.0f} | "
                  f"{fmt(cover, 3)} {ci(c_cov, 3)} | {fmt(width, 0)} {ci(c_wid, 0)} |")
        if not has_range:
            print("\ntimes.csv に幅の列がない（検証コマンドが古い）")
        print("\n幅は来る日の時刻の分布の 25〜75 パーセンタイル。「来る日の半分は、この間に来る（帰る）」という意味なので、入った割合は 0.5 が理想。")
    else:
        print("times.csv がない（検証コマンドが古い）")

    section("合格の基準（案）")
    for key in sorted(results):
        m, b = results[key]
        pass_rows.append((f"{key[0]} {key[1]}：改善率が正で、95% 区間が 0 を含まない", b["bss"][0] > 0,
                          f"{fmt(m['bss'], 3)} {ci(b['bss'], 3)}"))
        lo, hi = b["slope"]
        pass_rows.append((f"{key[0]} {key[1]}：較正の傾きの 95% 区間が 0.8〜1.2 に入る",
                          not math.isnan(lo) and lo >= 0.8 and hi <= 1.2, f"{fmt(m['slope'], 2)} {ci(b['slope'], 2)}"))
        s = combine(weekly[key].values())
        bad = [f"{i / CAL_BINS:.1f}〜" for i, (n, sp, sy) in enumerate(s.cal) if n >= 100 and abs(sp / n - sy / n) > 0.1]
        pass_rows.append((f"{key[0]} {key[1]}：件数 100 以上の較正の区間で、予測の平均と実測の差が 0.1 以内", not bad,
                          "外れた区間：" + "、".join(bad) if bad else "すべて 0.1 以内"))
        neg = [f"{c}={g}" for c, gs in cond[key].items() if c in ("月", "学習データの週数")
               for g, st in gs.items() if metrics(st).get("bss", 0) < 0]
        pass_rows.append((f"{key[0]} {key[1]}：月ごと・学習データの週数ごとに、改善率が負の条件がない", not neg,
                          "負：" + "、".join(neg) if neg else "なし"))
    print("| 基準 | 判定 | 値 |")
    print("| --- | --- | --- |")
    for name, ok, val in pass_rows:
        print(f"| {name} | {'満たす' if ok else '満たさない'} | {val} |")


if __name__ == "__main__":
    main()
