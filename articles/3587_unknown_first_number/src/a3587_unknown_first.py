"""3587 番号が1から始まると分かっているときと、始まりの番号が分からないときとで、見込みの外れを同じにするには、見る札の枚数を何倍にするのか？（通し番号）

共通の場（場の種3585）の見えた番号をそのまま使う。分かっているときは最大から直した見込み、分からないときは幅から直した見込み。
この場面だけの乱数は引かない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, field_check, rounded, FIELD_EXPECTED, TOTAL, from_max, from_width, miss, mean_band,
                    round_half_up, RES, DATA, save, BLUE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3587）。番号札2,000枚の架空の場（乱数の種 3585）、100,000回"
REDO = range(358501, 358506)
CARDS = range(2, 41)
BASE = (3, 5, 10, 20)


def r4(v): return round_half_up(v, 4)
def P(v): return [r4(100 * t) for t in mean_band(v)]


def curve(x, est, ns=CARDS, total=TOTAL):
    return {n: float(100 * miss(est(x[:, :n]), total).mean()) for n in ns}


def cross(c, target):
    """外れの曲線 c（枚数→外れ）が target まで下がる枚数。枚数の間はまっすぐ結ぶ"""
    ns = sorted(c)
    for a, b in zip(ns, ns[1:]):
        if c[a] > target >= c[b]:
            return a + (c[a] - target) / (c[a] - c[b]) * (b - a)
    return None


def times(x, total=TOTAL, base=BASE):
    known, unknown = curve(x, from_max, total=total), curve(x, from_width, total=total); o = {}
    for n in base:
        t = cross(unknown, known[n]); o[str(n)] = {"known_miss_pct": r4(known[n]), "unknown_same_cards_miss_pct": r4(unknown[n]), "need_cards": r4(t), "times": r4(t / n)}
    return o, known, unknown


def known_by_sum(n, total=TOTAL, shift=0):
    """計算：最大から直した見込みの外れ（%）。最大がそれぞれの番号になる割合を掛けて、全部の番号を足す。shift は始まりを後ろへずらした数"""
    v = np.arange(0, total + 1, dtype=float); c = np.ones(total + 1)
    for i in range(n): c *= np.clip(v - i, 0, None) / (total - i)
    top = np.arange(1, total + 1) + shift
    return float(100 * (np.diff(c) * np.abs(top * (1 + 1 / n) - 1 - total)).sum() / total)


def unknown_by_sum(n, total=TOTAL):
    """計算：幅から直した見込みの外れ（%）。幅が r になる割合は、（全体−r）×「間の r−1 枚から n−2 枚を選ぶ数」÷「全体から n 枚を選ぶ数」"""
    f = np.concatenate([[0.], np.cumsum(np.log(np.arange(1, total + 1)))]); r = np.arange(n - 1, total)      # f[k]：1〜k を掛けた数の対数
    p = np.exp(np.log(total - r) + f[r - 1] - f[n - 2] - f[r - n + 1] - f[total] + f[n] + f[total - n]); assert abs(p.sum() - 1) < 1e-8
    return float(100 * (p * np.abs(r * (n + 1) / (n - 1) - 1 - total)).sum() / total)


def times_by_sum(total=TOTAL, base=BASE):
    c = {n: unknown_by_sum(n, total) for n in CARDS}; o = {}
    for n in base:
        k = known_by_sum(n, total); t = cross(c, k); o[str(n)] = {"known_miss_pct": r4(k), "unknown_same_cards_miss_pct": r4(c[n]), "need_cards": r4(t), "times": r4(t / n)}
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    x = draw_field(); t, known, unknown = times(x); out["times"] = t
    k10 = miss(from_max(x[:, :10])); out["known10_miss_pct"] = P(k10)
    out["unknown_miss_pct"] = {str(n): P(miss(from_width(x[:, :n]))) for n in (10, 14, 15, 16, 17, 20)}
    out["paired_unknown_minus_known10_pt"] = {str(n): P(miss(from_width(x[:, :n])) - k10) for n in (10, 15, 16)}
    out["width_nearer_n10_pct"] = P(miss(from_width(x[:, :10])) < k10 - 1e-12)
    out["mean_over_n10_pct"] = {"from_max": P(from_max(x[:, :10]) / TOTAL - 1), "from_width": P(from_width(x[:, :10]) / TOTAL - 1)}
    wcsv(DATA / "miss_by_cards.csv", [{"cards": n, "known_start_miss_pct": r4(known[n]), "unknown_start_miss_pct": r4(unknown[n])} for n in CARDS])

    redo = []
    for s in REDO:
        d, _, _ = times(draw_field(s)); redo.append({"seed": s, **{f"times_{n}": d[str(n)]["times"] for n in BASE}, "need_cards_10": d["10"]["need_cards"], "known10_miss_pct": d["10"]["known_miss_pct"], "unknown10_miss_pct": d["10"]["unknown_same_cards_miss_pct"]})
    out["remake"] = {"runs": redo, "range": {k: [min(r[k] for r in redo), max(r[k] for r in redo)] for k in redo[0] if k != "seed"}}
    out["totals"] = {str(N): times(draw_field(total=N), N, (10,))[0]["10"] for N in (500, 10000)}

    # 始まりが1番でないのに1番からと思いこむ（札は同じ2,000枚で、番号だけが後ろへずれる）
    a, w = x[:, :10], miss(from_width(x[:, :10])); rows = []
    for s in (1, 51, 101, 147, 148, 201, 301, 501):
        y = a + s - 1; m = miss(from_max(y)); assert np.array_equal(miss(from_width(y)), w)     # 幅からの見込みは、始まりが何番でも同じ
        rows.append({"start": s, "over_pct": P(from_max(y) / TOTAL - 1), "miss_pct": P(m), "minus_width_miss_pt": P(m - w), "nearer_than_width_pct": P(m < w - 1e-12)})
    out["think_1"] = rows
    out["think_1_switch_start"] = next(s for s in range(1, 1001) if miss(from_max(a + s - 1)).mean() > w.mean())
    sweep = [{"start": s, "think1_miss_pct": r4(100 * miss(from_max(a + s - 1)).mean()), "width_miss_pct": r4(100 * w.mean())} for s in range(1, 502, 10)]
    wcsv(DATA / "start_sweep.csv", sweep)
    wcsv(RES / "think_1.csv", [{"start": r["start"], "over_pct": r["over_pct"][0], "miss_pct": r["miss_pct"][0], "miss_low": r["miss_pct"][1], "miss_high": r["miss_pct"][2], "nearer_than_width_pct": r["nearer_than_width_pct"][0]} for r in rows])
    sw = []
    for sd in REDO:
        z = draw_field(sd)[:, :10]; wz = miss(from_width(z)).mean(); sw.append(next(s for s in range(100, 301) if miss(from_max(z + s - 1)).mean() > wz))
    out["think_1_switch_remake"] = sw
    # 計算：全部の番号を足した値（くり返しを使わない）
    out["by_sum"] = {"times": times_by_sum(), "totals": {str(N): times_by_sum(N, (10,))["10"] for N in (500, 10000)}, "unknown_miss_pct": {str(n): r4(unknown_by_sum(n)) for n in (10, 15, 16)},
                     "think_1_miss_pct": {str(s): r4(known_by_sum(10, shift=s - 1)) for s in (1, 51, 101, 147, 148, 201, 301, 501)}, "think_1_switch_start": next(s for s in range(1, 1001) if known_by_sum(10, shift=s - 1) > unknown_by_sum(10))}

    # ---- 図1：枚数と外れ ----
    ns = np.arange(4, 31); fig, ax = plt.subplots(figsize=(8.8, 4.6)); lv, need = known[10], t["10"]["need_cards"]
    ax.plot(ns, [known[n] for n in ns], color=BLUE, lw=2, marker="o", ms=4, label="1から始まると分かっている（最大から直した見込み）")
    ax.plot(ns, [unknown[n] for n in ns], color=GREEN, lw=2, marker="o", ms=4, label="始まりが分からない（幅から直した見込み）")
    ax.plot([10, need], [lv, lv], color=INK, lw=1.2, ls="--"); ax.plot([10, 10], [0, lv], color=INK, lw=.8, ls=":"); ax.plot([need, need], [0, lv], color=INK, lw=.8, ls=":")
    ax.annotate(f"同じ外れ {lv:.2f}% になるのは\n10枚と {need:.1f}枚（{t['10']['times']:.2f}倍）", (need, lv), xytext=(17.5, 11.2), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlim(3.5, 30.5); ax.set_ylim(0, None); ax.set_xlabel("見えた札の枚数"); ax.set_ylabel("外れの平均（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("始まりが分からないと、同じ外れにするのに約1.5倍の札が要る")
    save(fig, "a3587_miss_by_cards.png", SRC)

    # ---- 図2：もとの枚数と倍 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2)); v = [t[str(n)]["times"] for n in BASE]
    ax.bar(range(4), v, width=.55, color=GREEN, label="主な場")
    for i, n in enumerate(BASE):
        ax.plot(i + np.linspace(-.16, .16, 5), [r[f"times_{n}"] for r in redo], "o", color=GRAY, ms=5, mec="white", mew=.5, label="作り直し5通り" if i == 0 else None)
        ax.text(i, v[i] + .06, f"{v[i]:.2f}倍", ha="center", fontsize=10)
    ax.axhline(1, color=INK, lw=.8, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}枚" for n in BASE]); ax.set_ylim(0, 2.25)
    ax.set_xlabel("始まりが分かっているときに見る枚数"); ax.set_ylabel("始まりが分からないときに要る枚数（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("何倍かは、もとの枚数が少ないほど大きい")
    save(fig, "a3587_times.png", SRC)

    # ---- 図3：1からと思いこむ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); xs = [r["start"] for r in sweep]; c = out["think_1_switch_start"]
    ax.plot(xs, [r["think1_miss_pct"] for r in sweep], color=BLUE, lw=2.2, label="1からと思いこんで、最大から直す"); ax.plot(xs, [r["width_miss_pct"] for r in sweep], color=GREEN, lw=2.2, label="始まりを使わず、幅から直す")
    ax.axvline(c, color=INK, lw=.9, ls=":"); ax.text(c + 6, 2, f"{c}番から先は\n幅から直すほうが外れが小さい", fontsize=9.5)
    ax.set_xlim(1, 501); ax.set_ylim(0, None); ax.set_xlabel("本当の始まりの番号"); ax.set_ylabel("外れの平均（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("思いこみのずれが小さいうちは、1からと置いたほうが外れは小さい（10枚）")
    save(fig, "a3587_think_1.png", SRC + "。札は2,000枚のまま、番号だけを後ろへずらした")
    (RES / "a3587_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
