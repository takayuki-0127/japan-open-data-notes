"""3200 画面の長さを「高さの合計÷列の数」で見込むと、10枚と100枚で、いちばん高い列の長さをそれぞれ何%短く見るのか？（段違いに並べる画面）

共通の場（場の種3189）の20,000通りを、いちばん低い列へ入れる決まりで3列に置き、枚数を10〜200枚に変える。
足りない高さ＝いちばん高い列−高さの合計÷列の数。短く見る割合＝足りない高さの合計÷いちばん高い列の合計。
場面の種（3200）は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, PLACE, stack, mean_band, ratio_band, gap_band, boot_band, q_inv, field_check, rounded, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空の場（段違いに並べる画面、乱数の種 3189）"
NN = (10, 20, 30, 50, 100, 200)
REMAKE = tuple(range(318901, 318906))


def short(H, k="low", c=3):
    """並びごとの 足りない高さ×列の数（整数のまま）と、いちばん高い列×列の数"""
    s = stack(H, PLACE[k](H, c), c)[1]; m = s.max(1)
    return c * m - s.sum(1), c * m


def row(name, n, a, b, c=3):
    p = [100 * x for x in ratio_band(a, b)]; d = mean_band(a / c); m = mean_band(b / c)
    return {"variant": name, "frames": n, "short_pct": p[0], "short_pct_lo": p[1], "short_pct_hi": p[2], "short_height": d[0], "short_height_lo": d[1],
            "short_height_hi": d[2], "length": m[0], "length_lo": m[1], "length_hi": m[2], "estimate": m[0] - d[0]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["%.6f" % v if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = make_field(frames=200); B = make_field(bend=2.0)

    Z = {n: short(G[:, :n]) for n in NN}; rows = [row("いちばん低い列へ入れる", n, *Z[n]) for n in NN]; out["by_frames"] = rows
    a, b = Z[10], Z[100]; f = lambda p, q, u, v: p / q / (u / v)
    out["times_10_over_100"] = list(boot_band(f, *a, *b)); out["diff_10_minus_100"] = [100 * x for x in gap_band(*a, *b)]
    out["short_height_10_minus_100"] = mean_band((a[0] - b[0]) / 3)
    out["parts"] = {"short_height_10_over_100": rows[0]["short_height"] / rows[4]["short_height"], "length_100_over_10": rows[4]["length"] / rows[0]["length"]}
    out["spread"] = {}
    for n in (10, 100):
        d, t = Z[n]; r = 100 * d / t
        out["spread"][str(n)] = {"short_height_q10_q50_q90": [float(q_inv(d, q)) / 3 for q in (.1, .5, .9)], "short_pct_q10_q50_q90": [float(q_inv(r, q)) for q in (.1, .5, .9)],
                                 "tenth_or_more_pct": [100 * x for x in mean_band(10 * d >= t)], "add125_minus_length": mean_band(125 - d / 3)}

    var = []
    for k, nm in (("turn", "順番に入れる"), ("small", "差を小さくする")): var += [row(nm, n, *short(G[:, :n], k)) for n in NN]
    for c in (2, 4, 6): var += [row("低い列へ・%d列" % c, n, *short(G[:, :n], "low", c), c) for n in (10, 100)]
    var += [row("低い列へ・低い枠が多い", n, *short(B[:, :n])) for n in (10, 100)]
    out["variants"] = var

    re = []
    for s in REMAKE:
        h = make_field(s); x, y = short(h[:, :10]), short(h)
        re.append({"seed": s, "pct_10": float(100 * x[0].sum() / x[1].sum()), "pct_100": float(100 * y[0].sum() / y[1].sum()),
                   "height_10": float(x[0].mean() / 3), "height_100": float(y[0].mean() / 3), "times": float(f(x[0].mean(), x[1].mean(), y[0].mean(), y[1].mean()))})
    out["remake"] = re
    with open(RES / "a3200_main.json", "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    wcsv(RES / "by_frames.csv", rows); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", re)
    wcsv(DATA / "first1000_sets.csv", [{"set": i + 1, "sum_10": int((a[1] - a[0])[i]), "length_10": int(a[1][i] // 3), "sum_100": int((b[1] - b[0])[i]), "length_100": int(b[1][i] // 3)} for i in range(1000)])

    # ---- 図1：足りない高さは同じ、割合は下がる ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); x = np.arange(len(NN))
    for ax, k, yl, tt, fm, top in ((axes[0], "short_height", "足りない高さの平均", "足りない高さは、枚数でほとんど変わらない", "%.1f", 125), (axes[1], "short_pct", "短く見る割合（%）", "短く見る割合は、枚数が増えるほど小さい", "%.2f%%", 12.5)):
        v = [r[k] for r in rows]; e = [[r[k] - r[k + "_lo"] for r in rows], [r[k + "_hi"] - r[k] for r in rows]]
        ax.bar(x, v, width=.62, color=LIGHT, edgecolor=INK, linewidth=.8, yerr=e, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for i, y in zip(x, v): ax.text(i, y + top * .02, fm % y, ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["%d枚" % n for n in NN]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt, fontsize=11.5)
    fig.tight_layout(); save(fig, "a3200_height_and_share.png", SRC + "。3列、いちばん低い列へ入れる決まり、20,000通り。縦の細い線は平均の幅")

    # ---- 図2：見込みと本当の長さ ----
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for y, n in ((1, 10), (0, 100)):
        r = rows[NN.index(n)]; ax.barh(y, r["estimate"], height=.5, color=BLUE, label="高さの合計÷3（見込み）" if y else None)
        ax.barh(y, r["short_height"], left=r["estimate"], height=.5, color=LIGHT, edgecolor=INK, lw=.8, label="足りない高さ" if y else None)
        ax.text(r["length"] + 90, y, "足りない高さ %.1f\n短く見る割合 %.2f%%" % (r["short_height"], r["short_pct"]), va="center", fontsize=9.5)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["10枚", "100枚"]); ax.set_xlim(0, 11200); ax.set_ylim(-.5, 1.9); ax.set_xlabel("画面の長さ（いちばん高い列の高さ）の平均")
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=9.5); ax.set_title("同じだけ足りなくても、長い画面では小さい割合になる")
    save(fig, "a3200_estimate_vs_length.png", SRC + "。3列、いちばん低い列へ入れる決まり、20,000通りの平均", y=-.06)

    # ---- 図3：決まりを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); S = {"いちばん低い列へ入れる": (rows, BLUE, "o"), "順番に入れる": (var[:6], ORANGE, "s"), "差を小さくする": (var[6:12], GREEN, "^")}
    for ax, k, yl, top in ((axes[0], "short_height", "足りない高さの平均", 680), (axes[1], "short_pct", "短く見る割合（%）", 21)):
        for nm in ("順番に入れる", "いちばん低い列へ入れる", "差を小さくする"):
            r, c, m = S[nm]; ax.plot(x, [q[k] for q in r], "-", marker=m, color=c, label=nm)
        ax.set_xticks(x); ax.set_xticklabels(["%d枚" % n for n in NN]); ax.set_ylim(0, top); ax.set_ylabel(yl)
    axes[0].legend(frameon=False, loc="upper left"); axes[0].set_title("順番に入れると、足りない高さが増えていく", fontsize=11.5); axes[1].set_title("順番に入れても、割合は小さくなる", fontsize=11.5)
    fig.tight_layout(); save(fig, "a3200_by_rule.png", SRC + "。3列、20,000通りの平均")


if __name__ == "__main__":
    main()
