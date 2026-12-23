"""3197 列を2列から6列に増やすと、いちばん下に残る空きが画面全体に占める割合は何%から何%に増えるのか？（段違いに並べる画面）

共通の場（場の種3189）の20,000通りの並びを、いちばん低い列へ入れる決まりで2〜6列に置く。
空き＝列の数×いちばん高い列−枠の高さの合計。画面全体＝列の数×いちばん高い列。割合は合計どうしの割り算。
場面の種（3197）は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, PLACE, stack, gap, mean_band, ratio_band, boot_band, field_check, rounded, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空の場（段違いに並べる画面、乱数の種 3189）"
NC = (2, 3, 4, 5, 6)
REMAKE = tuple(range(318901, 318906))


def columns(H, k, c):
    return stack(H, PLACE[k](H, c), c)[1]


def left(H, k="low", c=3):
    """いちばん下に残る空きと画面全体（どちらも列の幅を1とした広さ）"""
    s = columns(H, k, c); m = s.max(1)
    return c * m - s.sum(1), c * m


def pct(a, b):
    return [100 * x for x in ratio_band(a, b)]


def times(a, b, x, y):
    return list(boot_band(lambda p, q, u, v: p / q / (u / v), a, b, x, y))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["%.6f" % v if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = make_field(frames=200); H = G[:, :100]

    # ---- 主な比べ：100枚、いちばん低い列へ ----
    L = {c: left(H, "low", c) for c in NC}; main_rows = []
    for c in NC:
        a, b = L[c]; r = pct(a, b); h = mean_band(a / c); m = mean_band(b / c); g = mean_band(gap(columns(H, "low", c)))
        main_rows.append({"cols": c, "empty_pct": r[0], "empty_pct_lo": r[1], "empty_pct_hi": r[2], "empty_height_per_col": h[0],
                          "empty_height_lo": h[1], "empty_height_hi": h[2], "length": m[0], "length_lo": m[1], "length_hi": m[2], "col_gap": g[0]})
    out["main"] = main_rows
    out["times_6_over_2"] = times(*L[6], *L[2])
    out["parts_6_over_2"] = {"empty_height": main_rows[4]["empty_height_per_col"] / main_rows[0]["empty_height_per_col"],
                             "length_2_over_6": main_rows[0]["length"] / main_rows[4]["length"]}
    out["sets_6_larger_pct"] = float(100 * np.mean(L[6][0] / L[6][1] > L[2][0] / L[2][1]))

    # ---- 確かめ ----
    B = make_field(bend=2.0); var = []
    def add(name, fn):
        z = {c: fn(c) for c in NC}; t = times(*z[6], *z[2])
        d = {"variant": name}
        for c in NC:
            d["c%d" % c], d["c%d_lo" % c], d["c%d_hi" % c] = pct(*z[c])
        d["times_6_over_2"], d["times_lo"], d["times_hi"] = t; var.append(d)
    add("低い列・100枚", lambda c: L[c])
    add("低い列・30枚", lambda c: left(H[:, :30], "low", c))
    add("低い列・10枚", lambda c: left(H[:, :10], "low", c))
    add("低い列・1列20枚（40〜120枚）", lambda c: left(G[:, :20 * c], "low", c))
    add("低い列・100枚・低い枠が多い", lambda c: left(B, "low", c))
    add("順番・100枚", lambda c: left(H, "turn", c))
    add("差を小さく・100枚", lambda c: left(H, "small", c))
    add("差を小さく・30枚", lambda c: left(H[:, :30], "small", c))
    out["variants"] = var
    out["same_count_empty_height"] = {str(c): mean_band(left(G[:, :20 * c], "low", c)[0] / c)[0] for c in NC}

    # ---- 作り直し5通り ----
    re = []
    for s in REMAKE:
        h = make_field(s); z = {c: left(h, "low", c) for c in NC}
        re.append(dict({"seed": s}, **{"c%d" % c: pct(*z[c])[0] for c in NC},
                       times_6_over_2=float(z[6][0].sum() / z[6][1].sum() / (z[2][0].sum() / z[2][1].sum()))))
    out["remake"] = re
    with open(RES / "a3197_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_columns.csv", main_rows); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", re)
    wcsv(DATA / "first1000_sets.csv", [dict({"set": i + 1}, **{"empty_%dcol" % c: int(L[c][0][i]) for c in NC},
                                            **{"length_%dcol" % c: int(L[c][1][i] // c) for c in NC}) for i in range(1000)])

    # ---- 図1：列の数ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); v = [r["empty_pct"] for r in main_rows]
    err = [[r["empty_pct"] - r["empty_pct_lo"] for r in main_rows], [r["empty_pct_hi"] - r["empty_pct"] for r in main_rows]]
    ax.bar(NC, v, width=.6, color=LIGHT, edgecolor=INK, linewidth=.8, yerr=err, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, label="いちばん下に残る空き")
    for c, x in zip(NC, v): ax.text(c, x + .08, "%.4f%%" % x, ha="center", fontsize=9.5)
    ax.set_xticks(NC); ax.set_xticklabels(["%d列" % c for c in NC]); ax.set_ylim(0, 3.8); ax.set_ylabel("画面全体に占める割合（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("列を増やすほど、下に残る空きの割合は増える\n（100枚、いちばん低い列へ入れる決まり）")
    save(fig, "a3197_by_columns.png", SRC + "。20,000通り。縦の細い線は平均の幅")

    # ---- 図2：割合を作る2つの分と、1列の枚数をそろえた場合 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    e = [r["empty_height_per_col"] for r in main_rows]; m = [r["length"] for r in main_rows]
    axes[0].bar(NC, e, width=.6, color=LIGHT, edgecolor=INK, linewidth=.8); axes[0].set_ylim(0, 165); axes[0].set_title("1列あたりの空きの高さ\n（100枚）", fontsize=11.5)
    axes[1].bar(NC, m, width=.6, color=BLUE); axes[1].set_ylim(0, 14500); axes[1].set_title("画面の長さ\n（100枚）", fontsize=11.5)
    for x, y in zip(NC, e): axes[0].text(x, y + 3, "%.1f" % y, ha="center", fontsize=9)
    for x, y in zip(NC, m): axes[1].text(x, y + 200, format(round(y), ","), ha="center", fontsize=9)
    axes[2].plot(NC, v, "-o", color=BLUE, label="100枚のまま"); axes[2].plot(NC, [var[3]["c%d" % c] for c in NC], "--s", color=BLUE, mfc="white", label="1列20枚にそろえる")
    axes[2].set_ylim(0, 3.8); axes[2].set_ylabel("空きの割合（%）"); axes[2].legend(frameon=False, fontsize=9, loc="upper left"); axes[2].set_title("1列の枚数をそろえると\n増え方は小さくなる", fontsize=11.5)
    for a in axes: a.set_xticks(NC); a.set_xticklabels(["%d列" % c for c in NC])
    fig.tight_layout(); save(fig, "a3197_two_parts.png", SRC + "。20,000通りの平均")

    # ---- 図3：決まりごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, col, mk, ls, nm in ((5, ORANGE, "s", "-", "順番に入れる"), (0, BLUE, "o", "-", "いちばん低い列へ入れる"), (6, GREEN, "^", "-", "差を小さくする")):
        y = [var[i]["c%d" % c] for c in NC]; ax.plot(NC, y, ls, marker=mk, color=col, label=nm)
        for c, q in zip(NC, y): ax.text(c, q + (.28 if i != 6 else -.65), "%.2f" % q, ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(NC); ax.set_xticklabels(["%d列" % c for c in NC]); ax.set_xlim(1.7, 6.3); ax.set_ylim(-.9, 11.8); ax.set_yticks(range(0, 11, 2)); ax.set_ylabel("空きの割合（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("差を小さくする決まりでは、列の数の順に並ばない（100枚）")
    save(fig, "a3197_by_rule.png", SRC + "。20,000通り。下に残る空き÷画面全体")

    # ---- 図4：1通り目の30枚の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), width_ratios=(1, 2.4)); h = H[:1, :30]
    for ax, c in zip(axes, (2, 6)):
        col = PLACE["low"](h, c); top, s = stack(h, col, c); T = int(s.max())
        for i in range(30):
            ax.add_patch(Rectangle((col[0, i], top[0, i]), 1, h[0, i], fc="#e6effa", ec=INK, lw=.7))
            ax.text(col[0, i] + .5, top[0, i] + h[0, i] / 2, str(i + 1), ha="center", va="center", fontsize=8)
        for j in range(c):
            if s[0, j] < T: ax.add_patch(Rectangle((j, s[0, j]), 1, T - s[0, j], fc=LIGHT, ec=INK, lw=.7, hatch="///", label="下に残る空き" if j == int(np.argmax(s[0] < T)) else None))
        ax.set_xlim(0, c); ax.set_ylim(4200, 0); ax.set_xticks(np.arange(c) + .5); ax.set_xticklabels([str(j + 1) for j in range(c)]); ax.set_xlabel("左から何番目の列か")
        ax.set_title("%d列：空き %.2f%%" % (c, 100 * (c * T - s.sum()) / (c * T)), fontsize=11.5)
    axes[0].set_ylabel("画面の上からの位置"); axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("同じ30枚を2列と6列に置いた1つの例", y=1.0)
    save(fig, "a3197_sample.png", SRC + "。1通り目の頭の30枚。数字は並びの番号")


if __name__ == "__main__":
    main()
