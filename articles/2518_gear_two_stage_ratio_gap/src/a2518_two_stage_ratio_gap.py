"""2518 2段（4枚）に組むと作れる比の数は1段の何倍になり、1:1〜1:10のあいだで比どうしのいちばん大きい隙間はどれだけ縮むのか？（歯車）

企画144の共通の場（場の種2517）の手持ち20種で、1段（380組）と2段（29,070組）の組の比のうち 1≤r≤10 の値を
約した分数で数える（違う比の数）。隙間＝1 と10 を端に足して小さい順に並べた隣どうしの 大÷小−1（%）と差。
1段で作れるいちばん大きい比（57/12＝4.75）までの範囲 1:1〜1:4.75 での隙間も並べる。
確かめ：手持ちを作り直す5通り（make_field(seed=251801〜251805)）。乱数は手持ちの選び方だけ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, trains, distinct_ratios, max_gap, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2518）"
LO, HI = 1.0, 10.0


def gap_where(vals, lo, hi):
    v = np.unique(np.concatenate([[lo], vals[(vals >= lo) & (vals <= hi)], [hi]]))
    rel = v[1:] / v[:-1] - 1
    k = int(np.argmax(rel)); ka = int(np.argmax(np.diff(v)))
    return dict(rel=float(rel[k]), abs=float(np.diff(v).max()), rel_from=float(v[k]), rel_to=float(v[k + 1]),
                abs_from=float(v[ka]), abs_to=float(v[ka + 1]), median_rel=float(np.median(rel)))


def summarize(hand):
    t1, t2 = trains(hand, 1), trains(hand, 2)
    d1, k1 = distinct_ratios(t1["num"], t1["den"], LO, HI)
    d2, k2 = distinct_ratios(t2["num"], t2["den"], LO, HI)
    n1c = int(((t1["r"] >= LO) & (t1["r"] <= HI)).sum()); n2c = int(((t2["r"] >= LO) & (t2["r"] <= HI)).sum())
    top1 = float(d1.max())
    g1, g2 = gap_where(d1, LO, HI), gap_where(d2, LO, HI)
    g1s, g2s = gap_where(d1, LO, top1), gap_where(d2, LO, top1)
    return dict(n_combos=[len(t1["r"]), len(t2["r"])], n_combos_1to10=[n1c, n2c],
                n_distinct=[len(d1), len(d2)], distinct_times=len(d2) / len(d1), combos_times=n2c / n1c,
                all_combos_times=len(t2["r"]) / len(t1["r"]), kbrief_190_to_29070=len(t2["r"]) / n1c,
                top1=top1, top1_frac=[int(k1[-1, 0]), int(k1[-1, 1])],
                gap_1to10=[g1, g2], gap_1totop1=[g1s, g2s],
                n2_in_1totop1=int(((d2 >= LO) & (d2 <= top1)).sum()),
                n2_above_top1=int((d2 > top1).sum())), d1, d2


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    F = make_field()
    M, d1, d2 = summarize(F["hand"])

    robust = []
    for k in range(1, 6):
        sd = 2518 * 100 + k
        R, _, _ = summarize(make_field(seed=sd)["hand"])
        robust.append({"seed": sd, "n1": R["n_distinct"][0], "n2": R["n_distinct"][1], "times": R["distinct_times"],
                       "top1": R["top1"], "gap1_rel_pct": 100 * R["gap_1to10"][0]["rel"], "gap2_rel_pct": 100 * R["gap_1to10"][1]["rel"],
                       "gap1_abs": R["gap_1to10"][0]["abs"], "gap2_abs": R["gap_1to10"][1]["abs"],
                       "gap1_top_rel_pct": 100 * R["gap_1totop1"][0]["rel"], "gap2_top_rel_pct": 100 * R["gap_1totop1"][1]["rel"]})

    out = {"field_check": fc, "main": M, "robust_seeds": robust}
    with open(RES / "a2518_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    base_row = {"seed": 2517, "n1": M["n_distinct"][0], "n2": M["n_distinct"][1], "times": M["distinct_times"], "top1": M["top1"],
                "gap1_rel_pct": 100 * M["gap_1to10"][0]["rel"], "gap2_rel_pct": 100 * M["gap_1to10"][1]["rel"],
                "gap1_abs": M["gap_1to10"][0]["abs"], "gap2_abs": M["gap_1to10"][1]["abs"],
                "gap1_top_rel_pct": 100 * M["gap_1totop1"][0]["rel"], "gap2_top_rel_pct": 100 * M["gap_1totop1"][1]["rel"]}
    with open(RES / "robust_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(base_row.keys())); w.writeheader(); w.writerows([base_row] + robust)
    # data：違う比の値（1段・2段）と1段の隣どうしの隙間
    with open(DATA / "distinct_ratios_1to10.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stages", "r"])
        for v in d1: w.writerow([1, repr(float(v))])
        for v in d2: w.writerow([2, repr(float(v))])
    # 0.5 刻みの区間ごとの違う比の数
    edges = np.arange(1.0, 10.01, 0.5)
    c1 = np.histogram(d1, bins=edges)[0]; c2 = np.histogram(d2, bins=edges)[0]
    with open(DATA / "count_by_bin.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["bin_lo", "bin_hi", "n1", "n2"])
        for a, b, x, y in zip(edges[:-1], edges[1:], c1, c2): w.writerow([a, b, int(x), int(y)])

    # 図1：違う比の並び（1段・2段）
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    for ax, d, name, col, g in ((axes[0], d1, "1段", BLUE, M["gap_1to10"][0]), (axes[1], d2, "2段", ORANGE, M["gap_1to10"][1])):
        ax.vlines(d, 0, 1, color=col, lw=0.6 if name == "1段" else 0.15)
        ax.axvspan(g["rel_from"], g["rel_to"], color=GRAY, alpha=0.25, lw=0)
        ax.set_yticks([]); ax.set_ylim(0, 1)
        ax.spines["left"].set_visible(False)
        ax.text(0.005, 1.04, f"{name}：違う比 {len(d):,}通り、いちばん大きい隙間 {100*g['rel']:.2f}%（灰色の帯、{g['rel_from']:.3f}〜{g['rel_to']:.3f}）",
                transform=ax.transAxes, fontsize=9.5, color=INK, va="bottom")
    axes[1].set_xscale("log"); axes[1].set_xlim(1, 10)
    axes[1].set_xticks([1, 1.5, 2, 3, 4, 4.75, 6, 8, 10]); axes[1].set_xticklabels(["1", "1.5", "2", "3", "4", "4.75", "6", "8", "10"])
    axes[1].set_xlabel("比 r（1:r、目盛りは割合でそろえた）")
    fig.suptitle("1:1〜1:10 で作れる違う比（約した分数で数えた）", y=1.02)
    fig.tight_layout()
    save(fig, "a2518_ratio_lines.png", SRC, y=-0.03)

    # 図2：0.5 刻みの区間ごとの違う比の数
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(c1)); wd = 0.4
    ax.bar(x - wd / 2, c1, wd, color=BLUE, label="1段")
    ax.bar(x + wd / 2, c2, wd, color=ORANGE, label="2段")
    ax.set_yscale("log"); ax.set_ylim(0.7, 4000)
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"])
    ax.set_xticks(x); ax.set_xticklabels([f"{a:g}〜" for a in edges[:-1]], fontsize=8, rotation=45)
    ax.set_xlabel("比 r の区間（0.5 刻み、左端を含む。最後の区間は10 も含む）"); ax.set_ylabel("違う比の数（割合の目盛り。0 の区間は棒なし）")
    ax.legend(frameon=False)
    ax.set_title("1段は1:4.75 より上に比がなく、2段は1:10 近くまで埋まる")
    save(fig, "a2518_count_by_bin.png", SRC, y=-0.06)

    # 図3：いちばん大きい隙間（範囲2つ × 1段・2段、作り直し5通りも点で）
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labs = ["1段\n1:1〜1:10", "2段\n1:1〜1:10", "1段\n1:1〜1段の最大", "2段\n1:1〜1段の最大"]
    main_v = [100 * M["gap_1to10"][0]["rel"], 100 * M["gap_1to10"][1]["rel"], 100 * M["gap_1totop1"][0]["rel"], 100 * M["gap_1totop1"][1]["rel"]]
    keys = ["gap1_rel_pct", "gap2_rel_pct", "gap1_top_rel_pct", "gap2_top_rel_pct"]
    ax.bar(range(4), main_v, color=[BLUE, ORANGE, BLUE, ORANGE])
    for i, k in enumerate(keys):
        ys = [r[k] for r in robust]
        ax.scatter([i + 0.28] * len(ys), ys, s=14, color=GRAY, zorder=3, label="作り直し5通り" if i == 0 else None)
        ax.text(i - 0.05, main_v[i] * 1.12, f"{main_v[i]:.2f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yscale("log"); ax.set_ylim(0.05, 400)
    ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1%", "1%", "10%", "100%"])
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("いちばん大きい隙間（大÷小−1、割合の目盛り）")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("いちばん大きい隙間：1段と2段（棒は共通の場）")
    save(fig, "a2518_max_gap.png", SRC, y=-0.04)

    print(json.dumps({k: v for k, v in M.items() if k not in ("gap_1to10", "gap_1totop1")}, ensure_ascii=False))
    print("gap1to10", M["gap_1to10"]); print("gap1totop", M["gap_1totop1"])
    for r in robust: print(r)
    print("all_equal", fc["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
