"""3612 草の戻る速さが2倍・3倍になると、踏み跡の広さは何%ずつに減るのか？（芝生の近道）

共通の場（場の種3609、芝生60通り）で、1人分の時間に戻る割合 0.15% を 0.3%・0.45% に替える。歩く人・行き先・感じ方は同じ。
使い方：python a3612_faster_back.py（主な計算）→ python a3612_faster_back.py check（作り直し・置き方の確かめ、図）
"""
import csv
import json
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3612）"
REMAKE = (360901, 360902, 360903, 360904, 360905)
TIMES, LINES = (1, 2, 3), (.3, .5, .7)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def rcsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def area(s, line=LINE):
    return cells(trail(s["trod"], line)).astype(float)


def pct(a, b):
    return [100 * v for v in ratio_band(a, b)]


def main():
    out, a, base, rows, lines, keep, dist = {}, {}, None, [], [], {}, []
    for n in TIMES:
        s = simulate(back=BACK * n, keep_at=(30, 100) if n == 1 else ()); a[n] = {q: area(s, q) for q in LINES}; keep[n] = s["trod"][0]; need = BACK * n / TREAD
        if n == 1:
            got = rounded(field_check(s)); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}; base = trail(s["trod"])
        share = s["passes"][:, GRASS] / 3000; v = a[n][.5]; ln = s["length"][:, -30:].mean((1, 2)); w = s["trod"][base]
        rows.append((n, 100 * BACK * n, 100 * need, *mean_band(v), *pct(v, a[1][.5]), float((share >= need).sum(1).mean()), int((v == 0).sum()), int(v.min()), int(v.max()), *mean_band(ln), float(s["grass"][:, -30:].mean()), float(100 * w.mean()), float((s["trod"][:, GRASS] >= .1).sum(1).mean())))
        lines += [(n, int(100 * q), *mean_band(a[n][q]), *pct(a[n][q], a[1][q])) for q in LINES]
        dist += [(n, 10 * k, float(c)) for k, c in enumerate(np.histogram(s["trod"][:, GRASS], bins=np.arange(11) / 10)[0] / RUNS)]; print(rows[-1], flush=True)
    head = ["times", "back_pct", "balance_line_pct", "trail_cells", "low", "high", "pct", "pct_low", "pct_high", "cells_over_balance_line", "lawns_zero", "lawn_min", "lawn_max", "length_last300_m", "length_low", "length_high", "grass_cells_per_person_last300", "trodden_on_first_trail_pct", "cells_over_10pct"]
    out["back"] = [dict(zip(head, map(float, r))) for r in rows]; lh = ["times", "line_pct", "cells", "low", "high", "pct", "pct_low", "pct_high"]; out["lines"] = [dict(zip(lh, map(float, r))) for r in lines]
    out["lawns_over_half_at_2"] = int((a[2][.5] >= .5 * a[1][.5]).sum())
    h = simulate(groups=GROUPS // 2, back=BACK * 2); v = area(h); out["half_people_same_days"] = {"cells": list(mean_band(v)), "pct": pct(v, a[1][.5])}
    with open(RES / "a3612_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "back.csv", head, rows); wcsv(RES / "lines.csv", lh, lines); wcsv(DATA / "trodden_levels.csv", ["times", "from_pct", "cells_per_lawn"], dist)
    wcsv(DATA / "per_lawn.csv", ["lawn", "same", "twice", "three_times"], [(i + 1, *(int(a[n][.5][i]) for n in TIMES)) for i in range(RUNS)])
    wcsv(DATA / "lawn1_trod.csv", ["times", "x_m", "y_m", "trodden"], [(n, int(x), int(y), float(keep[n][y, x])) for n in TIMES for y, x in zip(*np.nonzero(keep[n] > .05))])
    print(lines, out["half_people_same_days"], out["lawns_over_half_at_2"], out["field_check"]["all_equal"], "CPU", round(time.process_time(), 1))


CASES = (("別の6か所", dict(gates=GATES_B)), ("ぶれ5%", dict(feel=.05)), ("歩きにくさ1.6", dict(hard=1.6)), ("16方向に動く", dict(ways=16)))


def check():
    rows = []
    for nm, runs, kw in [(f"作り直し{i + 1}", 30, dict(seed=sd)) for i, sd in enumerate(REMAKE)] + [(n, 20, k) for n, k in CASES]:
        s = {n: simulate(runs, back=BACK * n, **kw) for n in TIMES}; a = {n: area(s[n]) for n in TIMES}; b = {n: area(s[n], .3) for n in TIMES}
        rows.append((nm, runs, *(float(a[n].mean()) for n in TIMES), *(v for n in (2, 3) for v in pct(a[n], a[1])), *(pct(b[n], b[1])[0] for n in (2, 3)))); print(rows[-1], flush=True)
    wcsv(RES / "cases.csv", ["case", "lawns", "cells_same", "cells_twice", "cells_three", "pct_twice", "twice_low", "twice_high", "pct_three", "three_low", "three_high", "line30_pct_twice", "line30_pct_three"], rows)
    figures(); print("check CPU", round(time.process_time(), 1))


def draw_lawn(ax, trod, title, color=BLUE, gates=GATES, names="ABCDEF"):
    """1枚の芝生：灰色はふちの舗装路、うすい緑は草、色のマスは踏み跡（半分以上踏まれた所）"""
    ax.add_patch(Rectangle((-.5, -.5), SIDE, SIDE, fc="#d5d4cf", ec="none")); ax.add_patch(Rectangle((.5, .5), SIDE - 2, SIDE - 2, fc="#e8f3ed", ec="none"))
    for x, y, v in trod:
        if v >= LINE:
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc=color, ec="none"))
    for (x, y), n in zip(gates, names):
        ax.plot(x, y, "o", color=INK, ms=5, clip_on=False, zorder=5); dx, dy = (0, -1.9) if y == 0 else (0, 1.9) if y == 30 else (1.9, 0) if x == 30 else (-1.9, 0)
        ax.text(x + dx, y + dy, n, ha="center", va="center", fontsize=11)
    ax.set_xlim(-3, 33); ax.set_ylim(-3, 33); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=11.5)


def lawn_key(fig, color=BLUE, label="踏み跡（半分以上踏まれたマス）", y=-.02):
    fig.legend(handles=[Patch(fc=color, label=label), Patch(fc="#e8f3ed", ec=GRAY, lw=.5, label="草"), Patch(fc="#d5d4cf", label="ふちの舗装路"), Line2D([], [], marker="o", ls="", color=INK, ms=5, label="出入り口")], ncol=4, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, y))


def trodden(key, value):
    return [(int(r["x_m"]), int(r["y_m"]), float(r["trodden"])) for r in rcsv(DATA / "lawn1_trod.csv") if float(r[key]) == value]


def f1(v, nd=1):
    return f"{round_half_up(v, nd):.{nd}f}"


def figures():
    num = lambda p: [{k: float(v) if k != "case" else v for k, v in r.items()} for r in rcsv(p)]
    B, L, C, T = num(RES / "back.csv"), num(RES / "lines.csv"), num(RES / "cases.csv"), num(DATA / "trodden_levels.csv"); lab = {1: "主な場の速さ", 2: "2倍の速さ", 3: "3倍の速さ"}
    # 図1：1つ目の芝生（踏み跡と薄い跡）
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.7))
    for ax, n in zip(axes, TIMES):
        t = trodden("times", n); q = BLUE if n == 1 else ORANGE; draw_lawn(ax, t, f"{lab[n]}で戻る\n踏み跡 {sum(v >= LINE for *_, v in t)}マス", q)
        for x, y, v in t:
            if .3 <= v < LINE:
                ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc=q, alpha=.35, ec="none"))
    fig.legend(handles=[Patch(fc=BLUE, label="踏み跡（主な場）"), Patch(fc=ORANGE, label="踏み跡（速く戻る場）"), Patch(fc=ORANGE, alpha=.35, label="色のうすいマス：3割以上、半分未満（青も同じ）"), Patch(fc="#e8f3ed", ec=GRAY, lw=.5, label="草"), Patch(fc="#d5d4cf", label="ふちの舗装路")], ncol=5, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.05))
    save(fig, "a3612_lawn1.png", SRC + "。1つ目の芝生に3,000人が歩いたあと", y=-.06)
    # 図2：踏み跡とみる線ごとの、残る割合
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.axhline(100, color=BLUE, lw=1.6)
    for j, (n, kw) in enumerate(((2, dict(color=ORANGE)), (3, dict(fc="white", ec=ORANGE, hatch="///", lw=1.4)))):
        for i, q in enumerate((30, 50, 70)):
            r = [v for v in L if v["times"] == n and v["line_pct"] == q][0]; x = i + (j - .5) * .36; ax.bar(x, r["pct"], width=.33, **kw); ax.vlines(x, r["pct_low"], r["pct_high"], color=INK, lw=1.4); ax.text(x, r["pct_high"] + 2, f1(r["pct"]) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["3割以上踏まれたマス", "半分以上踏まれたマス\n（踏み跡）", "7割以上踏まれたマス"]); ax.set_ylim(0, 128); ax.set_ylabel("主な場の広さを100とした広さ")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="主な場の戻る速さ"), Patch(fc=ORANGE, label="2倍の速さ"), Patch(fc="white", ec=ORANGE, hatch="///", label="3倍の速さ")], frameon=False, ncol=3, fontsize=9.5, loc="upper center"); ax.set_title("どこから踏み跡とみるかで、減り方の見え方が変わる", pad=10)
    save(fig, "a3612_lines.png", SRC + "。芝生60通り。黒く短い縦線は幅")
    # 図3：置き方を変える
    names = ["主な場"] + [r["case"] for r in C]; fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    for ax, n, k in zip(axes, (2, 3), ("twice", "three")):
        m = B[n - 1]; v = [(m["pct"], m["pct_low"], m["pct_high"])] + [(r["pct_" + k], r[k + "_low"], r[k + "_high"]) for r in C]
        for i, (a, lo, hi) in enumerate(v):
            ax.hlines(-i, max(lo, 0), hi, color=INK, lw=1.2); ax.plot(a, -i, "o", color=ORANGE if i == 0 else GRAY, ms=8, zorder=3, clip_on=False)
        ax.set_xlim(0, 105); ax.axvline(100, color=BLUE, lw=1.4); ax.set_title(f"戻る速さが{n}倍", fontsize=12); ax.set_xlabel("踏み跡の広さ（主な速さのときを100）")
    axes[0].set_yticks([-i for i in range(len(names))]); axes[0].set_yticklabels(names); fig.tight_layout()
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="主な場（芝生60通り）"), Line2D([], [], marker="o", ls="", color=GRAY, ms=8, label="確かめ（作り直し30通り、置き方20通り）"), Line2D([], [], color=BLUE, lw=1.4, label="もとの戻る速さ")], ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.06))
    save(fig, "a3612_cases.png", SRC + "。黒い横線は幅（0より左は切った）", y=-.07)


if __name__ == "__main__":
    {"main": main, "check": check, "fig": figures}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
