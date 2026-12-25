"""3611 同じ日数に歩く人が2倍・4倍になると、踏み跡の広さは何倍ずつになるのか？（芝生の近道）

日数はそのままで人を n 倍にする。10人組は300×n 組、1人分の時間に戻る割合は 0.15%÷n。
比べに、人の来る速さはそのままで日数を2倍・4倍に延ばした場合も数える。
使い方：python a3611_more_people.py（主な計算）→ python a3611_more_people.py check（作り直し・置き方の確かめ、図）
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

SRC = "出典：作成者が置いた架空のデータ（記事3611）"
REMAKE = (360901, 360902, 360903)
TIMES = (.5, 1, 2, 4)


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


def more(n, runs=RUNS, days=1, **kw):
    """人を n 倍（日数は同じ）、日数を days 倍（人の来る速さは同じ）"""
    return simulate(runs, groups=int(round(GROUPS * n * days)), back=BACK / n, **kw)


def main():
    out, a, rows, keep = {}, {}, [], {}
    for n in TIMES:
        s = more(n, keep_at=(30, 100) if n == 1 else ()); a[n] = {q: area(s, q) for q in (.3, .5, .7)}; keep[n] = s["trod"][0]; need = BACK / n / TREAD
        if n == 1:
            got = rounded(field_check(s)); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
        share = s["passes"][:, GRASS] / (3000 * n); rows.append([n, int(3000 * n), 100 * need, *mean_band(a[n][.5]), float((share >= need).sum(1).mean()), a[n][.3].mean(), a[n][.7].mean(), *mean_band(s["length"][:, -30:].mean((1, 2)))]); print(rows[-1], flush=True)
    rows = [r[:6] + list(ratio_band(a[r[0]][.5], a[1][.5])) + [float(a[r[0]][q].mean() / a[1][q].mean()) for q in (.3, .7)] + r[6:] for r in rows]
    head = ["times", "people", "balance_line_pct", "trail_cells", "low", "high", "ratio", "ratio_low", "ratio_high", "ratio_line30", "ratio_line70", "cells_over_balance_line", "cells_line30", "cells_line70", "length_last300_m", "length_low", "length_high"]
    out["people"] = [dict(zip(head, map(float, r))) for r in rows]; out["step_2_to_4"] = list(ratio_band(a[4][.5], a[2][.5])); out["added_cells"] = {"1_to_2": list(mean_band(a[2][.5] - a[1][.5])), "2_to_4": list(mean_band(a[4][.5] - a[2][.5]))}
    out["lawns_not_wider_at_2"] = int((a[2][.5] <= a[1][.5]).sum()); out["lawns_2x_or_more"] = {"2": int((a[2][.5] >= 2 * a[1][.5]).sum()), "4": int((a[4][.5] >= 4 * a[1][.5]).sum())}
    out["half_zero_lawns"] = int((a[.5][.5] == 0).sum()); days = []
    for d, runs in ((2, 60), (4, 30)):
        v = area(more(1, runs, days=d)); days.append((d, runs, *mean_band(v), *ratio_band(v, a[1][.5][:runs]))); print(days[-1], flush=True)
    dh = ["days_times", "lawns", "trail_cells", "low", "high", "ratio", "ratio_low", "ratio_high"]; out["days"] = [dict(zip(dh, map(float, r))) for r in days]
    with open(RES / "a3611_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "people.csv", head, rows); wcsv(RES / "days.csv", dh, days)
    wcsv(DATA / "per_lawn.csv", ["lawn", "half", "same", "twice", "four_times"], [(i + 1, *(int(a[n][.5][i]) for n in TIMES)) for i in range(RUNS)])
    wcsv(DATA / "lawn1_trod.csv", ["times", "x_m", "y_m", "trodden"], [(n, int(x), int(y), float(keep[n][y, x])) for n in TIMES for y, x in zip(*np.nonzero(keep[n] > .05))])
    print({k: v for k, v in out.items() if k not in ("people", "field_check")}, out["field_check"]["all_equal"], "CPU", round(time.process_time(), 1))


CASES = (("別の6か所", dict(gates=GATES_B)), ("ぶれ5%", dict(feel=.05)), ("歩きにくさ1.6", dict(hard=1.6)), ("16方向に動く", dict(ways=16)))


def check():
    rows = []
    for nm, runs, kw in [(f"作り直し{i + 1}", 30, dict(seed=sd)) for i, sd in enumerate(REMAKE)] + [(n, 20, k) for n, k in CASES]:
        a = {n: area(more(n, runs, **kw)) for n in TIMES}
        rows.append((nm, runs, *(float(a[n].mean()) for n in TIMES), *(v for n in (.5, 2, 4) for v in ratio_band(a[n], a[1])))); print(rows[-1], flush=True)
    wcsv(RES / "cases.csv", ["case", "lawns", "cells_half", "cells_same", "cells_twice", "cells_four", "ratio_half", "half_low", "half_high", "ratio_twice", "twice_low", "twice_high", "ratio_four", "four_low", "four_high"], rows)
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
    P, D, C = num(RES / "people.csv"), num(RES / "days.csv"), num(RES / "cases.csv"); lab = {.5: "半分", 1: "同じ人数", 2: "2倍", 4: "4倍"}
    # 図1：1つ目の芝生
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1))
    for ax, n in zip(axes, TIMES):
        t = trodden("times", n); draw_lawn(ax, t, f"{lab[n]}（{int(3000 * n):,}人）\n踏み跡 {sum(v >= LINE for *_, v in t)}マス", BLUE if n == 1 else ORANGE)
    fig.legend(handles=[Patch(fc=BLUE, label="踏み跡（主な場）"), Patch(fc=ORANGE, label="踏み跡（人数を変えた場）"), Patch(fc="#e8f3ed", ec=GRAY, lw=.5, label="草"), Patch(fc="#d5d4cf", label="ふちの舗装路")], ncol=4, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.07))
    save(fig, "a3611_lawn1.png", SRC + "。1つ目の芝生。日数は4枚とも同じ", y=-.08)
    # 図2：踏み跡の広さ
    base = P[1]["trail_cells"]; fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True, gridspec_kw=dict(width_ratios=(4, 3)))
    axes[0].plot((0, 2, 3), [base * n for n in TIMES if n != 1], "_", color=INK, ms=34, mew=1.6, ls="", zorder=5, label="人数と同じ倍率で広がると見た値")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels([f"{lab[r['times']]}\n{int(r['people']):,}人" for r in P]); axes[0].set_title("日数は同じで、人数を変える", fontsize=12); axes[0].set_ylabel("踏み跡の広さ（マス）")
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(["同じ日数\n3,000人", "2倍の日数\n6,000人", "4倍の日数\n12,000人"]); axes[1].set_title("人の来る速さは同じで、日数を延ばす", fontsize=12)
    for ax, rows in ((axes[0], P), (axes[1], [P[1]] + D)):
        for i, r in enumerate(rows):
            same = r is P[1]; ax.bar(i, r["trail_cells"], color=BLUE if same else ORANGE, width=.6); ax.vlines(i, r["low"], r["high"], color=INK, lw=1.4)
            ax.text(i, max(r["high"], base * .5) + 4, f1(r["trail_cells"]) + ("" if same else f"\n（{f1(r['ratio'], 2)}倍）"), ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.4))
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left"); axes[0].set_ylim(0, 270); fig.tight_layout()
    save(fig, "a3611_area.png", SRC + "。芝生60通り（4倍の日数は30通り）。黒く短い縦線は幅")
    # 図3：置き方を変える
    names = ["主な場"] + [r["case"] for r in C]; fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, n, k, t in zip(axes, (.5, 2, 4), ("half", "twice", "four"), ("人が半分", "人が2倍", "人が4倍")):
        m = [r for r in P if r["times"] == n][0]; v = [(m["ratio"], m["ratio_low"], m["ratio_high"])] + [(r["ratio_" + k], r[k + "_low"], r[k + "_high"]) for r in C]
        for i, (a, lo, hi) in enumerate(v):
            ax.hlines(-i, lo, hi, color=INK, lw=1.2); ax.plot(a, -i, "o", color=ORANGE if i == 0 else GRAY, ms=8, zorder=3)
        ax.axvline(n, color=INK, ls=":", lw=1.4); ax.axvline(1, color=BLUE, lw=1.2); ax.set_title(t, fontsize=12); ax.set_xlabel("踏み跡の広さは何倍か"); ax.set_xlim(0, n * 1.12 if n > 1 else 1.1)
    axes[0].set_yticks([-i for i in range(len(names))]); axes[0].set_yticklabels(names); fig.tight_layout()
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="主な場（芝生60通り）"), Line2D([], [], marker="o", ls="", color=GRAY, ms=8, label="確かめ（20〜30通り）"), Line2D([], [], color=BLUE, lw=1.2, label="同じ人数のときの広さ"), Line2D([], [], color=INK, ls=":", lw=1.4, label="人数と同じ倍率")], ncol=4, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.07))
    save(fig, "a3611_cases.png", SRC + "。黒い横線は幅", y=-.08)


if __name__ == "__main__":
    {"main": main, "check": check, "fig": figures}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
