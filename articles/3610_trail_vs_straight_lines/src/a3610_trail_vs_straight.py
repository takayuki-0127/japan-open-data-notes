"""3610 6か所の出入り口どうしを全部まっすぐ結ぶ線の長さに対して、3,000人が歩いたあとにできる踏み跡の長さは何%なのか？（芝生の近道）

共通の場（場の種3609、芝生60通り）を歩かせ、踏み跡をつないだ長さを、15組のまっすぐな線の合計で割る。
あわせて、15組のうち、いちばん楽な道が舗装路と踏み跡だけを通る組（足りている組）を数える。
使い方：python a3610_trail_vs_straight.py（主な計算）→ python a3610_trail_vs_straight.py check（作り直し・置き方の確かめ、図）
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

SRC = "出典：作成者が置いた架空のデータ（記事3610）"
REMAKE = (360901, 360902, 360903, 360904, 360905)
UP = np.triu_indices(6, 1)
NAMES = ["ABCDEF"[a] + "ABCDEF"[b] for a, b in PAIRS]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def rcsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lengths(trod, line=LINE):
    return np.array([trail_length(m) for m in trail(trod, line)])


def linked(trod, gates=GATES, hard=HARD, ways=8):
    """組ごとに、ぶれなしで計算したいちばん楽な道が、舗装路と踏み跡のマスだけを通るか［芝生×15組］。もう2つは、草を1マスも通らないかと、その道の長さ"""
    R = len(trod); pt = np.array([(y, x) for x, y in gates]); c = grass_cost(trod, np.zeros((R, 1, 1)), hard); d = easiest(c, [tuple(p) for p in pt[:5]], ways)
    m = trail(trod) | ~GRASS; ok, rim, ln = np.zeros((R, 15), bool), np.zeros((R, 15), bool), np.zeros((R, 15)); run = np.arange(R)
    for j, (a, b) in enumerate(PAIRS):
        r, y, x, ln[:, j], g = walk(c, d, run, np.full(R, a), pt[np.full(R, b)], pt[np.full(R, a)], ways)
        ok[:, j] = np.bincount(r[~m[r, y, x]], minlength=R) == 0; rim[:, j] = g == 0
    return ok, rim, ln


def summary(s, gates=GATES, hard=HARD, ways=8):
    tot = float(straight_length(gates)[UP].sum()); L = lengths(s["trod"]); ok, rim, ln = linked(s["trod"], gates, hard, ways)
    return {"lawns": len(L), "straight_m": tot, "trail_m": list(mean_band(L)), "pct": [100 * v / tot for v in mean_band(L)], "cells": list(mean_band(cells(trail(s["trod"])))), "linked": list(mean_band(ok.sum(1))),
            "rim_only": float(rim.sum(1).mean()), "easiest_m": list(mean_band(ln.mean(1))), "length_last300": float(s["length"][:, -30:].mean())}, L, ok, rim, ln


def main():
    s = simulate(keep_at=(30, 100)); got = rounded(field_check(s)); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    m, L, ok, rim, ln = summary(s); tot = m["straight_m"]; out["main"] = m; tr = trail(s["trod"]); S = straight_length()[UP]
    on_rim = [n for n, (a, b) in zip(NAMES, PAIRS) if (GATES[a][1] == GATES[b][1] and GATES[a][1] in (0, 30)) or (GATES[a][0] == GATES[b][0] and GATES[a][0] in (0, 30))]
    rest = float(sum(v for n, v in zip(NAMES, S) if n not in on_rim))
    m.update(pct_q10=float(100 * q_inv(L, .1) / tot), pct_q90=float(100 * q_inv(L, .9) / tot), pct_min=float(100 * L.min() / tot), pct_max=float(100 * L.max() / tot), pieces=float(np.mean([pieces(v, True) for v in tr])),
             lines_on_pavement=on_rim, straight_without_them_m=rest, pct_without_them=float(100 * L.mean() / rest), lawns_all15=int((ok.sum(1) == 15).sum()), linked_min=int(ok.sum(1).min()),
             len_straight=float(S.mean()), len_rim=float(rim_length()[UP].mean()), len_first300=float(s["length"][:, :30].mean()), len_last300=list(mean_band(s["length"][:, -30:].mean((1, 2)))))
    out["when"] = {str(k): [100 * v / tot for v in mean_band(lengths(t))] for k, t in ((300, s["keep"][30]), (1000, s["keep"][100]), (3000, s["trod"]))}
    out["line"] = {str(q): [100 * v / tot for v in mean_band(lengths(s["trod"], q))] for q in (.3, .5, .7)}
    bare = linked(np.zeros((1, SIDE, SIDE))); m["untrodden_paved_only_pairs"] = int(bare[1].sum()); m["untrodden_easiest_m"] = float(bare[2].mean()); m["pairs_shorter_than_rim"] = float((ln < rim_length()[UP] - 1e-6).sum(1).mean())
    k3, k10 = (linked(s["keep"][k])[0].sum(1) for k in (30, 100)); out["linked_when"] = {"300": list(mean_band(k3)), "1000": list(mean_band(k10)), "3000": m["linked"]}
    with open(RES / "a3610_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    R = rim_length()[UP]; wcsv(RES / "by_pair.csv", ["pair", "straight_m", "rim_m", "linked_lawns", "linked_pct", "paved_only_lawns", "easiest_m", "untrodden_easiest_m"], [(n, float(a), float(b), int(o), float(100 * o / RUNS), int(q), float(v), float(w)) for n, a, b, o, q, v, w in zip(NAMES, S, R, ok.sum(0), rim.sum(0), ln.mean(0), bare[2][0])])
    wcsv(DATA / "per_lawn.csv", ["lawn", "trail_m", "pct", "trail_cells", "linked_pairs"], [(i + 1, float(v), float(100 * v / tot), int(n), int(o)) for i, (v, n, o) in enumerate(zip(L, cells(tr), ok.sum(1)))])
    wcsv(DATA / "lawn1_trod.csv", ["people", "x_m", "y_m", "trodden"], [(k, int(x), int(y), float(t[0][y, x])) for k, t in ((300, s["keep"][30]), (1000, s["keep"][100]), (3000, s["trod"])) for y, x in zip(*np.nonzero(t[0] > .05))])
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(ok.sum(0), "equal", out["field_check"]["all_equal"], "CPU", round(time.process_time(), 1))


CASES = (("別の6か所", dict(gates=GATES_B)), ("ぶれ5%", dict(feel=.05)), ("歩きにくさ1.6", dict(hard=1.6)), ("16方向に動く", dict(ways=16)))


def check():
    rows = []
    for nm, runs, kw in [(f"作り直し{i + 1}", 30, dict(seed=sd)) for i, sd in enumerate(REMAKE)] + [(n, 20, k) for n, k in CASES]:
        m = summary(simulate(runs, **kw), **{k: v for k, v in kw.items() if k in ("gates", "hard", "ways")})[0]
        rows.append((nm, runs, m["straight_m"], *m["trail_m"], *m["pct"], m["cells"][0], *m["linked"], m["rim_only"], m["easiest_m"][0], m["length_last300"])); print(rows[-1], flush=True)
    wcsv(RES / "cases.csv", ["case", "lawns", "straight_m", "trail_m", "trail_low", "trail_high", "pct", "low", "high", "trail_cells", "linked_pairs", "linked_low", "linked_high", "paved_only_pairs", "easiest_m", "length_last300_m"], rows)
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
    with open(RES / "a3610_main.json", encoding="utf-8") as f:
        o = json.load(f)
    m = o["main"]; C = rcsv(RES / "cases.csv"); P = rcsv(RES / "by_pair.csv"); one = rcsv(DATA / "per_lawn.csv")[0]
    # 図1：まっすぐな線と、1つ目の芝生の踏み跡
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1)); draw_lawn(axes[0], [], f"まっすぐ結ぶ線 15本\n合計 {f1(m['straight_m'])}m"); draw_lawn(axes[1], trodden("people", 3000), f"3,000人が歩いたあとの踏み跡\nつないだ長さ {f1(float(one['trail_m']))}m")
    for a, b in PAIRS:
        axes[0].plot([GATES[a][0], GATES[b][0]], [GATES[a][1], GATES[b][1]], color=INK, lw=1.1)
    lawn_key(fig, y=-.03); save(fig, "a3610_lines_and_trail.png", SRC + "。右は1つ目の芝生", y=-.04)
    # 図2：時点と置き方
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=(1, 1.7)))
    for i, k in enumerate(("300", "1000", "3000")):
        v = o["when"][k]; axes[0].bar(i, v[0], color=BLUE, width=.6); axes[0].vlines(i, v[1], v[2], color=INK, lw=1.4); axes[0].text(i, v[2] + .6, f1(v[0]) + "%", ha="center", fontsize=10.5)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(["300人", "1,000人", "3,000人"]); axes[0].set_ylim(0, 40); axes[0].set_ylabel("まっすぐな線の合計に対する割合（%）"); axes[0].set_title("歩いた人数ごと", fontsize=12)
    val = [("主な場", m["pct"], BLUE)] + [(r["case"], [float(r[k]) for k in ("pct", "low", "high")], GRAY) for r in C if not r["case"].startswith("作り直し")]
    for i, (_, v, q) in enumerate(val):
        axes[1].bar(i, v[0], color=q, width=.6); axes[1].vlines(i, v[1], v[2], color=INK, lw=1.4); axes[1].text(i, v[2] + .6, f1(v[0]) + "%", ha="center", fontsize=10.5)
    axes[1].set_xticks(range(5)); axes[1].set_xticklabels([v[0] for v in val]); axes[1].set_ylim(0, 40); axes[1].set_title("置き方を1つだけ変えたとき（3,000人）", fontsize=12)
    fig.tight_layout(); save(fig, "a3610_pct.png", SRC + "。青は芝生60通り、灰色は20通りずつ。黒く短い縦線は幅")
    # 図3：組ごとの、いちばん楽な道の長さ
    fig, ax = plt.subplots(figsize=(11, 4.7)); x = np.arange(15)
    ax.bar(x - .2, [float(r["untrodden_easiest_m"]) for r in P], color=GREEN, width=.37, label="だれも歩いていない芝生（どの組も、ふちの舗装路だけを回る）"); ax.bar(x + .2, [float(r["easiest_m"]) for r in P], color=BLUE, width=.37, label="3,000人が歩いたあと（芝生60通りの平均）")
    for i, r in enumerate(P):
        ax.hlines(float(r["straight_m"]), i - .42, i + .42, color=INK, lw=1.8, label="まっすぐな線の長さ" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([r["pair"] for r in P]); ax.set_ylim(0, 78); ax.set_ylabel("いちばん楽な道の長さ（m）"); ax.set_xlabel("出入り口の組"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("踏み跡で大きく短くなるのは、BE と CF の2組"); save(fig, "a3610_pairs.png", SRC + "。感じ方のぶれなしで計算した道")


if __name__ == "__main__":
    {"main": main, "check": check, "fig": figures}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
