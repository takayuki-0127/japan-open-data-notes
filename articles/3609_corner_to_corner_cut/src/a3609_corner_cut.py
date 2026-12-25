"""3609 四角い芝生の角から向かいの角へ行くとき、草の歩きにくさが舗装の何倍を超えると横切る人がいなくなるのか？（芝生の近道）

出入り口は角 (0,0) と向かいの角 (30,30) だけ。草の歩きにくさを変えて3,000人を歩かせ、最後の300人のうち草のマスを15以上通る人（横切る人）を数える。
主な値は、場の種 3609 と 360901〜360905 の6通り×芝生60通り＝360通り。
使い方：python a3609_corner_cut.py（主な計算）→ python a3609_corner_cut.py check（ぶれの大きさと16方向の確かめ、図）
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

SRC = "出典：作成者が置いた架空のデータ（記事3609）"
SEEDS = (3609, 360901, 360902, 360903, 360904, 360905)
CORNERS = ((0, 0), (30, 30))
ONE = np.eye(15)[0]                  # 15組のうち、1番目の組（角と向かいの角）だけを使う
LIMITS = (10, 15, 20)                # 横切る人とみる草のマスの数（主な線は15）
HARDS = (1.4, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def rcsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def one(runs, seed, hard, **kw):
    """1つの歩きにくさ。返り値：最後の300人の草のマスの数［芝生×300］、踏まれないままの草での300人分、踏み跡のマス、歩く長さ、1つ目の芝生の終わりの草"""
    kw = dict(gates=CORNERS, pair_p=ONE, hard=hard, seed=seed, **kw)
    s = simulate(runs, **kw); b = simulate(runs, groups=30, grow=False, **kw)
    return s["grass"][:, -30:].reshape(runs, -1), b["grass"].reshape(runs, -1), cells(trail(s["trod"])), s["length"][:, -30:].mean((1, 2)), s["trod"][0]


def count(g, b, tr, ln):
    """横切る人の割合（%）など。幅は芝生1通りを1つの単位にし、0〜100%で切る"""
    pc = lambda v: [float(np.clip(100 * x, 0, 100)) for x in mean_band(v)]
    o = {"lawns": len(g), "bare": pc((b >= 15).mean(1)), "cross": pc((g >= 15).mean(1)), "cut_corner_pct": float(100 * ((g > 0) & (g < 15)).mean()), "no_grass_pct": float(100 * (g == 0).mean()),
         "bare_cut_corner_pct": float(100 * ((b > 0) & (b < 15)).mean())}
    for q in LIMITS:
        o[f"cross_{q}"] = float(100 * (g >= q).mean())
    v = (g >= 15).mean(1); o.update(lawns_all=int((v == 1).sum()), lawns_none=int((v == 0).sum()), lawns_between=int(((v > 0) & (v < 1)).sum()), trail=list(mean_band(tr)), length=float(ln.mean()), max_cells=int(g.max()))
    return o


def main():
    t0 = time.time(); got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["formula_sqrt2"] = float(np.sqrt(2))
    out["no_feel_cells"] = {str(h): int(simulate(1, groups=1, hard=h, feel=0, gates=CORNERS, pair_p=ONE, grow=False)["grass"].max()) for h in (1.41, 1.414, 1.4143, 1.415, 1.42)}
    rows, seedrows, lawns, maps, hist = [], [], [], [], []
    for h in HARDS:
        seeds = SEEDS if h != 1.4 else SEEDS[:1]; res = []
        for sd in seeds:
            r = one(RUNS, sd, h); res.append(r); c = count(*r[:4]); seedrows.append((h, sd, c["bare"][0], c["cross"][0], c["cross_10"], c["cross_20"], c["lawns_all"], c["lawns_none"], c["trail"][0]))
            lawns += [(h, sd, i + 1, float(100 * (g >= 15).mean()), int(n)) for i, (g, n) in enumerate(zip(r[0], r[2]))]
            if sd == 3609:
                maps += [(h, int(x), int(y), float(r[4][y, x])) for y, x in zip(*np.nonzero(r[4] > 0.05))]
        c = count(*(np.concatenate([r[k] for r in res]) for k in range(4))); rows.append((h, c)); g = np.concatenate([r[0] for r in res]); hist += [(h, k, int(n)) for k, n in enumerate(np.bincount(g.ravel(), minlength=33))]
        print(h, c["cross"], c["cross_10"], c["cross_20"], c["lawns_all"], c["lawns_none"], round(time.time() - t0), flush=True)
    out["main"] = {str(h): c for h, c in rows}
    out["seed_range_cross_pct"] = {str(h): [min(v), max(v)] for h in HARDS for v in [[r[3] for r in seedrows if r[0] == h]] if len(v) > 1}
    with open(RES / "a3609_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_hardness.csv", ["hardness", "lawns", "bare_cross_pct", "bare_low", "bare_high", "cross_pct", "low", "high", "cross_10cells_pct", "cross_20cells_pct", "cut_corner_pct", "no_grass_pct", "lawns_all", "lawns_between", "lawns_none", "trail_cells", "trail_low", "trail_high", "length_m"],
         [(h, c["lawns"], *c["bare"], *c["cross"], c["cross_10"], c["cross_20"], c["cut_corner_pct"], c["no_grass_pct"], c["lawns_all"], c["lawns_between"], c["lawns_none"], *c["trail"], c["length"]) for h, c in rows])
    wcsv(RES / "by_seed.csv", ["hardness", "seed", "bare_cross_pct", "cross_pct", "cross_10cells_pct", "cross_20cells_pct", "lawns_all", "lawns_none", "trail_cells"], seedrows)
    wcsv(DATA / "per_lawn.csv", ["hardness", "seed", "lawn", "cross_pct", "trail_cells"], lawns)
    wcsv(DATA / "lawn1_trod.csv", ["hardness", "x_m", "y_m", "trodden"], maps)
    wcsv(DATA / "grass_cells_last300.csv", ["hardness", "grass_cells", "people"], hist)
    print("main CPU", round(time.process_time(), 1))


CASES = (("ぶれ5%", 30, dict(feel=.05), (1.4, 1.45, 1.5)), ("ぶれ25%", 30, dict(feel=.25), (1.6, 1.7, 1.8, 1.9, 2.0)), ("16方向", 30, dict(ways=16), (1.5, 1.55, 1.6, 1.65, 1.7)))


def check():
    rows = []
    for nm, runs, kw, hs in CASES:
        for h in hs:
            c = count(*one(runs, 3609, h, **kw)[:4]); rows.append((nm, runs, h, c["bare"][0], *c["cross"], c["cross_10"], c["cross_20"], c["cut_corner_pct"], c["lawns_all"], c["lawns_none"], c["trail"][0])); print(rows[-1], flush=True)
    wcsv(RES / "cases.csv", ["case", "lawns", "hardness", "bare_cross_pct", "cross_pct", "low", "high", "cross_10cells_pct", "cross_20cells_pct", "cut_corner_pct", "lawns_all", "lawns_none", "trail_cells"], rows)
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
    H, S, C, G = num(RES / "by_hardness.csv"), num(RES / "by_seed.csv"), num(RES / "cases.csv"), num(DATA / "grass_cells_last300.csv"); x = [r["hardness"] for r in H]
    # 図1：歩きにくさと横切る人の割合
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.axvline(np.sqrt(2), color=INK, ls=":", lw=1.5); ax.text(np.sqrt(2) + .004, 50, "式の境目\n1.4142倍", fontsize=9.5, va="center")
    ax.plot([r["hardness"] for r in S], [r["cross_pct"] for r in S], "o", color=GRAY, ms=5, zorder=2, label="60通りずつ、場を作り直した6回")
    ax.plot(x, [r["bare_cross_pct"] for r in H], "s--", color=GREEN, lw=1.8, ms=5, label="踏まれていない草の300人")
    ax.plot(x, [r["cross_pct"] for r in H], "o-", color=BLUE, lw=2, ms=6, zorder=3, label="3,000人のうち最後の300人"); ax.vlines(x, [r["low"] for r in H], [r["high"] for r in H], color=INK, lw=1.3, zorder=4)
    for r in H:
        if r["hardness"] in (1.5, 1.55, 1.6, 1.65):
            ax.text(r["hardness"] + .008, r["cross_pct"] + 4, f1(r["cross_pct"]) + "%", fontsize=10, bbox=dict(fc="white", ec="none", pad=.3))
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x]); ax.set_ylim(-3, 108); ax.set_xlabel("踏まれていない草の歩きにくさ（舗装の何倍か）"); ax.set_ylabel("横切る人の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("感じ方が15%ぶれると、横切る人は式の境目を過ぎても残る")
    save(fig, "a3609_share_by_hardness.png", SRC + "。横切る人＝草を15マス以上通る人。1.4倍は芝生60通り、ほかは360通り。黒く短い縦線は幅")
    # 図2：1つ目の芝生
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, h in zip(axes, (1.5, 1.55, 1.6, 1.8)):
        t = trodden("hardness", h); draw_lawn(ax, t, f"歩きにくさ {h:g}倍\n踏み跡 {sum(v >= LINE for *_, v in t)}マス", gates=CORNERS, names=("出発", "行き先"))
    lawn_key(fig, y=-.07); save(fig, "a3609_lawn1.png", SRC + "。1つ目の芝生に3,000人が歩いたあと", y=-.08)
    # 図3：1人が通る草のマスの数
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.7), sharey=True)
    for ax, h in zip(axes, (1.5, 1.55, 1.6, 1.65)):
        g = [r for r in G if r["hardness"] == h]; n = sum(r["people"] for r in g); ax.bar([r["grass_cells"] for r in g], [100 * r["people"] / n for r in g], color=LIGHT, width=.9); ax.axvline(14.5, color=INK, ls="--", lw=1.2)
        ax.set_title(f"歩きにくさ {h:g}倍", fontsize=11.5); ax.set_xlabel("1人が通る草のマス"); ax.set_xlim(-1, 34); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    axes[0].set_ylabel("最後の300人の割合（%）"); axes[-1].text(15.3, axes[0].get_ylim()[1] * .9, "この線から右が\n横切る人", fontsize=9.5, va="top")
    fig.tight_layout(); save(fig, "a3609_grass_cells.png", SRC + "。芝生360通りの合計")
    # 図4：ぶれの大きさと動ける向き
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); ax.axvline(np.sqrt(2), color=INK, ls=":", lw=1.5); ax.text(np.sqrt(2) - .006, 50, "式の境目", fontsize=9.5, ha="right")
    ax.plot(x, [r["cross_pct"] for r in H], "o-", color=BLUE, lw=2, ms=6, label="ぶれ15%・8方向（主な場）")
    for nm, ls, mk, l in (("ぶれ5%", ":", "v", "ぶれ5%"), ("ぶれ25%", "--", "^", "ぶれ25%"), ("16方向", "-.", "D", "ぶれ15%・16方向")):
        r = [q for q in C if q["case"] == nm]; ax.plot([q["hardness"] for q in r], [q["cross_pct"] for q in r], ls=ls, marker=mk, color=GRAY, lw=1.8, ms=6, label=l)
    ax.set_ylim(-3, 108); ax.set_xlim(1.33, 2.05); ax.set_xlabel("踏まれていない草の歩きにくさ（舗装の何倍か）"); ax.set_ylabel("最後の300人のうち横切る人（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("横切る人が1%を切る境目は、ぶれの大きさで動く")
    save(fig, "a3609_cases.png", SRC + "。灰色の3本は芝生30通りずつ")


if __name__ == "__main__":
    {"main": main, "check": check, "fig": figures}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
