"""2467 縦横4方向の盤で歩数の同じ最短の道が何本もあるとき、まっすぐの線に近い道を選ぶ決まりと先に横へ進みきる決まりとで、道はまっすぐの線から最大何マス離れるのか？（マス目の距離）

企画139の共通の場（場の種2457）。縦横4方向（r4）、ふさいでいない盤。(0,0) から (dx,dy)（1≤dx,dy≤20 の400通り）。
最短の道は右へ dx 歩・上へ dy 歩の並べ方で、C(dx＋dy, dx) 本ある（どれも dx＋dy 歩）。
「まっすぐの線に近い道」：1歩ごとに、右・上のうち動いた先のマスの真ん中が (0,0)〜(dx,dy) の線に近いほうを選ぶ（同じなら横）。
「先に横へ進みきる道」：右へ dx 歩、そのあと上へ dy 歩。
「離れる」：道のマスの真ん中と線の距離（マス）。行き先ごとの最大と、400通りの最大・平均。
確かめ：行き先を40まで、同じとき縦を選ぶ、最短の道のうちで最大の離れがいちばん小さい道（並べ方を全部調べる代わりに、
マスごとに「そこまでの最大の離れの最小」を順に求める）、先に横へ進みきる道の式 dx×dy÷√(dx²＋dy²)。
場面の乱数は使わない（場面の種2467は使わない）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2467）"
M = 20
M2 = 40


def dev(x, y, dx, dy):
    """マス (x,y) の真ん中と、(0,0)〜(dx,dy) の線の距離"""
    return abs(x * dy - y * dx) / math.hypot(dx, dy)


def path_near(dx, dy, tie="h"):
    """まっすぐの線に近い道（同じなら tie＝"h" で横、"v" で縦）。マスの並びを返す"""
    x = y = 0
    pts = [(0, 0)]
    while (x, y) != (dx, dy):
        c = []
        if x < dx:
            c.append((abs((x + 1) * dy - y * dx), 0 if tie == "h" else 1, (x + 1, y)))
        if y < dy:
            c.append((abs(x * dy - (y + 1) * dx), 1 if tie == "h" else 0, (x, y + 1)))
        c.sort()
        x, y = c[0][2]
        pts.append((x, y))
    return pts


def path_L(dx, dy):
    return [(x, 0) for x in range(dx + 1)] + [(dx, y) for y in range(1, dy + 1)]


def max_dev(pts, dx, dy):
    return max(dev(x, y, dx, dy) for x, y in pts)


def best_minimax(dx, dy):
    """最短の道（右と上だけ）のうち、最大の離れがいちばん小さい道の、その最大の離れ"""
    INF = float("inf")
    b = [[INF] * (dy + 1) for _ in range(dx + 1)]
    for x in range(dx + 1):
        for y in range(dy + 1):
            d = dev(x, y, dx, dy)
            if x == 0 and y == 0:
                b[x][y] = d
                continue
            prev = min(b[x - 1][y] if x > 0 else INF, b[x][y - 1] if y > 0 else INF)
            b[x][y] = max(d, prev)
    return b[dx][dy]


def table(m):
    rows = []
    for dx in range(1, m + 1):
        for dy in range(1, m + 1):
            pn = path_near(dx, dy)
            pv = path_near(dx, dy, "v")
            pl = path_L(dx, dy)
            n_near, n_v, n_L = max_dev(pn, dx, dy), max_dev(pv, dx, dy), max_dev(pl, dx, dy)
            rows.append({"dx": dx, "dy": dy, "steps": dx + dy, "n_paths": math.comb(dx + dy, dx),
                         "euclid": math.hypot(dx, dy),
                         "near_max": n_near, "near_tie_v_max": n_v, "best_minimax": best_minimax(dx, dy),
                         "L_max": n_L, "L_formula": dx * dy / math.hypot(dx, dy),
                         "near_len": len(pn) - 1, "L_len": len(pl) - 1})
    return rows


def summ(rows, key):
    v = np.array([r[key] for r in rows])
    i = int(np.argmax(v))
    return {"max": float(v.max()), "mean": float(v.mean()), "min": float(v.min()),
            "argmax": [rows[i]["dx"], rows[i]["dy"]]}


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del field
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    rows = table(M)
    rows40 = table(M2)
    out["main"] = {"targets": len(rows), "near": summ(rows, "near_max"), "L": summ(rows, "L_max"),
                   "at_20_20": {"near_max": rows[-1]["near_max"], "L_max": rows[-1]["L_max"], "n_paths": rows[-1]["n_paths"]},
                   "all_paths_shortest": all(r["near_len"] == r["steps"] and r["L_len"] == r["steps"] for r in rows),
                   "L_formula_match": all(abs(r["L_max"] - r["L_formula"]) < 1e-9 for r in rows),
                   "near_equals_best_all": all(abs(r["near_max"] - r["best_minimax"]) < 1e-9 for r in rows),
                   "near_le_0707_all": all(r["near_max"] <= math.sqrt(0.5) + 1e-9 for r in rows),
                   "share_near_eq_0707": float(np.mean([abs(r["near_max"] - math.sqrt(0.5)) < 1e-9 for r in rows])),
                   "L_over_near_mean": float(np.mean([r["L_max"] / r["near_max"] for r in rows])),
                   "share_L_ge_1": float(np.mean([r["L_max"] >= 1 for r in rows])),
                   "share_L_ge_5": float(np.mean([r["L_max"] >= 5 for r in rows])),
                   "n_paths_20_20": math.comb(40, 20), "n_paths_median": float(np.median([r["n_paths"] for r in rows]))}
    out["check"] = {
        "tie_v": summ(rows, "near_tie_v_max"),
        "tie_v_equals_h_all": all(abs(r["near_max"] - r["near_tie_v_max"]) < 1e-9 for r in rows),
        "best_minimax": summ(rows, "best_minimax"),
        "to40": {"targets": len(rows40), "near": summ(rows40, "near_max"), "L": summ(rows40, "L_max"),
                 "near_equals_best_all": all(abs(r["near_max"] - r["best_minimax"]) < 1e-9 for r in rows40),
                 "L_formula_match": all(abs(r["L_max"] - r["L_formula"]) < 1e-9 for r in rows40)},
    }
    # 線からの離れの、dx＝dy（斜め45°）の並び
    out["diag_line"] = [{"d": r["dx"], "near_max": r["near_max"], "L_max": r["L_max"]} for r in rows if r["dx"] == r["dy"]]
    print("tables", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2467_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "targets_20.csv", rows)
    wcsv(RES / "targets_40.csv", rows40)
    ex_rows = []
    for (a, b) in ((20, 7), (20, 20)):
        for name, pts in (("near", path_near(a, b)), ("L", path_L(a, b))):
            for k, (x, y) in enumerate(pts):
                ex_rows.append({"target": f"{a}_{b}", "rule": name, "step": k, "x": x, "y": y, "dev": dev(x, y, a, b)})
    wcsv(DATA / "example_paths.csv", ex_rows)

    # ---- 図1：道の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (a, b) in zip(axes, ((20, 7), (20, 20))):
        pn, pl = path_near(a, b), path_L(a, b)
        ax.plot([0, a], [0, b], color=INK, lw=1.2, ls="--", label="まっすぐの線")
        ax.plot(*zip(*pl), color=ORANGE, lw=2.2, marker="s", ms=3.5, label="先に横へ進みきる道")
        ax.plot(*zip(*pn), color=BLUE, lw=2.2, marker="s", ms=3.5, label="まっすぐの線に近い道")
        ax.set_aspect("equal"); ax.set_xlim(-0.8, a + 0.8); ax.set_ylim(-0.8, b + 0.8)
        ax.set_xticks(range(0, a + 1, 5)); ax.set_yticks(range(0, b + 1, 5 if b > 10 else 1))
        ax.grid(color=LIGHT, lw=0.5)
        ax.set_title(f"(0,0)→({a},{b})：{a + b}歩、最短の道 {math.comb(a + b, a):,}本\n"
                     f"最大の離れ 近い道 {max_dev(pn, a, b):.3f}・横へ進みきる道 {max_dev(pl, a, b):.3f}マス", fontsize=10)
        ax.set_xlabel("横（マス）")
    axes[0].set_ylabel("縦（マス）")
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a2467_paths_example.png", SRC + "。縦横4方向、ふさいでいない盤")

    # ---- 図2：行き先ごとの最大の離れ ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, tt, cm in ((axes[0], "near_max", "まっすぐの線に近い道", "Blues"), (axes[1], "L_max", "先に横へ進みきる道", "Oranges")):
        g = np.zeros((M, M))
        for r in rows:
            g[r["dy"] - 1, r["dx"] - 1] = r[key]
        im = ax.imshow(g, origin="lower", extent=(0.5, M + 0.5, 0.5, M + 0.5), cmap=cm,
                       vmin=0.4 if key == "near_max" else 0, vmax=g.max())
        ax.set_title(f"{tt}（400通りの最大 {g.max():.3f}、平均 {g.mean():.3f}）", fontsize=10)
        ax.set_xlabel("行き先の横 dx（マス）"); ax.set_ylabel("行き先の縦 dy（マス）")
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks([1, 5, 10, 15, 20])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("最大の離れ（マス）", fontsize=9)
    fig.suptitle("行き先ごとの、道のマスとまっすぐの線の最大の離れ（色の目盛りは左右で違う）", y=1.01)
    fig.tight_layout()
    save(fig, "a2467_max_gap_map.png", SRC + "。縦横4方向、ふさいでいない盤", y=-0.03)

    # ---- 図3：最大の離れの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vn = np.array([r["near_max"] for r in rows]); vl = np.array([r["L_max"] for r in rows])
    bins = np.arange(0, 15, 0.5)
    ax.hist(vl, bins=bins, color=ORANGE, alpha=0.85, label=f"先に横へ進みきる道（平均 {vl.mean():.3f}）")
    ax.hist(vn, bins=bins, color=BLUE, alpha=0.85, label=f"まっすぐの線に近い道（平均 {vn.mean():.3f}）")
    ax.set_xlabel("道のマスとまっすぐの線の最大の離れ（マス）"); ax.set_ylabel("行き先の数（400通りのうち）")
    ax.set_title("1≤dx・dy≤20 の400の行き先での最大の離れ")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2467_max_gap_hist.png", SRC + "。縦横4方向、ふさいでいない盤")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
