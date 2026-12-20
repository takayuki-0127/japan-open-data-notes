"""2458 斜めも1歩と数える8方向の盤では、10歩で届く範囲は四角になり、まっすぐの距離10の円の中のマスより何%多いのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は数え上げ（乱数なし）：
8方向（r8）で10歩で届くマス＝max(|dx|,|dy|)≤10（21×21の四角）、円の中のマス＝まっすぐの距離≤10（どちらも自分のマスを含む）。
確かめ：n＝3〜20、円の境を≤n＋0.5、四角の中で円の外のマスの場所、
共通の場のふさいだ盤（p＝0.2）で、すり抜けない決まり（既定）とすり抜けてよい決まりの10歩で届くマス。
場面の乱数は使わない（場面の種2458は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (make_field, field_check, FIELD_EXPECTED, steps_open, euclid, square_offsets,
                    free_cells, pick_starts, grid_steps, open_steps_from, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2458）"
N = 10
RULE = "r8"


def counts(n, rule=RULE, half=False):
    R = int(np.ceil(n)) + 2
    dx, dy = square_offsets(R)
    m = steps_open(dx, dy, rule) <= n + 1e-9
    c = euclid(dx, dy) <= n + (0.5 if half else 0) + 1e-9
    return {"reach": int(m.sum()), "circle": int(c.sum()), "reach_not_circle": int((m & ~c).sum()),
            "circle_not_reach": int((~m & c).sum())}


def board_reach(free, st, rule, cut, n=N):
    """ふさいだ盤：出発のマスごとに、n 歩以内で届くマス（出発のマスを含む）を円の中と外に分けて数える。
    あわせて、ふさいでいない盤の決まりの形の中の通れるマスも円の中と外に分けて数える"""
    B, H, W = free.shape
    dist = grid_steps(free, st, rule, cut)
    op = open_steps_from(st, H, W, rule)
    sy, sx = st // W, st % W
    yy, xx = np.mgrid[0:H, 0:W]
    eu = np.hypot(xx[None, None] - sx[:, :, None, None], yy[None, None] - sy[:, :, None, None])
    fr = free[:, None]
    rb = dist <= n + 1e-9
    sh = (op <= n + 1e-9) & fr
    circ = eu <= n + 1e-9
    out = {"reach_in_circle": (rb & circ).sum(axis=(2, 3)), "reach_not_circle": (rb & ~circ).sum(axis=(2, 3)),
           "shape_in_circle": (sh & circ).sum(axis=(2, 3)), "shape_not_circle": (sh & ~circ).sum(axis=(2, 3)),
           "circle_free": (circ & fr).sum(axis=(2, 3))}
    del dist, op, eu
    return out


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値（数え上げ） ----
    c10 = counts(N)
    dx, dy = square_offsets(N + 2)
    s = steps_open(dx, dy, RULE); e = euclid(dx, dy)
    extra = (s <= N) & (e > N + 1e-9)
    ex_e = e[extra]
    ax_, ay_ = np.abs(dx[extra]), np.abs(dy[extra])
    out["main"] = {
        "n": N, "rule": RULE, **c10,
        "more_than_circle_pct": 100 * (c10["reach"] / c10["circle"] - 1),
        "formula_reach_2n_1_sq": (2 * N + 1) ** 2,
        "limit_4_over_pi_minus_1_pct": 100 * (4 / np.pi - 1),
        "extra_by_quadrant": [int(((dx[extra] > 0) & (dy[extra] > 0)).sum()), int(((dx[extra] < 0) & (dy[extra] > 0)).sum()),
                              int(((dx[extra] < 0) & (dy[extra] < 0)).sum()), int(((dx[extra] > 0) & (dy[extra] < 0)).sum())],
        "extra_on_axes": int(((dx[extra] == 0) | (dy[extra] == 0)).sum()),
        "extra_min_abs_coord_min": int(np.minimum(ax_, ay_).min()),
        "extra_euclid_min_max_mean": [float(ex_e.min()), float(ex_e.max()), float(ex_e.mean())],
        "extra_both_ge5": int(((ax_ >= 5) & (ay_ >= 5)).sum()),
    }
    # ---- 確かめ：n＝3〜20、境を≤n＋0.5 ----
    by_n = []
    for n in range(3, 21):
        a, b = counts(n), counts(n, half=True)
        by_n.append({"n": n, "reach": a["reach"], "formula": (2 * n + 1) ** 2, "circle": a["circle"],
                     "more_pct": 100 * (a["reach"] / a["circle"] - 1), "reach_not_circle": a["reach_not_circle"],
                     "circle_half": b["circle"], "more_half_pct": 100 * (b["reach"] / b["circle"] - 1),
                     "circle_not_reach": a["circle_not_reach"]})
    out["by_n"] = by_n
    h10 = counts(N, half=True)
    out["half_boundary_n10"] = {**h10, "more_than_circle_pct": 100 * (h10["reach"] / h10["circle"] - 1)}
    out["formula_all_match"] = all(r["reach"] == r["formula"] for r in by_n)
    out["circle_inside_reach_all_n"] = all(r["circle_not_reach"] == 0 for r in by_n)
    print("count", round(time.time() - t0, 1))

    # ---- 確かめ：ふさいだ盤（p＝0.2）。縦横10以内が盤に収まる出発のマスだけ ----
    u, perm, _ = field
    free = free_cells(u, 0.2)
    st = pick_starts(free, perm)
    B, H, W = free.shape
    sy, sx = st // W, st % W
    keep = (sx >= N) & (sx < W - N) & (sy >= N) & (sy < H - N)
    bc = {"p": 0.2, "n_starts_inner": int(keep.sum())}
    raw = {}
    for cut in ("none", "all"):
        r = board_reach(free, st, RULE, cut)
        raw[cut] = r
        ri, ro = r["reach_in_circle"][keep], r["reach_not_circle"][keep]
        bc[cut] = {"mean_reach": float((ri + ro).mean()), "mean_reach_in_circle": float(ri.mean()),
                   "mean_reach_not_circle": float(ro.mean()),
                   "more_than_circle_free_pct": float(100 * ((ri + ro).mean() / r["circle_free"][keep].mean() - 1)),
                   "more_than_317_pct": float(100 * ((ri + ro).mean() / c10["circle"] - 1))}
        print("board", cut, round(time.time() - t0, 1))
    r = raw["none"]
    bc["mean_circle_free"] = float(r["circle_free"][keep].mean())
    bc["mean_square_free"] = float((r["shape_in_circle"] + r["shape_not_circle"])[keep].mean())
    bc["mean_square_free_not_circle"] = float(r["shape_not_circle"][keep].mean())
    out["board_check"] = bc

    # ---- 書き出し ----
    with open(RES / "a2458_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_n.csv", "w", encoding="utf-8") as f:
        ks = list(by_n[0].keys()); f.write(",".join(ks) + "\n")
        for row in by_n:
            f.write(",".join(f"{row[x]:.6f}" if isinstance(row[x], float) else str(row[x]) for x in ks) + "\n")
    with open(DATA / "cells_n10.csv", "w", encoding="utf-8") as f:
        f.write("dx,dy,steps_r8,euclid,reach10,circle10\n")
        for a, b, c, d in zip(dx, dy, s, e):
            f.write(f"{a},{b},{c:g},{d:.6f},{int(c <= N)},{int(d <= N + 1e-9)}\n")
    with open(DATA / "board_starts.csv", "w", encoding="utf-8") as f:
        f.write("board,start,x,y,inner,circle_free,square_free_in_circle,square_free_not_circle,"
                "reach_none_in_circle,reach_none_not_circle,reach_all_in_circle,reach_all_not_circle\n")
        for b in range(B):
            for j in range(st.shape[1]):
                f.write(f"{b + 1},{j + 1},{sx[b, j]},{sy[b, j]},{int(keep[b, j])},{r['circle_free'][b, j]},"
                        f"{r['shape_in_circle'][b, j]},{r['shape_not_circle'][b, j]},"
                        f"{raw['none']['reach_in_circle'][b, j]},{raw['none']['reach_not_circle'][b, j]},"
                        f"{raw['all']['reach_in_circle'][b, j]},{raw['all']['reach_not_circle'][b, j]}\n")

    # ---- 図1：四角と円 ----
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    R = 11
    m = (np.abs(dx) <= R) & (np.abs(dy) <= R)
    for a, b, c, d in zip(dx[m], dy[m], s[m], e[m]):
        col = (BLUE if d <= N + 1e-9 else ORANGE) if c <= N else "#eeeeec"
        ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.6))
    ax.add_patch(Circle((0, 0), N, fill=False, ec=INK, lw=1.2, ls="--"))
    ax.plot(0, 0, "o", color="white", ms=4)
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
    ax.set_xlabel("横の差 dx（マス）"); ax.set_ylabel("縦の差 dy（マス）")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=BLUE, label=f"届いて円の中のマス（{c10['circle']}）"))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=ORANGE, label=f"届くのに円の外のマス（{c10['reach_not_circle']}）"))
    ax.plot([], [], ls="--", color=INK, label="まっすぐの距離10の円")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)
    ax.set_title(f"斜めも1歩：10歩で届くのは21×21の四角の{c10['reach']}マス", fontsize=12)
    save(fig, "a2458_square_map.png", SRC + "。自分のマスは真ん中（白い点）", y=-0.08)

    # ---- 図2：n ごとの多さ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ns = [row["n"] for row in by_n]
    ax.plot(ns, [row["more_pct"] for row in by_n], "o-", color=BLUE, ms=4, label="円の境：まっすぐの距離≤n（既定）")
    ax.plot(ns, [row["more_half_pct"] for row in by_n], "s--", color=ORANGE, ms=3.5, label="円の境：まっすぐの距離≤n＋0.5（確かめ）")
    lim = 100 * (4 / np.pi - 1)
    ax.axhline(lim, color=GRAY, lw=1)
    ax.text(20.3, lim, "4/π−1\n27.32%", va="center", fontsize=8.5, color=GRAY)
    ax.axvline(N, color=LIGHT, lw=1, zorder=0)
    ax.set_xticks(ns); ax.set_xlim(2.5, 21.5); ax.set_ylim(0, 75)
    ax.set_xlabel("届く範囲 n（歩）"); ax.set_ylabel("四角のマスが円の中のマスより多い割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("届く範囲を広げると、多さは面積の比4/π−1に近づく")
    save(fig, "a2458_more_by_n.png", SRC)

    # ---- 図3：ふさいだ盤 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    lab = ["ふさがない盤\n（式）", "四角の中の\n通れるマス", "ふさいだ盤で届く\n（すり抜けない）", "ふさいだ盤で届く\n（すり抜けてよい）"]
    vin = [c10["circle"], bc["mean_square_free"] - bc["mean_square_free_not_circle"], bc["none"]["mean_reach_in_circle"],
           bc["all"]["mean_reach_in_circle"]]
    vout = [c10["reach_not_circle"], bc["mean_square_free_not_circle"], bc["none"]["mean_reach_not_circle"],
            bc["all"]["mean_reach_not_circle"]]
    x = np.arange(4)
    ax.bar(x, vin, color=BLUE, width=0.6, label="円の中")
    ax.bar(x, vout, bottom=vin, color=ORANGE, width=0.6, label="円の外")
    for i in range(4):
        tot = vin[i] + vout[i]
        ax.text(i, tot + 6, f"{tot:.1f}" if i else f"{tot:g}", ha="center", fontsize=9)
        ax.text(i, vin[i] + vout[i] / 2, f"{vout[i]:.1f}" if i else f"{vout[i]:g}", ha="center", va="center", fontsize=8.5, color="white")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 500)
    ax.set_ylabel("10歩で届くマスの数（出発のマス1か所あたりの平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"2割ふさいだ盤（出発のマス{bc['n_starts_inner']}か所）でも、円の外まで届くマスが残る", fontsize=12)
    save(fig, "a2458_board_check.png", SRC + "。共通の場の60×60の盤200枚、縦横10以内が盤に収まる出発のマスだけ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
