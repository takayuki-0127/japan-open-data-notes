"""2457 縦横4方向だけ動ける盤で、10歩で届くマスは何マスあり、まっすぐの距離10の円の中のマスの何%なのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は数え上げ（乱数なし）：
縦横4方向（r4）で10歩で届くマス＝|dx|＋|dy|≤10、円の中のマス＝まっすぐの距離≤10（どちらも自分のマスを含む）。
確かめ：n＝3〜20、円の境を≤n＋0.5、共通の場のふさいだ盤（p＝0.2、すり抜けない）で10歩で届くマス。
場面の乱数は使わない（場面の種2457は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (make_field, field_check, FIELD_EXPECTED, reach_mask, reach_count, steps_open, euclid, square_offsets,
                    free_cells, pick_starts, grid_steps, open_steps_from, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2457）"
N = 10
RULE = "r4"


def counts(n, rule=RULE, half=False):
    """n 歩で届くマス、円の中のマス（half なら境を≤n＋0.5）、届くのに円の外、円の中なのに届かない"""
    R = int(np.ceil(n)) + 2
    dx, dy = square_offsets(R)
    m = steps_open(dx, dy, rule) <= n + 1e-9
    c = euclid(dx, dy) <= n + (0.5 if half else 0) + 1e-9
    return {"reach": int(m.sum()), "circle": int(c.sum()), "reach_not_circle": int((m & ~c).sum()),
            "circle_not_reach": int((~m & c).sum())}


def board_reach(u, perm, rule=RULE, n=N, cut="none", p=0.2, margin=N):
    """ふさいだ盤：出発のマスのうち、縦横 n 以内が盤の中に収まるもの（x・y が margin〜59−margin）について、
    n 歩以内で届くマスの数（出発のマスを含む）と、ふさいでいない盤の決まりの形・円の中の通れるマスの数"""
    free = free_cells(u, p)
    st = pick_starts(free, perm)
    B, H, W = free.shape
    dist = grid_steps(free, st, rule, cut)
    op = open_steps_from(st, H, W, rule)
    sy, sx = st // W, st % W
    yy, xx = np.mgrid[0:H, 0:W]
    eu = np.hypot(xx[None, None] - sx[:, :, None, None], yy[None, None] - sy[:, :, None, None])
    fr = free[:, None]
    rb = dist <= n + 1e-9
    circ = eu <= n + 1e-9
    out = {"reach_blocked": rb.sum(axis=(2, 3)), "shape_free": ((op <= n + 1e-9) & fr).sum(axis=(2, 3)),
           "circle_free": (circ & fr).sum(axis=(2, 3)), "reach_in_circle": (rb & circ).sum(axis=(2, 3)),
           "reach_not_circle": (rb & ~circ).sum(axis=(2, 3))}
    keep = (sx >= margin) & (sx < W - margin) & (sy >= margin) & (sy < H - margin)
    del dist, op, eu
    return out, keep, st, W


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値（数え上げ） ----
    c10 = counts(N)
    out["main"] = {
        "n": N, "rule": RULE, **c10,
        "share_of_circle_pct": 100 * c10["reach"] / c10["circle"],
        "formula_reach_2n2_2n_1": 2 * N * N + 2 * N + 1,
        "limit_2_over_pi_pct": 100 * 2 / np.pi,
        "area_ratio_2n2_over_pin2_pct": 100 * 2 * N * N / (np.pi * N * N),
    }
    # ---- 確かめ：n＝3〜20、境を≤n＋0.5 ----
    by_n = []
    for n in range(3, 21):
        a, b = counts(n), counts(n, half=True)
        by_n.append({"n": n, "reach": a["reach"], "formula": 2 * n * n + 2 * n + 1, "circle": a["circle"],
                     "share_pct": 100 * a["reach"] / a["circle"], "circle_not_reach": a["circle_not_reach"],
                     "circle_half": b["circle"], "share_half_pct": 100 * b["reach"] / b["circle"],
                     "reach_not_circle": a["reach_not_circle"]})
    out["by_n"] = by_n
    h10 = counts(N, half=True)
    out["half_boundary_n10"] = {**h10, "share_of_circle_pct": 100 * h10["reach"] / h10["circle"]}
    out["formula_all_match"] = all(r["reach"] == r["formula"] for r in by_n)
    out["reach_inside_circle_all_n"] = all(r["reach_not_circle"] == 0 for r in by_n)
    print("count", round(time.time() - t0, 1))

    # ---- 確かめ：ふさいだ盤（p＝0.2、すり抜けない） ----
    u, perm, _ = field
    br, keep, st, W = board_reach(u, perm)
    k = keep
    rb, sf, cf = br["reach_blocked"][k], br["shape_free"][k], br["circle_free"][k]
    out["board_check"] = {
        "p": 0.2, "cut": "none", "n_starts_all": int(keep.size), "n_starts_inner": int(k.sum()),
        "mean_reach_blocked": float(rb.mean()), "mean_diamond_free": float(sf.mean()), "mean_circle_free": float(cf.mean()),
        "reach_blocked_share_of_317_pct": float(100 * rb.mean() / c10["circle"]),
        "reach_blocked_over_circle_free_pct": float(100 * rb.mean() / cf.mean()),
        "reach_blocked_over_diamond_free_pct": float(100 * rb.mean() / sf.mean()),
        "reach_not_circle_total": int(br["reach_not_circle"][k].sum()),
        "reach_blocked_q10_q90": [float(np.quantile(rb, 0.1, method="inverted_cdf")), float(np.quantile(rb, 0.9, method="inverted_cdf"))],
    }
    print("board", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2457_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_n.csv", "w", encoding="utf-8") as f:
        ks = list(by_n[0].keys()); f.write(",".join(ks) + "\n")
        for r in by_n:
            f.write(",".join(f"{r[x]:.6f}" if isinstance(r[x], float) else str(r[x]) for x in ks) + "\n")
    dx, dy = square_offsets(12)
    s = steps_open(dx, dy, RULE); e = euclid(dx, dy)
    with open(DATA / "cells_n10.csv", "w", encoding="utf-8") as f:
        f.write("dx,dy,steps_r4,euclid,reach10,circle10\n")
        for a, b, c, d in zip(dx, dy, s, e):
            f.write(f"{a},{b},{c:g},{d:.6f},{int(c <= N)},{int(d <= N + 1e-9)}\n")
    B, K = keep.shape
    with open(DATA / "board_starts.csv", "w", encoding="utf-8") as f:
        f.write("board,start,x,y,inner,reach_blocked,diamond_free,circle_free\n")
        for b in range(B):
            for j in range(K):
                f.write(f"{b + 1},{j + 1},{st[b, j] % W},{st[b, j] // W},{int(keep[b, j])},{br['reach_blocked'][b, j]},"
                        f"{br['shape_free'][b, j]},{br['circle_free'][b, j]}\n")

    # ---- 図1：ひし形と円 ----
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    R = 11
    m = (np.abs(dx) <= R) & (np.abs(dy) <= R)
    for a, b, c, d in zip(dx[m], dy[m], s[m], e[m]):
        if c <= N:
            col = BLUE
        elif d <= N + 1e-9:
            col = ORANGE
        else:
            col = "#eeeeec"
        ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.6))
    ax.add_patch(Circle((0, 0), N, fill=False, ec=INK, lw=1.2, ls="--"))
    ax.plot(0, 0, "o", color="white", ms=4)
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
    ax.set_xlabel("横の差 dx（マス）"); ax.set_ylabel("縦の差 dy（マス）")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=BLUE, label=f"10歩で届くマス（{c10['reach']}）"))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=ORANGE, label=f"円の中なのに届かないマス（{c10['circle_not_reach']}）"))
    ax.plot([], [], ls="--", color=INK, label="まっすぐの距離10の円")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)
    ax.set_title(f"縦横4方向：10歩で届くのは円の中のマス{c10['circle']}のうち{c10['reach']}", fontsize=12)
    save(fig, "a2457_reach_map.png", SRC + "。自分のマスは真ん中（白い点）", y=-0.08)

    # ---- 図2：n ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ns = [r["n"] for r in by_n]
    ax.plot(ns, [r["share_pct"] for r in by_n], "o-", color=BLUE, ms=4, label="円の境：まっすぐの距離≤n（既定）")
    ax.plot(ns, [r["share_half_pct"] for r in by_n], "s--", color=ORANGE, ms=3.5, label="円の境：まっすぐの距離≤n＋0.5（確かめ）")
    ax.axhline(100 * 2 / np.pi, color=GRAY, lw=1)
    ax.text(20.3, 100 * 2 / np.pi, "2/π\n63.66%", va="center", fontsize=8.5, color=GRAY)
    ax.axvline(N, color=LIGHT, lw=1, zorder=0)
    ax.set_xticks(ns); ax.set_xlim(2.5, 21.5); ax.set_ylim(55, 90)
    ax.set_xlabel("届く範囲 n（歩）"); ax.set_ylabel("届くマス÷円の中のマス（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("届く範囲を広げると、割合は面積の比2/πに近づく")
    save(fig, "a2457_share_by_n.png", SRC + "。縦の軸は55%から")

    # ---- 図3：ふさいだ盤 ----
    bc = out["board_check"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lab = ["円の中のマス\n（ふさがない）", "円の中の\n通れるマス", "ひし形の中の\n通れるマス", "ふさいだ盤で\n10歩で届くマス"]
    v = [c10["circle"], bc["mean_circle_free"], bc["mean_diamond_free"], bc["mean_reach_blocked"]]
    ax.bar(range(4), v, color=[GRAY, LIGHT, BLUE, ORANGE], width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 5, f"{vv:.1f}" if i else f"{vv}", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 360)
    ax.set_ylabel("マスの数（出発のマス1か所あたりの平均）")
    ax.set_title(f"2割ふさいだ盤（出発のマス{bc['n_starts_inner']}か所）では、届くマスはさらに減る", fontsize=12)
    save(fig, "a2457_board_check.png", SRC + "。共通の場の60×60の盤200枚、縦横10以内が盤に収まる出発のマスだけ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
