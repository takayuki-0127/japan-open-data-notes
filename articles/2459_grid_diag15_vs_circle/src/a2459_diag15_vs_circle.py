"""2459 斜めを1.5歩と数えると、10歩で届く範囲と、まっすぐの距離10の円の中のマスとは何マス食い違うのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は数え上げ（乱数なし）：
8方向で斜めを1.5歩（r8h）。10歩で届くマス＝max＋0.5×min≤10（八角形）、円の中のマス＝まっすぐの距離≤10（どちらも自分のマスを含む）。
食い違うマス＝届くのに円の外のマス＋円の中なのに届かないマス。
確かめ：n＝3〜20（r4・r8 とも並べる）、円の境を≤n＋0.5、歩数≥まっすぐの距離、
共通の場のふさいだ盤（p＝0.2、すり抜けない）で10歩で届くマスと円の中の通れるマスの食い違い。
場面の乱数は使わない（場面の種2459は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (make_field, field_check, FIELD_EXPECTED, steps_open, euclid, square_offsets,
                    free_cells, pick_starts, grid_steps, open_steps_from, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2459）"
N = 10
RULE = "r8h"


def counts(n, rule=RULE, half=False):
    R = int(np.ceil(n)) + 2
    dx, dy = square_offsets(R)
    m = steps_open(dx, dy, rule) <= n + 1e-9
    c = euclid(dx, dy) <= n + (0.5 if half else 0) + 1e-9
    a, b = int((m & ~c).sum()), int((~m & c).sum())
    return {"reach": int(m.sum()), "circle": int(c.sum()), "reach_not_circle": a, "circle_not_reach": b,
            "mismatch": a + b, "mismatch_share_of_circle_pct": 100 * (a + b) / int(c.sum())}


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
    miss = (s > N) & (e <= N + 1e-9)
    q1 = miss & (dx > 0) & (dy > 0)
    out["main"] = {"n": N, "rule": RULE, **c10,
                   "missing_by_quadrant": [int((miss & (dx > 0) & (dy > 0)).sum()), int((miss & (dx < 0) & (dy > 0)).sum()),
                                           int((miss & (dx < 0) & (dy < 0)).sum()), int((miss & (dx > 0) & (dy < 0)).sum())],
                   "missing_on_axes": int((miss & ((dx == 0) | (dy == 0))).sum()),
                   "missing_on_diagonal": int((miss & (np.abs(dx) == np.abs(dy))).sum()),
                   "missing_q1_cells": [[int(a), int(b), float(c), float(d)] for a, b, c, d in zip(dx[q1], dy[q1], s[q1], e[q1])],
                   "missing_steps_min_max": [float(s[miss].min()), float(s[miss].max())]}
    # ---- 確かめ：歩数≥まっすぐの距離（縦横30以内） ----
    gx, gy = square_offsets(30)
    gap = steps_open(gx, gy, RULE) - euclid(gx, gy)
    out["steps_minus_euclid_min_R30"] = float(gap.min())
    # ---- 確かめ：n＝3〜20、3つの決まり、境を≤n＋0.5 ----
    by_n = []
    for n in range(3, 21):
        row = {"n": n}
        for rule in ("r8h", "r4", "r8"):
            a, b = counts(n, rule), counts(n, rule, half=True)
            row[f"{rule}_reach"] = a["reach"]
            row[f"{rule}_mismatch"] = a["mismatch"]
            row[f"{rule}_mismatch_pct"] = a["mismatch_share_of_circle_pct"]
            row[f"{rule}_mismatch_half"] = b["mismatch"]
        row["circle"] = counts(n)["circle"]
        row["r8h_reach_not_circle"] = counts(n)["reach_not_circle"]
        by_n.append(row)
    out["by_n"] = by_n
    out["half_boundary_n10"] = counts(N, half=True)
    out["rules_n10"] = {rule: counts(N, rule) for rule in ("r4", "r8", "r8h")}
    out["rules_n10_half"] = {rule: counts(N, rule, half=True) for rule in ("r4", "r8", "r8h")}
    out["r8h_reach_not_circle_all_n_zero"] = all(row["r8h_reach_not_circle"] == 0 for row in by_n)
    print("count", round(time.time() - t0, 1))

    # ---- 確かめ：ふさいだ盤（p＝0.2、すり抜けない）。縦横10以内が盤に収まる出発のマスだけ ----
    u, perm, _ = field
    free = free_cells(u, 0.2)
    st = pick_starts(free, perm)
    B, H, W = free.shape
    sy, sx = st // W, st % W
    keep = (sx >= N) & (sx < W - N) & (sy >= N) & (sy < H - N)
    dist = grid_steps(free, st, RULE, "none")
    op = open_steps_from(st, H, W, RULE)
    yy, xx = np.mgrid[0:H, 0:W]
    eu = np.hypot(xx[None, None] - sx[:, :, None, None], yy[None, None] - sy[:, :, None, None])
    fr = free[:, None]
    rb = dist <= N + 1e-9
    circ = (eu <= N + 1e-9) & fr
    oct_ = (op <= N + 1e-9) & fr
    r_in = (rb & circ).sum(axis=(2, 3)); r_out = (rb & ~circ).sum(axis=(2, 3))
    c_free = circ.sum(axis=(2, 3)); o_free = oct_.sum(axis=(2, 3))
    blocked_ge_open = bool(np.all(dist[np.isfinite(dist)] >= op[np.isfinite(dist)] - 1e-9))
    del dist, op, eu, rb, circ, oct_
    k = keep
    mis_b = (c_free - r_in + r_out)[k]
    mis_o = (c_free - o_free)[k]
    out["board_check"] = {
        "p": 0.2, "cut": "none", "n_starts_inner": int(k.sum()),
        "mean_circle_free": float(c_free[k].mean()), "mean_octagon_free": float(o_free[k].mean()),
        "mean_reach_blocked": float((r_in + r_out)[k].mean()), "reach_not_circle_total": int(r_out[k].sum()),
        "mean_mismatch_open_octagon": float(mis_o.mean()), "mean_mismatch_blocked": float(mis_b.mean()),
        "mismatch_blocked_share_of_circle_free_pct": float(100 * mis_b.mean() / c_free[k].mean()),
        "mismatch_blocked_q10_q90": [float(np.quantile(mis_b, 0.1, method="inverted_cdf")),
                                     float(np.quantile(mis_b, 0.9, method="inverted_cdf"))],
        "blocked_steps_ge_open_steps_all_pairs": blocked_ge_open,
    }
    print("board", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2459_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_n.csv", "w", encoding="utf-8") as f:
        ks = list(by_n[0].keys()); f.write(",".join(ks) + "\n")
        for row in by_n:
            f.write(",".join(f"{row[x]:.6f}" if isinstance(row[x], float) else str(row[x]) for x in ks) + "\n")
    with open(DATA / "cells_n10.csv", "w", encoding="utf-8") as f:
        f.write("dx,dy,steps_r8h,euclid,reach10,circle10\n")
        for a, b, c, d in zip(dx, dy, s, e):
            f.write(f"{a},{b},{c:g},{d:.6f},{int(c <= N)},{int(d <= N + 1e-9)}\n")
    with open(DATA / "board_starts.csv", "w", encoding="utf-8") as f:
        f.write("board,start,x,y,inner,circle_free,octagon_free,reach_in_circle,reach_not_circle\n")
        for b in range(B):
            for j in range(st.shape[1]):
                f.write(f"{b + 1},{j + 1},{sx[b, j]},{sy[b, j]},{int(keep[b, j])},{c_free[b, j]},{o_free[b, j]},"
                        f"{r_in[b, j]},{r_out[b, j]}\n")

    # ---- 図1：八角形と円 ----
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
    ax.set_title(f"斜め1.5歩：食い違うのは{c10['mismatch']}マス（届くのに円の外は{c10['reach_not_circle']}）", fontsize=12)
    save(fig, "a2459_octagon_map.png", SRC + "。自分のマスは真ん中（白い点）", y=-0.08)

    # ---- 図2：n ごとの食い違い（円の中のマスに対する割合） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ns = [row["n"] for row in by_n]
    for rule, col, mk, lab in [("r4", GRAY, "^", "縦横4方向（ひし形）"), ("r8", ORANGE, "s", "斜めも1歩（四角）"),
                               ("r8h", BLUE, "o", "斜め1.5歩（八角形）")]:
        ax.plot(ns, [row[f"{rule}_mismatch_pct"] for row in by_n], marker=mk, color=col, ms=4, label=lab)
    ax.axvline(N, color=LIGHT, lw=1, zorder=0)
    ax.set_xticks(ns); ax.set_xlim(2.5, 20.5); ax.set_ylim(0, 80)
    ax.set_xlabel("届く範囲 n（歩）"); ax.set_ylabel("食い違うマス÷円の中のマス（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("斜め1.5歩の八角形は、3つの決まりの中でいちばん円に近い")
    save(fig, "a2459_mismatch_by_n.png", SRC + "。円の境はまっすぐの距離≤n")

    # ---- 図3：ふさいだ盤 ----
    bc = out["board_check"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lab = ["ふさがない盤\n（式）", "八角形の中の通れるマス\n（ふさいだ盤、式の形）", "ふさいだ盤で\n10歩で届くマス"]
    v = [c10["mismatch"], bc["mean_mismatch_open_octagon"], bc["mean_mismatch_blocked"]]
    ax.bar(range(3), v, color=[GRAY, BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{vv:.1f}" if i else f"{vv}", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, max(v) * 1.2)
    ax.set_ylabel("食い違うマスの数（1か所あたりの平均）")
    ax.set_title(f"2割ふさいだ盤（出発のマス{bc['n_starts_inner']}か所）では、食い違いが大きく増える", fontsize=12)
    save(fig, "a2459_board_check.png", SRC + "。共通の場の60×60の盤200枚、すり抜けない決まり、縦横10以内が盤に収まる出発のマスだけ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
