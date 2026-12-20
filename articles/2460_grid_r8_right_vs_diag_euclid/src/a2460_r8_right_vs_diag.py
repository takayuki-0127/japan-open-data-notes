"""2460 斜めも1歩の盤では、右へ10マスと斜めに10マスは同じ10歩なのに、まっすぐの距離は何倍違うのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は式どおり（乱数なし）：
8方向（r8）で右へ10マス＝(10,0)、斜めに10マス＝(10,10)。どちらも10歩。まっすぐの距離は10と10√2。
あわせて、r8 でちょうど10歩のマス（max(|dx|,|dy|)＝10 の80マス）のまっすぐの距離の最小・最大・平均を数える。
確かめ：同じ2点の r4・r8h の歩数、n＝1〜20 の倍と平均、
共通の場のふさいだ盤（p＝0.2、すり抜けない）でちょうど10歩の組のまっすぐの距離。
場面の乱数は使わない（場面の種2460は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, steps_open, euclid, square_offsets,
                    free_cells, pick_starts, grid_steps, pair_mask, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2460）"
N = 10
RULE = "r8"


def ring(n, rule=RULE):
    dx, dy = square_offsets(int(np.ceil(n)) * 2 + 2)
    m = np.abs(steps_open(dx, dy, rule) - n) < 1e-9
    return dx[m], dy[m], euclid(dx[m], dy[m])


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値（式） ----
    pts = {"right": (N, 0), "diag": (N, N)}
    steps = {k: {rule: float(steps_open(a, b, rule)) for rule in ("r8", "r4", "r8h")} for k, (a, b) in pts.items()}
    eu = {k: float(euclid(a, b)) for k, (a, b) in pts.items()}
    rx, ry, re = ring(N)
    out["main"] = {
        "n": N, "rule": RULE, "steps": steps, "euclid": eu, "ratio_diag_over_right": eu["diag"] / eu["right"],
        "sqrt2": float(np.sqrt(2)),
        "ring_n_cells": int(len(re)), "ring_euclid_min": float(re.min()), "ring_euclid_max": float(re.max()),
        "ring_euclid_mean": float(re.mean()), "ring_euclid_median": float(np.quantile(re, 0.5, method="inverted_cdf")),
        "ring_max_over_min": float(re.max() / re.min()),
        "ring_share_euclid_ge_12_pct": float(100 * np.mean(re >= 12 - 1e-9)),
        "ring_mean_minus_n": float(re.mean() - N),
    }
    # ---- 確かめ：n＝1〜20 ----
    by_n = []
    for n in range(1, 21):
        _, _, e_ = ring(n)
        by_n.append({"n": n, "ring_cells": int(len(e_)), "euclid_right": float(euclid(n, 0)), "euclid_diag": float(euclid(n, n)),
                     "ratio": float(euclid(n, n) / euclid(n, 0)), "ring_euclid_mean": float(e_.mean()),
                     "ring_mean_over_n": float(e_.mean() / n), "r4_steps_diag": float(steps_open(n, n, "r4")),
                     "r8h_steps_diag": float(steps_open(n, n, "r8h"))})
    out["by_n"] = by_n
    out["ratio_same_all_n"] = bool(all(abs(r["ratio"] - np.sqrt(2)) < 1e-12 for r in by_n))
    # 10歩の外周の1辺（(10,k)、k＝0〜10）
    edge = [{"dx": N, "dy": k, "euclid": float(euclid(N, k)), "r8": float(steps_open(N, k, "r8")),
             "r4": float(steps_open(N, k, "r4")), "r8h": float(steps_open(N, k, "r8h"))} for k in range(N + 1)]
    out["edge_n10"] = edge
    print("count", round(time.time() - t0, 1))

    # ---- 確かめ：ふさいだ盤（p＝0.2、すり抜けない）で、ちょうど10歩の組 ----
    u, perm, _ = field
    free = free_cells(u, 0.2)
    st = pick_starts(free, perm)
    B, H, W = free.shape
    dist = grid_steps(free, st, RULE, "none")
    pm = pair_mask(dist, st, W)
    sy, sx = st // W, st % W
    yy, xx = np.mgrid[0:H, 0:W]
    ddx = xx[None, None] - sx[:, :, None, None]
    ddy = yy[None, None] - sy[:, :, None, None]
    m10 = pm & (np.abs(dist - N) < 1e-9)
    be = euclid(ddx[m10], ddy[m10])
    bo = steps_open(ddx[m10], ddy[m10], RULE)
    # ふさいだ盤でも10歩のまま（ふさいでいない盤で10歩）の組と、回り道で10歩になった組
    straight = np.abs(bo - N) < 1e-9
    om = pm & (np.abs(steps_open(ddx, ddy, RULE) - N) < 1e-9)
    de = euclid(ddx[om], ddy[om])
    ds = dist[om]
    kk = np.minimum(np.abs(ddx[om]), np.abs(ddy[om]))
    by_k = [{"k": k, "dx_dy_example": f"(10,{k})", "euclid": float(euclid(N, k)), "n_pairs": int((kk == k).sum()),
             "mean_blocked_steps": float(ds[kk == k].mean()),
             "share_still_10_pct": float(100 * np.mean(np.abs(ds[kk == k] - N) < 1e-9))} for k in range(N + 1)]
    del dist, ddx, ddy
    out["board_check"] = {
        "p": 0.2, "cut": "none", "n_pairs_blocked10": int(m10.sum()),
        "blocked10_euclid_min": float(be.min()), "blocked10_euclid_max": float(be.max()), "blocked10_euclid_mean": float(be.mean()),
        "blocked10_euclid_q10_q90": [float(np.quantile(be, 0.1, method="inverted_cdf")), float(np.quantile(be, 0.9, method="inverted_cdf"))],
        "blocked10_share_open_also10_pct": float(100 * straight.mean()),
        "blocked10_open_steps_mean": float(bo.mean()),
        "open10_n_pairs": int(om.sum()), "open10_mean_blocked_steps": float(ds.mean()),
        "open10_share_blocked_still10_pct": float(100 * np.mean(np.abs(ds - N) < 1e-9)),
        "open10_axis_mean_blocked_steps": float(ds[np.abs(de - N) < 1e-9].mean()),
        "open10_diag_mean_blocked_steps": float(ds[np.abs(de - N * np.sqrt(2)) < 1e-9].mean()),
        "open10_axis_n": int(np.sum(np.abs(de - N) < 1e-9)), "open10_diag_n": int(np.sum(np.abs(de - N * np.sqrt(2)) < 1e-9)),
        "open10_by_k": by_k,
    }
    print("board", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2460_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_n.csv", "w", encoding="utf-8") as f:
        ks = list(by_n[0].keys()); f.write(",".join(ks) + "\n")
        for row in by_n:
            f.write(",".join(f"{row[x]:.6f}" if isinstance(row[x], float) else str(row[x]) for x in ks) + "\n")
    with open(DATA / "ring_n10.csv", "w", encoding="utf-8") as f:
        f.write("dx,dy,euclid\n")
        for a, b, c in zip(rx, ry, re):
            f.write(f"{a},{b},{c:.6f}\n")
    with open(DATA / "edge_n10.csv", "w", encoding="utf-8") as f:
        f.write("dx,dy,euclid,steps_r8,steps_r4,steps_r8h\n")
        for r in edge:
            f.write(f"{r['dx']},{r['dy']},{r['euclid']:.6f},{r['r8']:g},{r['r4']:g},{r['r8h']:g}\n")
    with open(DATA / "board_open10_by_k.csv", "w", encoding="utf-8") as f:
        f.write("k,example,euclid,n_pairs,mean_blocked_steps,share_still_10_pct\n")
        for r in by_k:
            f.write(f"{r['k']},{r['dx_dy_example']},{r['euclid']:.6f},{r['n_pairs']},{r['mean_blocked_steps']:.6f},{r['share_still_10_pct']:.6f}\n")

    # ---- 図1：10歩のマスとまっすぐの距離 ----
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    R = 11
    cmap = plt.get_cmap("Blues")
    for a, b, c in zip(rx, ry, re):
        ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, facecolor=cmap(0.25 + 0.7 * (c - 10) / (10 * np.sqrt(2) - 10)),
                                   edgecolor="white", lw=0.6))
    ax.plot(0, 0, "s", color=INK, ms=5)
    ax.annotate("", xy=(10, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.annotate("", xy=(10, 10), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.text(5, -1.3, "右へ10マス：10", ha="center", fontsize=9, color=INK)
    ax.text(5.9, 4.3, "斜めに10マス：14.142", ha="center", va="center", fontsize=9, color=INK, rotation=45)
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
    ax.set_xlabel("横の差 dx（マス）"); ax.set_ylabel("縦の差 dy（マス）")
    sm = plt.cm.ScalarMappable(cmap=plt.matplotlib.colors.ListedColormap([cmap(0.25 + 0.7 * t) for t in np.linspace(0, 1, 64)]),
                               norm=plt.Normalize(10, 10 * np.sqrt(2)))
    cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02); cb.set_label("まっすぐの距離", labelpad=8)
    ax.set_title("斜めも1歩：ちょうど10歩のマス80個", fontsize=12)
    save(fig, "a2460_ring_map.png", SRC + "。真ん中の黒い点が自分のマス")

    # ---- 図2：同じ2点の歩数とまっすぐの距離 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    cats = ["斜めも1歩\n（r8）", "縦横4方向\n（r4）", "斜め1.5歩\n（r8h）", "まっすぐの距離"]
    v1 = [steps["right"]["r8"], steps["right"]["r4"], steps["right"]["r8h"], eu["right"]]
    v2 = [steps["diag"]["r8"], steps["diag"]["r4"], steps["diag"]["r8h"], eu["diag"]]
    x = np.arange(4); w = 0.36
    ax.bar(x - w / 2, v1, w, color=GRAY, label="右へ10マス (10,0)")
    ax.bar(x + w / 2, v2, w, color=BLUE, label="斜めに10マス (10,10)")
    for i in range(4):
        ax.text(x[i] - w / 2, v1[i] + 0.4, f"{v1[i]:g}", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, v2[i] + 0.4, f"{v2[i]:.3f}" if i == 3 else f"{v2[i]:g}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); ax.set_ylim(0, 24)
    ax.set_ylabel("歩数・まっすぐの距離（マス）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("斜めも1歩の決まりだけが、2点を同じ10歩と数える")
    save(fig, "a2460_two_points.png", SRC)

    # ---- 図3：ふさいだ盤で、ふさがなければ10歩の組の歩数（k＝横と縦の差の小さいほう） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ks = [r["k"] for r in by_k]
    ax.plot(ks, [r["mean_blocked_steps"] for r in by_k], "o-", color=ORANGE, ms=4.5, label="2割ふさいだ盤の歩数（平均）")
    ax.plot(ks, [r["euclid"] for r in by_k], "s--", color=GRAY, ms=3.5, label="まっすぐの距離")
    ax.axhline(N, color=BLUE, lw=1.3, label="ふさがない盤の歩数（どれも10歩）")
    ax.set_xticks(ks); ax.set_xticklabels([f"(10,{k})" for k in ks], fontsize=8.5)
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(0, 17)
    ax.set_xlabel("ふさがない盤で10歩のマス（横と縦の差。(10,0) が右へ10、(10,10) が斜めに10）")
    ax.set_ylabel("歩数・まっすぐの距離（マス）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("すり抜けない決まりのふさいだ盤では、斜めの向きほど歩数が増える")
    save(fig, "a2460_board_by_k.png", SRC + "。共通の場の60×60の盤200枚・出発のマス1,000か所、すり抜けない決まり。届く組だけ（向きをまとめた）", y=-0.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
