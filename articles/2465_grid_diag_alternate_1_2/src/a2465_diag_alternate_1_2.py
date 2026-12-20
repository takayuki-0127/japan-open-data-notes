"""2465 斜めを1.5歩と数える代わりに、斜めを1歩と2歩に交互に数えると、20歩先のマスでまっすぐの距離とのずれはどれだけ残るのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は数え上げ（乱数なし）：ふさいでいない盤で、
alt（斜めを1歩・2歩・1歩…と交互に数える。歩数＝max＋floor(min÷2)）と r8h（斜めを1.5歩。max＋0.5×min）の
「20歩先のマス」（その決まりで歩数がちょうど20のマス）について、ずれ＝歩数−まっすぐの距離 を数える。r8・r4 も並べる。
確かめ：10歩・40歩、2つ目の斜めから1歩にした交互（max＋ceil(min÷2)）、まっすぐの距離が19.5以上20.5未満のマス、
式の歩数を、ふさいでいない盤で近い順に広げて数えた歩数と照らす。
場面の乱数は使わない（場面の種2465は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, steps_open, euclid, square_offsets, grid_steps,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2465）"
N = 20
RULES = ("alt", "r8h", "r8", "r4")
NAME = {"alt": "斜めを1歩・2歩と交互（alt）", "r8h": "斜めを1.5歩（r8h）", "r8": "斜めも1歩（r8）", "r4": "縦横だけ（r4）",
        "alt2": "交互（2つ目の斜めから1歩）"}
COL = {"alt": BLUE, "r8h": ORANGE, "r8": GREEN, "r4": GRAY, "alt2": LIGHT}
R = 45


def steps(dx, dy, rule):
    if rule == "alt2":        # 2つ目の斜めから1歩（1つ目の斜めは2歩）：max＋ceil(min÷2)
        ax, ay = np.abs(np.asarray(dx, float)), np.abs(np.asarray(dy, float))
        return np.maximum(ax, ay) + np.ceil(np.minimum(ax, ay) / 2)
    return steps_open(dx, dy, rule)


def gap_stats(n, rule, dx, dy, E):
    S = steps(dx, dy, rule)
    m = np.abs(S - n) < 1e-9
    g = (S - E)[m]
    return {"rule": rule, "n": n, "cells": int(m.sum()), "gap_mean": float(g.mean()), "gap_min": float(g.min()),
            "gap_max": float(g.max()), "gap_abs_mean": float(np.abs(g).mean()),
            "gap_rel_mean_pct": float(100 * (g / E[m]).mean()),
            "share_within_05": float(np.mean(np.abs(g) <= 0.5 + 1e-9))}


def summ_band(vals):
    return {"mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max()), "abs_mean": float(np.abs(vals).mean())}


def alt_search(Rs=20):
    """alt の歩数を、ふさいでいない盤で近い順に広げて数える（状態＝マスと、これまでの斜めの数が偶数か奇数か）。
    偶数のときの斜めは1歩、奇数のときは2歩。くり返しの書きかえで、値が動かなくなるまで"""
    S = 2 * Rs + 1
    INF = 10 ** 6
    d = np.full((2, S, S), INF, dtype=np.int64)
    d[0, Rs, Rs] = 0
    while True:
        new = d.copy()
        for par in (0, 1):
            src = d[par]
            for sy, sx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                sh = np.full((S, S), INF, dtype=np.int64)
                ys = slice(max(sy, 0), S + min(sy, 0)); yd = slice(max(-sy, 0), S + min(-sy, 0))
                xs = slice(max(sx, 0), S + min(sx, 0)); xd = slice(max(-sx, 0), S + min(-sx, 0))
                sh[ys, xs] = src[yd, xd]
                np.minimum(new[par], sh + 1, out=new[par])
            cost = 1 if par == 0 else 2
            for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                sh = np.full((S, S), INF, dtype=np.int64)
                ys = slice(max(sy, 0), S + min(sy, 0)); yd = slice(max(-sy, 0), S + min(-sy, 0))
                xs = slice(max(sx, 0), S + min(sx, 0)); xd = slice(max(-sx, 0), S + min(-sx, 0))
                sh[ys, xs] = src[yd, xd]
                np.minimum(new[1 - par], sh + cost, out=new[1 - par])
        if np.array_equal(new, d):
            break
        d = new
    return np.minimum(d[0], d[1]).astype(float)


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del field
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    dx, dy = square_offsets(R)
    E = euclid(dx, dy)

    # ---- 主な値：20歩のマス ----
    main_rows = [gap_stats(N, r, dx, dy, E) for r in RULES]
    out["main"] = {r["rule"]: r for r in main_rows}
    # 式どおり：alt と r8h の歩数の差（0 か 0.5）
    diff = steps_open(dx, dy, "r8h") - steps_open(dx, dy, "alt")
    mn = np.minimum(np.abs(dx), np.abs(dy))
    out["formula"] = {
        "alt_minus_r8h_values": sorted({float(v) for v in np.round(-diff, 9)}),
        "alt_less_by_05_iff_min_odd": bool(np.all((np.abs(diff - 0.5) < 1e-9) == (mn % 2 == 1))),
        "r8h_ge_euclid_all": bool(np.all(steps_open(dx, dy, "r8h") >= E - 1e-9)),
    }
    # 20歩のマスで、ずれのいちばん大きい・小さいマス（第1象限の0≤dy≤dx の側）
    ext = {}
    for r in RULES:
        S = steps_open(dx, dy, r)
        m = (np.abs(S - N) < 1e-9) & (dx >= dy) & (dy >= 0)
        g = (S - E)
        idx = np.where(m)[0]
        imax = idx[np.argmax(g[idx])]; imin = idx[np.argmin(g[idx])]
        ext[r] = {"max_cell": [int(dx[imax]), int(dy[imax])], "max_gap": float(g[imax]),
                  "min_cell": [int(dx[imin]), int(dy[imin])], "min_gap": float(g[imin])}
    out["extreme_cells"] = ext
    # alt の20歩のマスのうち、ずれが r8h のずれより小さい（歩数が0.5少ない）マス
    Sa, Sh = steps_open(dx, dy, "alt"), steps_open(dx, dy, "r8h")
    ma = np.abs(Sa - N) < 1e-9
    out["alt20_cells_where_r8h_is_20_5"] = int((ma & (np.abs(Sh - 20.5) < 1e-9)).sum())
    out["alt20_cells_where_r8h_is_20"] = int((ma & (np.abs(Sh - 20) < 1e-9)).sum())
    m_same, m_extra = ma & (np.abs(Sh - 20) < 1e-9), ma & (np.abs(Sh - 20.5) < 1e-9)
    out["alt20_gap_split"] = {"same_as_r8h_cells_mean": float((Sa - E)[m_same].mean()),
                              "extra_cells_mean": float((Sa - E)[m_extra].mean()),
                              "extra_cells_min": float((Sa - E)[m_extra].min()),
                              "extra_cells_max": float((Sa - E)[m_extra].max()),
                              "extra_cells_below_euclid": int(((Sa - E)[m_extra] < -1e-9).sum())}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：10歩・40歩、2つ目の斜めから1歩の交互 ----
    by_n = []
    for n in (10, 20, 40):
        for r in ("alt", "alt2", "r8h", "r8", "r4"):
            by_n.append(gap_stats(n, r, dx, dy, E))
    out["by_n"] = by_n

    # ---- 確かめ2：まっすぐの距離が19.5以上20.5未満のマス ----
    band = (E >= 19.5) & (E < 20.5)
    out["band_19_5_20_5"] = {"cells": int(band.sum())}
    band_rows = []
    for r in ("alt", "alt2", "r8h", "r8", "r4"):
        g = (steps(dx, dy, r) - E)[band]
        s = summ_band(g); s["rule"] = r
        band_rows.append(s)
        out["band_19_5_20_5"][r] = s
    # ---- 確かめ3：式の歩数と、近い順に広げて数えた歩数 ----
    Rs = 20
    free = np.ones((1, 2 * Rs + 1, 2 * Rs + 1), dtype=bool)
    st = np.array([[Rs * (2 * Rs + 1) + Rs]])
    sdx, sdy = square_offsets(Rs)
    chk = {}
    for r in ("r4", "r8", "r8h"):
        g = grid_steps(free, st, r, "none")[0, 0].ravel()
        chk[r] = bool(np.allclose(g, steps_open(sdx, sdy, r)))
    ga = alt_search(Rs).ravel()
    chk["alt"] = bool(np.allclose(ga, steps_open(sdx, sdy, "alt")))
    chk["cells"] = int(len(sdx))
    out["search_matches_formula_R20"] = chk
    print("checks", chk, round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2465_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_n.csv", by_n)
    wcsv(RES / "band_19_5_20_5.csv", band_rows)
    cell_rows = []
    for r in RULES:
        S = steps_open(dx, dy, r)
        for i in np.where(np.abs(S - N) < 1e-9)[0]:
            cell_rows.append({"rule": r, "dx": int(dx[i]), "dy": int(dy[i]), "steps": float(S[i]), "euclid": float(E[i]),
                              "gap": float(S[i] - E[i])})
    wcsv(DATA / "cells_steps20.csv", cell_rows)

    # ---- 図1：20歩のマスの位置とずれ ----
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
    vmax = 6.0
    th = np.linspace(0, 2 * np.pi, 400)
    for ax, r in zip(axes, RULES):
        S = steps_open(dx, dy, r)
        m = np.abs(S - N) < 1e-9
        g = (S - E)[m]
        sc = ax.scatter(dx[m], dy[m], c=g, cmap="coolwarm", vmin=-vmax, vmax=vmax, s=22, marker="s", edgecolors="none")
        ax.plot(20 * np.cos(th), 20 * np.sin(th), color=INK, lw=0.8, ls="--")
        ax.plot(0, 0, marker="o", color=INK, ms=4)
        ax.set_aspect("equal"); ax.set_xlim(-22, 22); ax.set_ylim(-22, 22)
        ax.set_title(f"{NAME[r]}\n20歩のマス {int(m.sum())}、ずれ {g.min():+.2f}〜{g.max():+.2f}", fontsize=10)
        ax.set_xlabel("横の差 dx（マス）", fontsize=9)
    axes[0].set_ylabel("縦の差 dy（マス）", fontsize=9)
    cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("ずれ＝歩数−まっすぐの距離（マス）", fontsize=9)
    fig.suptitle("ちょうど20歩のマス（破線はまっすぐの距離20の円）", y=1.03)
    save(fig, "a2465_cells_steps20.png", SRC + "。ふさいでいない盤、式どおりの数え上げ", y=-0.03)

    # ---- 図2：向きごとのずれ（20歩のマス、0≤dy≤dx） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for r in RULES:
        S = steps_open(dx, dy, r)
        m = (np.abs(S - N) < 1e-9) & (dx >= dy) & (dy >= 0)
        ang = np.degrees(np.arctan2(dy[m], dx[m]))
        o = np.argsort(ang)
        ax.plot(ang[o], (S - E)[m][o], marker="o", ms=3.5, lw=1.4, color=COL[r], label=NAME[r])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("向き（真横から何度、0°〜45°）"); ax.set_ylabel("ずれ＝歩数−まっすぐの距離（マス）")
    ax.set_xlim(-1, 46)
    ax.set_title("20歩のマスのずれを向きごとに並べる")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "a2465_gap_by_angle.png", SRC + "。ふさいでいない盤、式どおりの数え上げ")

    # ---- 図3：10・20・40歩のずれの平均と最大 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rules5 = ("alt", "alt2", "r8h", "r8", "r4")
    w = 0.16
    for j, key, tt in [(0, "gap_mean", "ずれの平均"), (1, "gap_max", "ずれの最大")]:
        ax = axes[j]
        for i, r in enumerate(rules5):
            vals = [next(x[key] for x in by_n if x["rule"] == r and x["n"] == n) for n in (10, 20, 40)]
            ax.bar(np.arange(3) + (i - 2) * w, vals, width=w, color=COL[r], label=NAME[r])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["10歩", "20歩", "40歩"])
        ax.set_ylabel("マス"); ax.set_title(tt)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("歩数ちょうど n のマスの、歩数−まっすぐの距離", y=1.02)
    save(fig, "a2465_gap_by_n.png", SRC + "。ふさいでいない盤、式どおりの数え上げ")

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
