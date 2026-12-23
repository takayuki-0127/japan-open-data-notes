"""3184 場所を10画素の目に丸めた5,000個の点は、見える点が何%まで減り、±5画素ずらして打つと何%まで戻るのか（点の重なり）

同じ点を、そのまま・10画素の目に丸めて・丸めてからずらして打ち、1画素以上残っている点の割合を200枚で数える。ずらす幅・目の幅・点の数でも並べ、元の場所からの動きも出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hill, make_shake, one_hill, snap, paint, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    CELL, SIZE, RES, DATA, BLUE, GREEN, GRAY, INK)

N, SHAKE = 5000, 5                       # 主な点の数と、ずらす幅（画素）
WIDTHS = (0, 1, 2, 3, 5, 8, 10)
REDO = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚の平均。5,000個、広がり60画素"


def f4(x, nd=4):
    """図の数字（四捨五入で小数 nd 桁）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def tidy(o):
    """json や csv に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 幅の下, 幅の上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items(): q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: v})
        flat.append(q)
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(flat[0]) + "\n")
        for q in flat: h.write(",".join(str(v) for v in q.values()) + "\n")


def write_json(name, out):
    """共通の場の確かめの値を頭に付けて json に書く"""
    raw = field_check(); got = rounded(raw)
    fc = {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ：", "全部一致" if fc["all_equal"] else "違いあり")
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **tidy(out)}, h, ensure_ascii=False, indent=1)


def spread_of(rows):
    """作り直しの行の並びから、項目ごとの［最小, 最大］（幅のある項目は平均だけを見る）"""
    return {k: [f(r[k][0] if isinstance(r[k], list) else r[k] for r in rows) for f in (min, max)] for k in rows[0] if k != "seed"}


def place(q, h, n, cell, w):
    """1枚分の点の場所。cell＝丸める目の幅（0 なら丸めない）、w＝縦・横それぞれにずらす幅（0 ならずらさない）"""
    p = one_hill(q, n); p = snap(p, cell) if cell else p
    return p + w * h[:n] if w else p


def count(z, s, n=N, cell=CELL, w=0):
    """図ごとの、少しでも見える点の%・塗られた面積（画素）・元の場所からの動きの平均（画素）・点のある目の数"""
    out = []
    for q, h in zip(z, s):
        p = place(q, h, n, cell, w); t = paint(p); d = p - one_hill(q, n)
        out.append((100 * (t["seen"] > 0).mean(), t["area"], np.hypot(d[:, 0], d[:, 1]).mean(), len(np.unique(p, axis=0)) if cell and not w else 0))
    return np.array(out, float).T


def main():
    z, s = make_hill(), make_shake(); raw = count(z, s, N, 0, 0); W = {w: count(z, s, N, CELL, w) for w in WIDTHS}; m = lambda v: list(mean_band(v))
    line = lambda v: {"seen_pct": m(v[0]), "area_px": m(v[1]), "move_px": m(v[2])}
    a, b = W[0], W[SHAKE]; shake_only = count(z, s, N, 0, SHAKE)
    main_ = {"as_is": line(raw), "snapped": {**line(a), "cells_with_dots": m(a[3]), "seen_count": m(a[0] * N / 100), "max_abs_seen_minus_cells": float(np.abs(a[0] * N / 100 - a[3]).max())}, "shaken": line(b),
             "snapped_minus_as_is": m(a[0] - raw[0]), "shaken_minus_as_is": m(b[0] - raw[0]), "shaken_minus_snapped": m(b[0] - a[0]), "shake_without_snap": line(shake_only)}
    by_w = [{"shake": w, **line(W[w]), "minus_as_is": m(W[w][0] - raw[0])} for w in WIDTHS]
    by_cell = []
    for c in (5, 10, 20):
        v = {k: (W[k] if c == CELL else count(z, s, N, c, k)) for k in {0, SHAKE, c / 2}}
        by_cell.append({"cell": c, "snapped_pct": m(v[0][0]), "shake5_pct": m(v[SHAKE][0]), "half_cell_shake": c / 2, "half_cell_shake_pct": m(v[c / 2][0])})
    by_n = [{"n": n, "as_is_pct": m(count(z, s, n, 0)[0]), "snapped_pct": m(count(z, s, n)[0]), "shaken_pct": m(count(z, s, n, CELL, SHAKE)[0])} for n in (1000, 20000)]
    by_n.insert(1, {"n": N, "as_is_pct": m(raw[0]), "snapped_pct": m(a[0]), "shaken_pct": m(b[0])})
    with open(DATA / "seen_by_figure.csv", "w", encoding="utf-8") as h:
        h.write("figure,as_is_pct,snapped_pct,shaken_pct,cells_with_dots\n")
        for i in range(len(z)): h.write(f"{i + 1},{f4(raw[0][i])},{f4(a[0][i])},{f4(b[0][i])},{a[3][i]:.0f}\n")
    z0, s0 = z[0].copy(), s[0].copy(); del z, s
    redo = []
    for k in REDO:
        zz, ss = make_hill(k), make_shake(k); u, v, w = (count(zz, ss, N, c, h)[0] for c, h in ((0, 0), (CELL, 0), (CELL, SHAKE))); redo.append({"seed": k, "as_is_pct": m(u), "snapped_pct": m(v), "shaken_pct": m(w), "shaken_minus_as_is": m(w - u)})
    write_json("a3184_main.json", {"main": main_, "by_shake": by_w, "by_cell": by_cell, "by_count": by_n, "redo": redo, "redo_range": spread_of(redo)})
    for name, rows in (("by_shake", by_w), ("by_cell", by_cell), ("by_count", by_n), ("redo", redo)): write_csv(RES / f"{name}.csv", rows)

    # ---- 図1：点の数ごとの、そのまま・丸める・ずらす ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); kw = (dict(color=BLUE), dict(color="white", edgecolor=BLUE, hatch="///", lw=1.4), dict(color=GREEN))
    for j, (k, l, q) in enumerate(zip(("as_is_pct", "snapped_pct", "shaken_pct"), ("そのまま打つ", "10画素の目に丸める", "丸めてから±5画素ずらす"), kw)):
        for i, r in enumerate(by_n):
            v, lo, hi = r[k]; p = i + (j - 1) * .28; ax.bar(p, v, .26, label=l if i == 0 else None, **q); ax.errorbar(p, v, yerr=[[v - lo], [hi - v]], color=INK, lw=1.2, capsize=3); ax.text(p, v + 1.6, f4(v, 2), ha="center", fontsize=10.5 if i == 1 else 9.5, fontweight="bold" if i == 1 else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels(["1,000個", "5,000個（主な場）", "20,000個"]); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("少しでも見える点（%）"); ax.set_title("丸めると見える点は大きく減り、ずらすとそのまま打った割合にほぼ戻る")
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=3); save(fig, "a3184_snap_and_shake.png", "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚の平均。広がり60画素", y=-.03)

    # ---- 図2：ずらす幅ごとの、見える点と動き ----
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 6.4), sharex=True, gridspec_kw={"height_ratios": (3, 2)})
    for ax, k, dy in ((axes[0], "seen_pct", -7), (axes[1], "move_px", .7)):
        y = [r[k][0] for r in by_w]; ax.plot(WIDTHS, y, "-", color=GREEN, lw=2); ax.plot(WIDTHS[1:], y[1:], "o", color=GREEN, ms=8, label="丸めてからずらす"); ax.plot(0, y[0], "s", mfc="white", mec=BLUE, mew=2, ms=9, label="丸めただけ")
        for w, v in zip(WIDTHS, y):
            side = w == 0 or (w == 1 and k == "seen_pct")   # 線に重なる所は右に書く
            ax.text(w + (.2 if side else 0), v + (0 if side and w == 0 and k == "seen_pct" else -3 if side and w == 1 else dy), f4(v, 2), ha="left" if side else "center", va="center", fontsize=10)
    axes[0].axhline(raw[0].mean(), color=BLUE, ls="--", lw=1.4, label="そのまま打つ（" + f4(raw[0].mean(), 2) + "%）"); axes[0].set_ylim(0, 90); axes[0].set_ylabel("少しでも見える点（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="lower right"); axes[0].set_title("ずらす幅を広げても見える点は±2画素のあとほとんど増えず、場所の動きだけが増える")
    axes[1].set_ylim(0, 10); axes[1].set_ylabel("元の場所からの\n動きの平均（画素）"); axes[1].set_xticks(WIDTHS); axes[1].set_xticklabels(["0"] + [f"±{w}" for w in WIDTHS[1:]]); axes[1].set_xlabel("縦・横それぞれにずらす幅（画素）"); axes[1].set_xlim(-.4, 10.6); fig.tight_layout(); save(fig, "a3184_by_shake.png", SRC)

    # ---- 図3：打った図の見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1)); c0 = 170
    for ax, c, w, col, ti in zip(axes, (0, CELL, CELL), (0, 0, SHAKE), (BLUE, BLUE, GREEN), ("そのまま打つ", "10画素の目に丸める", "丸めてから±5画素ずらす")):
        t = paint(place(z0, s0, N, c, w)); im = np.ones((SIZE, SIZE, 3)); im[t["owner"].reshape(SIZE, SIZE) >= 0] = [int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        ax.imshow(im[c0 - 100:c0 + 100, c0 - 100:c0 + 100], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{ti}：{f4(100 * (t['seen'] > 0).mean(), 2)}%", fontsize=11.5)
        for e in ax.spines.values(): e.set_visible(True); e.set_color(GRAY)
    fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.02, wspace=.04); save(fig, "a3184_sample.png", "出典：作成者が置いた架空の場（乱数の種 3177）。1枚目の図の左上寄り200画素四方。数字は図全体の5,000個のうち少しでも見える点の割合", y=0)


if __name__ == "__main__":
    main()
