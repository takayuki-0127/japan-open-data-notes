"""2283 欠点を避けて切る位置を左右に最大5cmずらせると、40cm角の良品の割合は何ポイント上がるのか？（板の欠点）

「左右」は板の幅の向き（y、1m）。40cm角は長さに5個・幅に2個（決まったマス目では y＝100〜500mm と500〜900mm）。
幅の余りが200mm あるので、各部品をそれぞれ幅の向きに −smax〜+smax mm（1mm 刻み）ずらせる。長さの向き（x）は動かさない。
同じ列の2個は重ならない（上の部品のずれ ≤ 下の部品のずれ）。列ごとに良品の数がいちばん多いずらし方を選ぶ
（欠点は点として数え、位置はすべて分かっていると置く）。部品の数は10個のまま。
企画124の共通の場（場の種2277）の rand・clus を使う。場面の乱数は使わない（場面の種2283は使わない）。
確かめ：最大2cm・10cm、かたまりの場。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, part_counts, grid, field_check, formula_good, FIELD_EXPECTED, PLATES, L_MM, W_MM,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2283）。企画124の共通の場（場の種2277）"
A_CM = 40


def good_table(f, smax, a_cm=A_CM):
    """g[板, 列, 行, ずれ]：その部品をそのずれで切ったとき欠点が0なら1（ずれは −smax〜+smax）"""
    nx, ny, ox, oy, a = grid(a_cm)
    ns = 2 * smax + 1
    i = np.floor((f["x"] - ox) / a).astype(np.int64)
    okx = (i >= 0) & (i < nx)
    diff = np.zeros((PLATES, nx, ny, ns + 1), dtype=np.int32)
    for j in range(ny):
        # 部品 j をずれ s で切ると y∈[oy+j·a+s, oy+(j+1)·a+s)。欠点 y が入る s は y−oy−(j+1)a < s ≤ y−oy−j·a
        lo = np.floor(f["y"] - oy - (j + 1) * a).astype(np.int64) + 1
        hi = np.floor(f["y"] - oy - j * a).astype(np.int64)
        lo = np.maximum(lo, -smax); hi = np.minimum(hi, smax)
        ok = okx & (lo <= hi)
        np.add.at(diff, (f["plate"][ok], i[ok], j, lo[ok] + smax), 1)
        np.add.at(diff, (f["plate"][ok], i[ok], j, hi[ok] + smax + 1), -1)
    return (np.cumsum(diff, axis=3)[..., :ns] == 0).astype(np.int8)


def shift_result(f, smax):
    nx, ny, ox, oy, a = grid(A_CM)
    assert ny == 2 and oy - smax >= 0 and oy + 2 * a + smax <= W_MM
    g = good_table(f, smax)
    fixed = g[:, :, :, smax].sum(axis=2)                      # 板×列の良品の数（ずらさない）
    pre = np.maximum.accumulate(g[:, :, 0, :], axis=2)        # 上の部品：ずれ s1 ≤ s
    suf = np.maximum.accumulate(g[:, :, 1, ::-1], axis=2)[..., ::-1]   # 下の部品：ずれ s2 ≥ s
    best = (pre + suf).max(axis=2)
    # 確かめ：ずらさないときの良品の数が part_counts と同じ
    assert int(fixed.sum()) == int((part_counts(f, A_CM) == 0).sum())
    trans = np.zeros((3, 3), dtype=np.int64)
    np.add.at(trans, (fixed.ravel(), best.ravel()), 1)
    parts = fixed.size * 2
    return {"smax_mm": smax, "parts": int(parts),
            "good_fixed_pct": float(100 * fixed.sum() / parts), "good_shift_pct": float(100 * best.sum() / parts),
            "gain_pt": float(100 * (best.sum() - fixed.sum()) / parts),
            "columns": int(fixed.size), "columns_improved": int((best > fixed).sum()),
            "columns_improved_pct": float(100 * (best > fixed).mean()),
            "column_good_count_fixed_0_1_2": [int((fixed == k).sum()) for k in range(3)],
            "column_good_count_shift_0_1_2": [int((best == k).sum()) for k in range(3)],
            "column_good_share_fixed_pct_0_1_2": [float(100 * (fixed == k).mean()) for k in range(3)],
            "column_good_share_shift_pct_0_1_2": [float(100 * (best == k).mean()) for k in range(3)],
            "transition_fixed_to_shift": trans.tolist()}, fixed, best


def best_shifts_one_column(yy, smax, a, oy):
    """1列の中の欠点の y から、良品の数がいちばん多い (s1, s2) を探す（同じ数ならずれの合計が小さいもの、次に s1 が小さいもの）"""
    best = None
    for s1 in range(-smax, smax + 1):
        g1 = not np.any((yy >= oy + s1) & (yy < oy + a + s1))
        for s2 in range(s1, smax + 1):
            g2 = not np.any((yy >= oy + a + s2) & (yy < oy + 2 * a + s2))
            key = (-(g1 + g2), abs(s1) + abs(s2), s1)
            if best is None or key < best[0]:
                best = (key, s1, s2, int(g1) + int(g2))
    return best[1], best[2], best[3]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); R, C = F["rand"], F["clus"]
    out["formula_fixed_40cm_pct"] = 100 * formula_good(4, A_CM)

    rows = []
    keep = {}
    for nm, f in (("rand", R), ("clus", C)):
        for smax in (20, 50, 100):
            r, fixed, best = shift_result(f, smax); r["field"] = nm
            rows.append(r)
            if smax == 50:
                keep[nm] = (fixed, best)
            print(nm, smax, round(time.time() - t0, 1))
    by = {(r["field"], r["smax_mm"]): r for r in rows}
    out["main"] = {"rand_max50": by[("rand", 50)], "clus_max50": by[("clus", 50)]}
    out["all"] = rows

    # ---- 例の板：でたらめの場で、ずらすと良品が増える最初の板 ----
    fixed, best = keep["rand"]
    plate = int(np.flatnonzero((best > fixed).any(axis=1))[0])
    nx, ny, ox, oy, a = grid(A_CM)
    m = R["plate"] == plate
    px, py = R["x"][m], R["y"][m]
    cols = []
    for i in range(nx):
        yy = py[(px >= ox + i * a) & (px < ox + (i + 1) * a)]
        s1, s2, gcount = best_shifts_one_column(yy, 50, a, oy)
        assert gcount == int(best[plate, i])
        cols.append({"column": i + 1, "s1_mm": s1, "s2_mm": s2, "good_fixed": int(fixed[plate, i]), "good_shift": gcount})
    out["example_plate"] = {"plate_index0": plate, "defects": int(m.sum()), "columns": cols,
                            "good_fixed": int(fixed[plate].sum()), "good_shift": int(best[plate].sum())}

    # ---- 書き出し ----
    keys = ["field", "smax_mm", "parts", "good_fixed_pct", "good_shift_pct", "gain_pt", "columns", "columns_improved",
            "columns_improved_pct"]
    with open(RES / "by_shift.csv", "w", encoding="utf-8") as fo:
        fo.write(",".join(keys) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(DATA / "column_good_count_max50.csv", "w", encoding="utf-8") as fo:
        fo.write("field,good_in_column,columns_fixed,columns_shift\n")
        for nm in ("rand", "clus"):
            r = by[(nm, 50)]
            for k in range(3):
                fo.write(f"{nm},{k},{r['column_good_count_fixed_0_1_2'][k]},{r['column_good_count_shift_0_1_2'][k]}\n")
    with open(DATA / "example_plate_defects.csv", "w", encoding="utf-8") as fo:
        fo.write("x_mm,y_mm\n")
        for xv, yv in zip(px, py):
            fo.write(f"{xv:.3f},{yv:.3f}\n")

    # ---- 図1：ずらせる幅ごとの良品の割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    labs = ["ずらさない", "最大2cm", "最大5cm", "最大10cm"]
    x = np.arange(4); w = 0.38
    for off, nm, col, lab in ((-w / 2, "rand", BLUE, "でたらめに散らばる欠点"), (w / 2, "clus", ORANGE, "かたまって集まる欠点")):
        v = [by[(nm, 20)]["good_fixed_pct"]] + [by[(nm, s)]["good_shift_pct"] for s in (20, 50, 100)]
        ax.bar(x + off, v, w, color=col, label=lab)
        for xi, vv in zip(x, v):
            ax.text(xi + off, vv + 1, f"{vv:.3f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, 108); ax.set_ylabel("40cm角の良品の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    ax.set_title("切る位置を幅の向きにずらせると、良品の割合が上がる（40cm角）")
    save(fig, "a2283_good_by_shift.png", SRC + "。各部品を幅の向きに1mm 刻みでずらし、列ごとに良品がいちばん多い切り方を選んだ",
         y=-0.1)

    # ---- 図2：1列（2個）の良品の数の分布（最大5cm） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    for ax, nm, tt in ((axes[0], "rand", "でたらめ"), (axes[1], "clus", "かたまり")):
        r = by[(nm, 50)]
        f0 = [100 * v / r["columns"] for v in r["column_good_count_fixed_0_1_2"]]
        f1 = [100 * v / r["columns"] for v in r["column_good_count_shift_0_1_2"]]
        xx = np.arange(3); ww = 0.36
        ax.bar(xx - ww / 2, f0, ww, color=GRAY, label="ずらさない")
        ax.bar(xx + ww / 2, f1, ww, color=BLUE if nm == "rand" else ORANGE, label="最大5cm ずらす")
        for xi, a0, a1 in zip(xx, f0, f1):
            ax.text(xi - ww / 2, a0 + 1.5, f"{a0:.1f}", ha="center", fontsize=8)
            ax.text(xi + ww / 2, a1 + 1.5, f"{a1:.1f}", ha="center", fontsize=8)
        ax.set_xticks(xx); ax.set_xticklabels(["0個", "1個", "2個"]); ax.set_xlabel("1列（幅の向きの2個）のうち良品の数")
        ax.set_ylim(0, 100); ax.set_title(tt, fontsize=11.5); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].set_ylabel("列の割合（%）")
    fig.suptitle("ずらすと、2個とも良品の列が増える（40cm角、5万列）", y=1.02)
    save(fig, "a2283_column_good_count.png", SRC)

    # ---- 図3：例の板 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.6))
    for ax, mode in ((axes[0], "fixed"), (axes[1], "shift")):
        ax.add_patch(Rectangle((0, 0), L_MM, W_MM, fill=False, ec=INK, lw=1.2))
        for c in cols:
            i = c["column"] - 1
            for j in range(2):
                s = 0 if mode == "fixed" else (c["s1_mm"] if j == 0 else c["s2_mm"])
                y0 = oy + j * a + s
                hit = np.any((px >= ox + i * a) & (px < ox + (i + 1) * a) & (py >= y0) & (py < y0 + a))
                ax.add_patch(Rectangle((ox + i * a + 6, y0), a - 12, a, fc="#f6d7c9" if hit else "#d6e6f7",
                                       ec=ORANGE if hit else BLUE, lw=1.2))
                if mode == "shift" and s != 0:
                    ax.text(ox + i * a + a / 2, y0 + a / 2, f"{s:+d}mm", ha="center", va="center", fontsize=9, color=INK)
        ax.plot(px, py, "x", color=INK, ms=8, mew=2)
        ax.set_xlim(-20, L_MM + 20); ax.set_ylim(-20, W_MM + 20); ax.set_aspect("equal")
        ax.set_xlabel("長さの向き（mm）"); ax.set_ylabel("幅の向き（mm）")
        g = out["example_plate"]["good_fixed" if mode == "fixed" else "good_shift"]
        ax.set_title(("決まったマス目（ずらさない）" if mode == "fixed" else "幅の向きに最大5cm ずらす") + f"：良品 {g}個／10個",
                     fontsize=11.5)
    fig.suptitle("例：でたらめの場の1枚（×は欠点、青は良品、橙は欠点のある部品）", y=1.0)
    fig.tight_layout()
    save(fig, "a2283_example_plate.png", SRC + f"。板の番号 {plate}（0から数えて）。部品の間のすきまは見やすくするための描き方")

    with open(RES / "a2283_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
