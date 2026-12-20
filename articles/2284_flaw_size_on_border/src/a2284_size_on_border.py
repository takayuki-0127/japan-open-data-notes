"""2284 欠点に大きさがあって部品の境にかかると両方の部品が不良になるとき、良品の割合は点として数えた式よりどれだけ下がるのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめの場（rand）とかたまりの場（clus）を使う。
欠点を直径 d（共通の場で引いた大きさ、2mm＋平均8mm の指数分布）の円とし、円が少しでもかかる部品をすべて不良にする
（common.disk_part_counts）。点として数えた式 exp(−0.08)・点で数えた値と比べる。
見込みの式：1個の欠点が部品を不良にする場所の面積＝a²＋2a·E[d]＋π·E[d²]÷4（E[d]＝10mm、E[d²]＝164mm²）、
良品の割合≒exp(−4×その面積÷2m²)。板の縁の外にはみ出す分を引いていないので「見込み」。
確かめ：10cm・40cm、かたまりの場、大きさの倍率0.5・2（場の d に掛ける）、20cm の真ん中の部品（板の縁に触れない24個）だけ。
場面の乱数は使わない（場面の種2284は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, disk_part_counts, grid, field_check, formula_good, FIELD_EXPECTED,
                    PLATE_AREA, SIZE_MIN, SIZE_MEAN_ADD, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2284）。企画124の共通の場（場の種2277）"


def touches_per_defect(f, a_cm):
    """欠点1個ごとに、円が少しでもかかる部品の数（disk_part_counts と同じ決まり）"""
    nx, ny, ox, oy, a = grid(a_cm)
    x, y, r = f["x"], f["y"], f["d"] / 2
    t = np.zeros(len(x), dtype=np.int64)
    i0 = np.floor((x - r - ox) / a).astype(np.int64); i1 = np.floor((x + r - ox) / a).astype(np.int64)
    j0 = np.floor((y - r - oy) / a).astype(np.int64); j1 = np.floor((y + r - oy) / a).astype(np.int64)
    span = int(max((i1 - i0).max(), (j1 - j0).max())) + 1
    for di in range(span):
        for dj in range(span):
            i, j = i0 + di, j0 + dj
            ok = (i <= i1) & (j <= j1) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            qx = np.clip(x, ox + i * a, ox + (i + 1) * a); qy = np.clip(y, oy + j * a, oy + (j + 1) * a)
            ok &= (x - qx) ** 2 + (y - qy) ** 2 < r ** 2
            t += ok
    return t


def approx_formula(a_cm, scale=1.0, lam=4.0):
    a = a_cm * 10.0
    Ed = scale * (SIZE_MIN + SIZE_MEAN_ADD)
    Ed2 = scale ** 2 * (SIZE_MEAN_ADD ** 2 + (SIZE_MIN + SIZE_MEAN_ADD) ** 2)
    area = a * a + 2 * a * Ed + np.pi * Ed2 / 4
    return area, float(np.exp(-lam * area / PLATE_AREA))


def scaled(f, k):
    g = dict(f); g["d"] = f["d"] * k
    return g


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); R, C = F["rand"], F["clus"]

    rows = []
    for nm, f in (("rand", R), ("clus", C)):
        for a in (10, 20, 40):
            for k in (0.5, 1.0, 2.0):
                if k != 1.0 and not (nm == "rand" and a == 20):
                    continue
                g = scaled(f, k)
                point = float(np.mean(part_counts(g, a) == 0))
                disk_cnt = disk_part_counts(g, a)
                disk = float(np.mean(disk_cnt == 0))
                area, fd = approx_formula(a, k)
                fp = formula_good(4, a)
                rows.append({"field": nm, "part_cm": a, "size_scale": k, "mean_d_mm": float(g["d"].mean()),
                             "point_formula_pct": 100 * fp, "point_sim_pct": 100 * point, "disk_sim_pct": 100 * disk,
                             "disk_approx_formula_pct": 100 * fd, "disk_approx_area_mm2": float(area),
                             "drop_from_point_formula_pt": 100 * (fp - disk), "drop_from_point_sim_pt": 100 * (point - disk),
                             "disk_sim_minus_approx_pt": 100 * (disk - fd),
                             "point_formula_minus_disk_approx_pt": 100 * (fp - fd)})
            print(nm, a, round(time.time() - t0, 1))
    by = {(r["field"], r["part_cm"], r["size_scale"]): r for r in rows}
    out["main"] = {"rand_20cm": by[("rand", 20, 1.0)], "clus_20cm": by[("clus", 20, 1.0)]}
    out["all"] = rows

    # ---- 欠点1個が不良にする部品の数（でたらめ・20cm） ----
    tp = touches_per_defect(R, 20)
    disk_cnt = disk_part_counts(R, 20)
    assert int(tp.sum()) == int(disk_cnt.sum())
    bc = np.bincount(tp, minlength=5)
    out["touches_per_defect_rand_20cm"] = {"defects": int(tp.size), "count_by_parts_0to4": [int(v) for v in bc[:5]],
                                           "share_pct_0to4": [float(100 * v / tp.size) for v in bc[:5]],
                                           "mean_parts_per_defect": float(tp.mean()),
                                           "share_2plus_parts_pct": float(100 * np.mean(tp >= 2))}
    # ---- 真ん中の部品（板の縁に触れない 8×3＝24個）だけで見る（でたらめ・20cm） ----
    nx, ny, *_ = grid(20)
    ii, jj = np.divmod(np.arange(nx * ny), ny)
    center = (ii > 0) & (ii < nx - 1) & (jj > 0) & (jj < ny - 1)
    pc = part_counts(R, 20)
    out["center_parts_rand_20cm"] = {"parts_per_plate": int(center.sum()),
                                     "point_sim_pct": float(100 * np.mean(pc[:, center] == 0)),
                                     "disk_sim_pct": float(100 * np.mean(disk_cnt[:, center] == 0)),
                                     "edge_parts_disk_sim_pct": float(100 * np.mean(disk_cnt[:, ~center] == 0)),
                                     "disk_approx_formula_pct": by[("rand", 20, 1.0)]["disk_approx_formula_pct"],
                                     "actual_mean_per_plate": float(R["n"].mean()),
                                     "disk_approx_formula_actual_mean_pct": 100 * approx_formula(20, 1.0, float(R["n"].mean()))[1],
                                     "point_formula_actual_mean_pct": 100 * formula_good(float(R["n"].mean()), 20)}

    # ---- 書き出し ----
    keys = list(rows[0].keys())
    with open(RES / "by_case.csv", "w", encoding="utf-8") as fo:
        fo.write(",".join(keys) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(DATA / "touches_per_defect_rand_20cm.csv", "w", encoding="utf-8") as fo:
        fo.write("parts_made_bad,defects,share_pct\n")
        for k in range(5):
            fo.write(f"{k},{int(bc[k])},{100 * bc[k] / tp.size:.6f}\n")

    # ---- 図1：点の式・点で数えた値・円で数えた値・円の見込み（でたらめ、10・20・40cm）。差（ポイント）で描く ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    sizes = [10, 20, 40]
    x = np.arange(3); w = 0.26
    v1 = [by[("rand", a, 1.0)]["drop_from_point_formula_pt"] for a in sizes]
    v2 = [by[("rand", a, 1.0)]["drop_from_point_sim_pt"] for a in sizes]
    v3 = [by[("rand", a, 1.0)]["point_formula_minus_disk_approx_pt"] for a in sizes]
    ax.bar(x - w, v1, w, color=BLUE, label="点の式 − 円で数えた値")
    ax.bar(x, v2, w, color=LIGHT, label="点で数えた値 − 円で数えた値")
    ax.bar(x + w, v3, w, color=GRAY, label="点の式 − 円の見込みの式（縁を引かない）")
    for xi, a, b, c in zip(x, v1, v2, v3):
        for off, v in ((-w, a), (0, b), (w, c)):
            ax.text(xi + off, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}cm角\n（点の式 {by[('rand', a, 1.0)]['point_formula_pct']:.3f}%）" for a in sizes])
    ax.set_ylim(0, max(v1 + v2 + v3) * 1.25); ax.set_ylabel("良品の割合の下がり（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("欠点に大きさがあると、点として数えた良品の割合より下がる（でたらめ）")
    save(fig, "a2284_drop_by_size.png", SRC)

    # ---- 図2：欠点1個が不良にする部品の数 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    sh = out["touches_per_defect_rand_20cm"]["share_pct_0to4"]
    ax.bar(np.arange(5), sh, 0.6, color=BLUE)
    for i, (v, n) in enumerate(zip(sh, bc[:5])):
        ax.text(i, v + 1.5, f"{v:.2f}%\n（{int(n):,}個）", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(["0個", "1個", "2個", "3個", "4個"])
    ax.set_xlabel("欠点1個の円がかかる部品の数"); ax.set_ylabel("欠点のうちの割合（%）"); ax.set_ylim(0, 112)
    ax.set_title("境にかかって2個以上の部品を不良にする欠点がある（でたらめ・20cm角）")
    save(fig, "a2284_parts_per_defect.png", SRC)

    # ---- 図3：大きさの倍率 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ks = [0.5, 1.0, 2.0]
    xs = np.arange(3)
    d1 = [by[("rand", 20, k)]["drop_from_point_formula_pt"] for k in ks]
    d2 = [by[("rand", 20, k)]["point_formula_minus_disk_approx_pt"] for k in ks]
    ax.bar(xs - 0.18, d1, 0.36, color=BLUE, label="点の式 − 円で数えた値")
    ax.bar(xs + 0.18, d2, 0.36, color=GRAY, label="点の式 − 円の見込みの式")
    for xi, a, b in zip(xs, d1, d2):
        ax.text(xi - 0.18, a + 0.03, f"{a:.3f}", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, b + 0.03, f"{b:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"大きさ×{k:g}\n（平均 {by[('rand', 20, k)]['mean_d_mm']:.3f}mm）" for k in ks])
    ax.set_ylim(0, max(d1 + d2) * 1.2); ax.set_ylabel("良品の割合の下がり（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("欠点が大きいほど、点の式から多く下がる（でたらめ・20cm角）")
    save(fig, "a2284_drop_by_scale.png", SRC + "。大きさの倍率は場の d に掛けた")

    with open(RES / "a2284_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
