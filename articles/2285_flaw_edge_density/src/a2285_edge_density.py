"""2285 板の周り10cmに欠点が2倍あるとき、板全体の平均の密度で見込んだ良品の割合は、
真ん中の部品と端の部品でそれぞれどれだけ外れるのか？（板の欠点）

場面の種2285 で欠点を作り直す。1枚の欠点の数は平均4のでたらめな回数（共通の場と同じ）。
位置は、周り100mm の帯の密度を内側の2倍にする：
①n（10,000枚）②候補 x（3N 個、0〜2000 の一様）③候補 y（3N 個、0〜1000 の一様）④u（3N 個）を引き、
帯の中なら採り、内側なら u＜1/倍率 で採る。採った候補の先頭から N 個を、板の順に当てる。
20cm（50個）の部品を、真ん中（周りに触れない8×3＝24個）・辺（22個）・角（4個）に分けて良品の割合を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (part_counts, grid, formula_good, field_check, FIELD_EXPECTED, PLATES, L_MM, W_MM, MEAN_DEFECTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SEED = 2285
BAND = 100.0
A_CM = 20
SRC = "出典：作成者が置いた架空のデータ（記事2285）。板10,000枚、場面の種2285"


def border_field(seed=SEED, plates=PLATES, band=BAND, ratio=2.0, mean=MEAN_DEFECTS):
    rng = np.random.default_rng(seed)
    n = rng.poisson(mean, plates)
    N = int(n.sum())
    K = 3 * N
    cx = rng.uniform(0.0, L_MM, K)
    cy = rng.uniform(0.0, W_MM, K)
    cu = rng.random(K)
    inb = (cx < band) | (cx > L_MM - band) | (cy < band) | (cy > W_MM - band)
    acc = np.where(inb, True, cu < 1.0 / ratio)
    idx = np.flatnonzero(acc)[:N]
    assert len(idx) == N
    return {"plate": np.repeat(np.arange(plates), n), "x": cx[idx], "y": cy[idx], "n": n}


def classes():
    nx, ny, *_ = grid(A_CM)
    ii, jj = np.divmod(np.arange(nx * ny), ny)
    ei = (ii == 0) | (ii == nx - 1)
    ej = (jj == 0) | (jj == ny - 1)
    corner = ei & ej
    side = (ei | ej) & ~corner
    center = ~(ei | ej)
    return center, side, corner, ii, jj


def measure(ratio):
    f = border_field(ratio=ratio)
    g = part_counts(f, A_CM) == 0
    center, side, corner, ii, jj = classes()
    edge = side | corner
    inb = (f["x"] < BAND) | (f["x"] > L_MM - BAND) | (f["y"] < BAND) | (f["y"] > W_MM - BAND)
    a_in = (L_MM - 2 * BAND) * (W_MM - 2 * BAND) / 1e6   # 1.44 m²
    a_band = L_MM * W_MM / 1e6 - a_in                     # 0.56 m²
    rho_in = MEAN_DEFECTS / (a_in + ratio * a_band)       # 内側の密度（式、1m² あたり）
    rho_b = ratio * rho_in
    k = (A_CM / 100) ** 2   # 部品の面積 m²
    f_center = float(np.exp(-rho_in * k))
    f_side = float(np.exp(-rho_in * k / 2 - rho_b * k / 2))
    f_corner = float(np.exp(-rho_in * k / 4 - rho_b * k * 3 / 4))
    n_c, n_s, n_k = int(center.sum()), int(side.sum()), int(corner.sum())
    row = {
        "ratio": ratio,
        "total_defects": int(f["n"].sum()), "mean_per_plate": float(f["n"].mean()),
        "density_inner_per_m2": float((~inb).sum() / PLATES / a_in), "density_band_per_m2": float(inb.sum() / PLATES / a_band),
        "formula_density_inner": rho_in, "formula_density_band": rho_b,
        "good_all": float(100 * g.mean()), "good_center": float(100 * g[:, center].mean()),
        "good_side": float(100 * g[:, side].mean()), "good_corner": float(100 * g[:, corner].mean()),
        "good_edge": float(100 * g[:, edge].mean()),
        "formula_avg": 100 * formula_good(MEAN_DEFECTS, A_CM),
        "formula_center": 100 * f_center, "formula_side": 100 * f_side, "formula_corner": 100 * f_corner,
        "formula_edge": 100 * (n_s * f_side + n_k * f_corner) / (n_s + n_k),
        "formula_all": 100 * (n_c * f_center + n_s * f_side + n_k * f_corner) / (n_c + n_s + n_k),
        "n_center": n_c, "n_side": n_s, "n_corner": n_k,
    }
    for nm in ("all", "center", "side", "corner", "edge"):
        row[f"diff_{nm}_vs_avg_pts"] = row[f"good_{nm}"] - row["formula_avg"]
        row[f"sim_minus_formula_{nm}_pts"] = row[f"good_{nm}"] - row[f"formula_{nm}"]
    per_part = 100 * g.mean(axis=0)
    return row, per_part, ii, jj, center, side, corner


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, per = [], {}
    for ratio in (2.0, 1.5, 3.0, 1.0):
        row, pp, ii, jj, center, side, corner = measure(ratio)
        rows.append(row)
        per[ratio] = pp
    out["main"] = rows[0]
    out["by_ratio"] = rows
    out["note"] = {"seed": SEED, "band_mm": BAND, "part_cm": A_CM, "plates": PLATES,
                   "ratio_1.0": "帯も内側も同じ密度（確かめ。どの候補も採るので一様）"}

    # ---- 書き出し ----
    with open(RES / "a2285_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    keys = ["ratio", "good_center", "good_side", "good_corner", "good_edge", "good_all", "formula_avg", "formula_center",
            "formula_side", "formula_corner", "formula_edge", "diff_center_vs_avg_pts", "diff_edge_vs_avg_pts",
            "diff_side_vs_avg_pts", "diff_corner_vs_avg_pts", "density_inner_per_m2", "density_band_per_m2",
            "formula_density_inner", "formula_density_band"]
    with open(RES / "by_ratio.csv", "w", encoding="utf-8") as fo:
        fo.write(",".join(keys) + "\n")
        for r in rows:
            fo.write(",".join(f"{r[k]:.6f}" for k in keys) + "\n")
    kind = np.where(center, "center", np.where(corner, "corner", "side"))
    with open(DATA / "part_good_by_position.csv", "w", encoding="utf-8") as fo:
        fo.write("part,col_x,row_y,kind,good_pct_ratio2,good_pct_ratio1.5,good_pct_ratio3,good_pct_ratio1\n")
        for p in range(len(ii)):
            fo.write(f"{p},{ii[p]},{jj[p]},{kind[p]},{per[2.0][p]:.4f},{per[1.5][p]:.4f},{per[3.0][p]:.4f},{per[1.0][p]:.4f}\n")

    m = rows[0]
    # ---- 図1：場所ごとの良品の割合と、平均の密度の式 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labs = ["真ん中\n（24個）", "辺\n（22個）", "角\n（4個）", "端（辺＋角）\n（26個）", "全体\n（50個）"]
    sim = [m["good_center"], m["good_side"], m["good_corner"], m["good_edge"], m["good_all"]]
    frm = [m["formula_center"], m["formula_side"], m["formula_corner"], m["formula_edge"], m["formula_all"]]
    xs = np.arange(len(labs))
    ax.scatter(xs - 0.12, sim, s=70, color=[BLUE, ORANGE, ORANGE, ORANGE, GRAY], zorder=3, label="数えた値")
    ax.scatter(xs + 0.12, frm, s=70, marker="D", facecolor="white", edgecolor=INK, lw=1.2, zorder=3,
               label="場所の密度で入れた式")
    for x, v in zip(xs, sim):
        ax.text(x - 0.12, v + 0.3, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.axhline(m["formula_avg"], color=INK, lw=1.2, ls="--")
    ax.text(1.5, m["formula_avg"] + 0.15, f"平均の密度の式 {m['formula_avg']:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(86, 96); ax.set_ylabel("20cm 角の良品の割合（%）")
    ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_title("周り10cm の密度が2倍の板：場所ごとの良品の割合（縦軸は86% から）", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9, frameon=False, bbox_to_anchor=(1.0, 0.93))
    save(fig, "a2285_by_position.png", SRC + "。帯の密度2倍")

    # ---- 図2：板の上の50個の部品の良品の割合 ----
    nx, ny, ox, oy, a = grid(A_CM)
    M = np.zeros((ny, nx))
    for p in range(len(ii)):
        M[jj[p], ii[p]] = per[2.0][p]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    im = ax.imshow(M, origin="lower", extent=[0, L_MM, 0, W_MM], cmap="Blues", vmin=88, vmax=95)
    for p in range(len(ii)):
        ax.text(ox + (ii[p] + 0.75) * a, oy + (jj[p] + 0.75) * a, f"{per[2.0][p]:.1f}", ha="center", va="center",
                fontsize=8, color="white" if per[2.0][p] > 92.5 else INK)
    ax.plot([BAND, L_MM - BAND, L_MM - BAND, BAND, BAND], [BAND, BAND, W_MM - BAND, W_MM - BAND, BAND],
            color=ORANGE, lw=1.5, ls="--")
    ax.set_xlabel("長さの向き（mm）"); ax.set_ylabel("幅の向き（mm）")
    ax.set_title("部品ごとの良品の割合（%、20cm 角50個、板10,000枚）\n破線の外が周り10cm の帯（密度は内側の2倍）", fontsize=11.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("良品の割合（%）")
    save(fig, "a2285_part_map.png", SRC + "。帯の密度2倍")

    # ---- 図3：帯の倍率を変える ----
    order = sorted(rows, key=lambda r: r["ratio"])
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    rr = [r["ratio"] for r in order]
    ax.plot(rr, [r["good_center"] for r in order], "o-", color=BLUE, label="真ん中（24個）")
    ax.plot(rr, [r["good_edge"] for r in order], "s-", color=ORANGE, label="端（辺＋角、26個）")
    ax.plot(rr, [r["good_all"] for r in order], "^-", color=GRAY, label="全体（50個）")
    ax.axhline(order[0]["formula_avg"], color=INK, lw=1, ls="--")
    ax.text(2.5, order[0]["formula_avg"] - 0.3, "平均の密度の式 92.312%", ha="center", fontsize=9)
    for r in order:
        ax.text(r["ratio"], r["good_center"] + 0.25, f"{r['good_center']:.3f}", fontsize=8, color=BLUE, ha="center")
        ax.text(r["ratio"], r["good_edge"] - 0.4, f"{r['good_edge']:.3f}", fontsize=8, color=ORANGE, ha="center")
    ax.set_xticks(rr); ax.set_xticklabels([f"{v:g}倍" for v in rr])
    ax.set_xlabel("周り10cm の帯の密度（内側に対する倍率。1倍は確かめ）")
    ax.set_ylabel("20cm 角の良品の割合（%）"); ax.set_ylim(88.5, 96)
    ax.set_title("帯の密度の倍率と、真ん中・端の良品の割合（縦軸は88.5% から）", fontsize=11.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2285_by_ratio.png", SRC + "。帯の倍率ごとに同じ種で作り直した")
    print(json.dumps({k: m[k] for k in ("good_center", "good_edge", "good_side", "good_corner", "good_all")}, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
