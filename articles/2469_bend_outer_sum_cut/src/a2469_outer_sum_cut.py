"""2469 厚さ2mmの板を90度に1か所曲げた部品を、外の寸法を足した長さで切ると、仕上がりは何mm長くなるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P01（厚さ2mm・丸み2mm・90度1か所・外の寸法50＋50mm）を、
外の寸法の合計100mm で切ったとき（cut_length(p, "outer")）の、仕上がりの長さ−100mm を10,000個で数える。
比べに本当の切る長さ（共通の場）で切った場合も並べる。
確かめ：厚さ0.5〜6mm（丸み＝厚さ）、丸み1〜6mm（厚さ2mm）、場の種を変える（make_field(seed=246901〜246905)）。
場面の乱数は使わない（場面の種2469は、場を作り直す確かめの種 246901〜246905 にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, finished, cut_length, bend_ded, k_true, arc_len, q_inv, round_half_up,
                    FIELD_EXPECTED, T_LIST, TOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2469
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品（企画140の共通の場、乱数 seed 2469）"


def band(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)),
            "q99865": float(q_inv(x, 0.99865)), "min": float(x.min()), "max": float(x.max())}


def err_of(p, zt, zp, L):
    """仕上がりの長さ−図面の合計（外の寸法の合計）。1個ずつ"""
    return finished(p, zt, zp, L=L).sum(axis=1) - float(np.sum(p["F"]))


def summary(p, zt, zp, method):
    L = cut_length(p, method)
    e = err_of(p, zt, zp, L)
    D = float(bend_ded(90.0, p["r"], p["t"]))
    nominal = float(np.sum(p["F"]) - cut_length(p, "true")) if method == "outer" else 0.0
    return {"t": p["t"], "r": p["r"], "cut_method": method, "cut_len": L, "ded": D, "k": float(k_true(p["r"], p["t"])),
            "nominal_err": nominal, "err": band(e), "out_tol": int((np.abs(e) > TOL).sum()),
            "ded_over_sd": D / float(e.std())}, e


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p = parts[0]

    s_out, e_out = summary(p, zt[0], zp[0], "outer")
    s_true, e_true = summary(p, zt[0], zp[0], "true")
    D = s_out["ded"]
    out["main"] = {
        "part": "P01", "F": p["F"], "t": p["t"], "r": p["r"], "ang": p["ang"],
        "k": float(k_true(p["r"], p["t"])), "arc_len": float(arc_len(90.0, p["r"], p["t"])),
        "setback_x2": float(2 * np.tan(np.pi / 4) * (p["r"] + p["t"])), "ded": D,
        "outer_cut": s_out, "true_cut": s_true,
        "outer_minus_true_mean": s_out["err"]["mean"] - s_true["err"]["mean"],
        "true_band_halfwidth": (s_true["err"]["q99865"] - s_true["err"]["q00135"]) / 2,
        "ded_over_true_band_halfwidth": D / ((s_true["err"]["q99865"] - s_true["err"]["q00135"]) / 2),
        "outer_min_minus_tol": s_out["err"]["min"] - TOL,
    }

    # ---- 確かめ1：厚さ0.5〜6mm（丸み＝厚さ） ----
    by_t = []
    for t in T_LIST:
        q = dict(p, t=float(t), r=float(t))
        s, _ = summary(q, zt[0], zp[0], "outer")
        st, _ = summary(q, zt[0], zp[0], "true")
        by_t.append({"t": float(t), "r": float(t), "ded": s["ded"], "nominal_err": s["nominal_err"],
                     "mean_err": s["err"]["mean"], "q00135": s["err"]["q00135"], "q99865": s["err"]["q99865"],
                     "min": s["err"]["min"], "max": s["err"]["max"], "sd": s["err"]["sd"], "out_tol": s["out_tol"],
                     "true_cut_out_tol": st["out_tol"], "true_cut_sd": st["err"]["sd"]})
    # ---- 確かめ2：丸み1〜6mm（厚さ2mm） ----
    by_r = []
    for r in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        q = dict(p, r=r)
        s, _ = summary(q, zt[0], zp[0], "outer")
        by_r.append({"t": p["t"], "r": r, "k": s["k"], "ded": s["ded"], "nominal_err": s["nominal_err"],
                     "mean_err": s["err"]["mean"], "q00135": s["err"]["q00135"], "q99865": s["err"]["q99865"],
                     "min": s["err"]["min"], "max": s["err"]["max"], "out_tol": s["out_tol"]})
    # ---- 確かめ3：場の種を変える ----
    by_seed = []
    for sd in range(NO * 100 + 1, NO * 100 + 6):
        pp, zt2, zp2 = make_field(seed=sd)
        s, _ = summary(pp[0], zt2[0], zp2[0], "outer")
        by_seed.append({"seed": sd, "mean_err": s["err"]["mean"], "q00135": s["err"]["q00135"], "q99865": s["err"]["q99865"],
                        "min": s["err"]["min"], "max": s["err"]["max"], "out_tol": s["out_tol"]})
    out["by_thickness"] = by_t
    out["by_radius"] = by_r
    out["by_seed"] = by_seed

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_thickness.csv", by_t)
    wcsv(RES / "by_radius.csv", by_r)
    wcsv(RES / "by_seed.csv", by_seed)
    with open(DATA / "p01_err_pieces.csv", "w", encoding="utf-8") as f:
        f.write("piece,err_outer_cut,err_true_cut\n")
        for i in range(len(e_out)):
            f.write(f"{i + 1},{e_out[i]:.6f},{e_true[i]:.6f}\n")

    # ---- 図1：10,000個の仕上がりの長さ−100mm ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    bins = np.arange(-0.6, 4.2001, 0.02)
    ax.hist(e_true, bins=bins, color=GRAY, alpha=0.85, label="本当の切る長さ（96.3313mm）で切る")
    ax.hist(e_out, bins=bins, color=ORANGE, alpha=0.9, label="外の寸法の合計（100mm）で切る")
    ax.axvspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0, label="許容差 ±0.5mm")
    ax.axvline(D, color=INK, lw=1, ls="--")
    ax.text(D - 0.08, ax.get_ylim()[1] * 0.95, f"伸びの分 D\n{D:.4f}mm", fontsize=9, va="top", ha="right")
    ax.set_xlabel("仕上がりの長さ − 図面の合計100mm（mm）")
    ax.set_ylabel("個数（10,000個のうち）")
    ax.set_title("P01（厚さ2mm・丸み2mm・90度1か所）の仕上がり", fontsize=12)
    ax.legend(fontsize=8.5, loc="upper center", frameon=False)
    save(fig, "a2469_hist_outer_vs_true.png", SRC + "。厚さ±3%・位置±0.2mm（標準偏差の3倍）")

    # ---- 図2：厚さ（丸み＝厚さ）と丸み（厚さ2mm）を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, rows, key, xl, tt in [(axes[0], by_t, "t", "板の厚さ（mm）。丸み＝厚さ", "厚さを変える（丸み＝厚さ）"),
                                  (axes[1], by_r, "r", "内側の丸み（mm）。厚さ2mm", "丸みを変える（厚さ2mm）")]:
        x = np.array([r[key] for r in rows])
        m = np.array([r["mean_err"] for r in rows])
        lo = np.array([r["q00135"] for r in rows]); hi = np.array([r["q99865"] for r in rows])
        ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0)
        ax.fill_between(x, lo, hi, color=ORANGE, alpha=0.25, label="0.135%点〜99.865%点")
        ax.plot(x, m, "o-", color=ORANGE, label="10,000個の平均")
        ax.plot(x, [r["nominal_err"] for r in rows], "x", color=INK, ms=7, label="呼びの厚さでの値（D そのもの）")
        ax.set_xlabel(xl); ax.set_title(tt, fontsize=11.5)
        ax.set_ylim(bottom=-1)
    axes[0].set_ylabel("仕上がりの長さ − 外の寸法の合計（mm）")
    axes[0].text(6.1, -0.35, "水色の帯：許容差 ±0.5mm", fontsize=8.5, color=BLUE, ha="right")
    axes[0].legend(fontsize=8.5, loc="upper left", frameon=False)
    fig.suptitle("外の寸法の合計で切ったときの長くなる分（90度1か所、外の寸法50＋50mm）", y=1.02, fontsize=12)
    save(fig, "a2469_by_thickness_radius.png", SRC)

    # ---- 図3：場の種を変える ----
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    rows = [{"seed": 2469, "mean_err": s_out["err"]["mean"], "q00135": s_out["err"]["q00135"], "q99865": s_out["err"]["q99865"],
             "min": s_out["err"]["min"], "max": s_out["err"]["max"]}] + by_seed
    for i, r in enumerate(rows):
        c = ORANGE if i == 0 else BLUE
        ax.plot([i, i], [r["min"], r["max"]], color=c, lw=1, alpha=0.6)
        ax.plot([i, i], [r["q00135"], r["q99865"]], color=c, lw=6, alpha=0.6, solid_capstyle="butt")
        ax.plot(i, r["mean_err"], "o", color=INK, ms=5)
    ax.axhline(D, color=INK, lw=0.8, ls="--")
    ax.text(len(rows) - 1.5, D + 0.01, f"D＝{D:.4f}mm", fontsize=8.5, ha="center", va="bottom")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([str(r["seed"]) for r in rows], fontsize=8.5)
    ax.set_xlabel("場の種（2469 が共通の場）"); ax.set_ylabel("仕上がりの長さ − 100mm（mm）")
    ax.set_ylim(3.45, 3.9)
    ax.set_title("場を作り直す（太線：0.135%点〜99.865%点、細線：最小〜最大、点：平均）", fontsize=10.5)
    save(fig, "a2469_by_seed.png", SRC + "、確かめに seed 246901〜246905")

    with open(RES / "a2469_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
