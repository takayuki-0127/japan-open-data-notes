"""2472 内側の丸みを板の厚さと同じ2mmから6mmに大きくすると、1か所あたりの切る長さは何mm変わるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P01（厚さ2mm・90度1か所・外の寸法50＋50mm）で、内側の丸み2mm と6mm。
外の寸法（図面）は同じまま。数える量：本当の切る長さの差（1か所あたり）。
丸み2mm の伸びの分のまま（切る長さ96.3313mm）で丸み6mm に曲げたときの仕上がりのずれも、10,000個（P01 の乱数）で並べる。
確かめ：丸み1・3・4・8mm、厚さ1・3mm、k を0.5に固定した場合（k の変わる分を分ける）。
場面の乱数は使わない（場面の種2472は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, finished, cut_length, bend_ded, setback, arc_len, k_true, q_inv,
                    FIELD_EXPECTED, TOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2472
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品（企画140の共通の場、乱数 seed 2469）"


def band(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)),
            "q99865": float(q_inv(x, 0.99865)), "min": float(x.min()), "max": float(x.max())}


def parts_of_D(r, t, k=None):
    """伸びの分 D の内わけ：2×setback と弧の長さ"""
    return {"r": r, "t": t, "r_over_t": r / t, "k": float(k_true(r, t)) if k is None else float(k),
            "setback_x2": float(2 * setback(90.0, r, t)), "arc": float(arc_len(90.0, r, t, k)),
            "ded": float(bend_ded(90.0, r, t, k))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p = parts[0]
    t = p["t"]
    a2, a6 = parts_of_D(2.0, t), parts_of_D(6.0, t)
    L2 = cut_length(p, "true", r=2.0); L6 = cut_length(p, "true", r=6.0)
    q6 = dict(p, r=6.0)
    e_ok = finished(q6, zt[0], zp[0], L=L6).sum(axis=1) - 100.0      # 丸み6mm の本当の切る長さで切る
    e_ng = finished(q6, zt[0], zp[0], L=L2).sum(axis=1) - 100.0      # 丸み2mm の切る長さのまま丸み6mm で曲げる
    e_r2 = finished(p, zt[0], zp[0], L=L2).sum(axis=1) - 100.0       # 丸み2mm（共通の場の P01）
    # k を0.5に固定
    k5_2, k5_6 = parts_of_D(2.0, t, 0.5), parts_of_D(6.0, t, 0.5)
    out["main"] = {
        "part": "P01", "t": t, "F": p["F"], "r2": a2, "r6": a6,
        "cut_len_r2": L2, "cut_len_r6": L6, "cut_change_per_bend": L6 - L2,
        "ded_change": a6["ded"] - a2["ded"],
        "setback_x2_change": a6["setback_x2"] - a2["setback_x2"], "arc_change": a6["arc"] - a2["arc"],
        "k_fixed05": {"r2": k5_2, "r6": k5_6, "ded_change": k5_6["ded"] - k5_2["ded"]},
        "k_part_of_change": (a6["ded"] - a2["ded"]) - (k5_6["ded"] - k5_2["ded"]),
        "err_r6_cut_for_r2": band(e_ng), "out_tol_r6_cut_for_r2": int((np.abs(e_ng) > TOL).sum()),
        "err_r6_true_cut": band(e_ok), "out_tol_r6_true_cut": int((np.abs(e_ok) > TOL).sum()),
        "err_r2_true_cut": band(e_r2), "out_tol_r2_true_cut": int((np.abs(e_r2) > TOL).sum()),
    }

    # ---- 確かめ1：丸み1・3・4・8mm（厚さ2mm）。丸み2mm との差 ----
    by_r = []
    for r in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
        a = parts_of_D(r, t); k5 = parts_of_D(r, t, 0.5)
        L = cut_length(p, "true", r=r)
        e = finished(dict(p, r=r), zt[0], zp[0], L=L2).sum(axis=1) - 100.0
        by_r.append({"t": t, "r": r, "r_over_t": r / t, "k": a["k"], "ded": a["ded"], "cut_len": L,
                     "cut_change_vs_r2": L - L2, "ded_k05": k5["ded"], "cut_change_vs_r2_k05": -(k5["ded"] - k5_2["ded"]) + 0.0,
                     "mean_err_cut_for_r2": float(e.mean()), "out_tol_cut_for_r2": int((np.abs(e) > TOL).sum())})
    # ---- 確かめ2：厚さ1・3mm（丸み2→6mm と、丸み＝厚さ→3倍） ----
    by_t = []
    for tt in [1.0, 2.0, 3.0]:
        for lab, r0, r1 in [("r2_to_r6", 2.0, 6.0), ("r_t_to_3t", tt, 3 * tt)]:
            if tt == 2.0 and lab == "r_t_to_3t":
                continue
            d0 = float(bend_ded(90.0, r0, tt)); d1 = float(bend_ded(90.0, r1, tt))
            by_t.append({"t": tt, "variant": lab, "r_from": r0, "r_to": r1, "ded_from": d0, "ded_to": d1,
                         "cut_change_per_bend": -(d1 - d0),
                         "cut_change_k05": -(float(bend_ded(90.0, r1, tt, 0.5)) - float(bend_ded(90.0, r0, tt, 0.5)))})
    out["by_radius_t2"] = by_r
    out["by_thickness"] = by_t

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_radius_t2.csv", by_r)
    wcsv(RES / "by_thickness.csv", by_t)
    rr = np.round(np.arange(0.5, 8.0001, 0.25), 2)
    curve = [{"r": float(r), "k": float(k_true(r, t)), "ded": float(bend_ded(90.0, r, t)), "ded_k05": float(bend_ded(90.0, r, t, 0.5)),
              "cut_len": float(cut_length(p, "true", r=r))} for r in rr]
    wcsv(DATA / "ded_by_radius_t2.csv", curve)
    with open(DATA / "p01_r6_err_pieces.csv", "w", encoding="utf-8") as f:
        f.write("piece,err_r6_cut_for_r2,err_r6_true_cut\n")
        for i in range(len(e_ng)):
            f.write(f"{i + 1},{e_ng[i]:.6f},{e_ok[i]:.6f}\n")

    # ---- 図1：丸みと伸びの分（厚さ2mm・90度） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(rr, [c["ded"] for c in curve], color=BLUE, label="伸びの分 D（k は置いた式どおり）")
    ax.plot(rr, [c["ded_k05"] for c in curve], color=GRAY, ls="--", label="k を0.5に固定した D")
    for r in [2.0, 6.0]:
        d = float(bend_ded(90.0, r, t))
        ax.plot(r, d, "o", color=ORANGE, zorder=3)
        if r == 2.0:
            ax.text(r + 0.1, d - 0.15, f"丸み{r:.0f}mm\nD＝{d:.4f}", ha="left", va="top", fontsize=9)
        else:
            ax.text(r - 0.15, d + 0.12, f"丸み{r:.0f}mm\nD＝{d:.4f}", ha="right", va="bottom", fontsize=9)
    ax.annotate("", xy=(6.0, a6["ded"]), xytext=(2.0, a6["ded"]), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, ls=":"))
    ax.annotate("", xy=(6.0, a6["ded"]), xytext=(6.0, a2["ded"]), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1))
    ax.plot([2.0, 6.0], [a2["ded"], a2["ded"]], color=ORANGE, lw=0.8, ls=":")
    ax.text(6.15, (a2["ded"] + a6["ded"]) / 2, f"{a6['ded'] - a2['ded']:.4f}mm", fontsize=9, color=ORANGE, va="center")
    ax.set_xlabel("内側の丸み r（mm）。厚さ2mm・90度")
    ax.set_ylabel("伸びの分 D（mm、1か所）")
    ax.set_ylim(1.5, 7.0)
    ax.set_title("丸みを2mm から6mm にすると、1か所の伸びの分が増え、切る長さはその分短くする", fontsize=10.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2472_ded_by_radius.png", SRC)

    # ---- 図2：丸み2mm の切る長さのまま丸み6mm で曲げる ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    bins = np.arange(-0.4, 2.0001, 0.01)
    ax.axvspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0, label="許容差 ±0.5mm")
    ax.hist(e_ok, bins=bins, color=GRAY, alpha=0.85, label=f"丸み6mm の本当の切る長さ（{L6:.4f}mm）で切る")
    ax.hist(e_ng, bins=bins, color=ORANGE, alpha=0.9, label=f"丸み2mm の切る長さ（{L2:.4f}mm）のまま")
    ax.set_xlabel("仕上がりの長さ − 図面の合計100mm（mm）")
    ax.set_ylabel("個数（10,000個のうち）")
    ax.set_title("丸み6mm で曲げる P01（厚さ2mm・90度1か所）", fontsize=11.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.62, 1.0))
    save(fig, "a2472_hist_r6_with_r2_cut.png", SRC + "。厚さ±3%・位置±0.2mm（標準偏差の3倍）")

    # ---- 図3：D の変わりの内わけ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labs = ["2×(角から曲げの\n始まりまで)の増え", "弧の長さの増え\n（D からは引く）", "伸びの分 D の増え", "（k を0.5に固定した\nD の増え）"]
    vals = [a6["setback_x2"] - a2["setback_x2"], -(a6["arc"] - a2["arc"]), a6["ded"] - a2["ded"], k5_6["ded"] - k5_2["ded"]]
    cols = [BLUE, GREEN, ORANGE, GRAY]
    ax.bar(range(4), vals, color=cols, width=0.55)
    ax.axhline(0, color=INK, lw=0.8)
    shown = [vals[0], a6["arc"] - a2["arc"], vals[2], vals[3]]
    for i, (v, s) in enumerate(zip(vals, shown)):
        ax.text(i, v + (0.25 if v >= 0 else -0.25), (f"−{s:.4f}" if i == 1 else f"+{s:.4f}") + "mm",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("丸み2mm→6mm の変わり（mm）")
    ax.set_ylim(-8.5, 9.5)
    ax.set_title("D＝2×(角から曲げの始まりまで)−弧の長さ の内わけ（厚さ2mm・90度）", fontsize=10.5)
    save(fig, "a2472_ded_breakdown.png", SRC)

    with open(RES / "a2472_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
