"""2597 許容差を割合ではなく±0.5mmと決めると、縮みのばらつきが同じでも、50mmの物と200mmの物とで入る割合は何%ずつなのか？（縮みの見込み）

企画150の共通の場（場の種2589）の10,000個を使う。狙いの長さ L を50mm・200mm（確かめに100mm）にし、
型はそれぞれ L÷0.846（合わせた縮み15.4% で割って戻す）。縮みは共通の場のまま。
許容差を ±0.5mm（長さによらず同じ mm）とした場合と、±1%（長さに比例）とした場合で、入る割合を数える。
この場面は場面の乱数を使わない（場面の種2597は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, mold_div, pass_rate, field_check, FIELD_EXPECTED, S_TOTAL, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2597）。企画150の共通の場（乱数 seed 2589）"
TOL_MM = 0.5


def run_len(d, f, L, tol_abs=None):
    """狙い L mm の物を型 L÷(1−0.154) で作ったときの仕上がりと入る割合"""
    fin = finish(mold_div(L, S_TOTAL), d, f)
    return fin, pass_rate(fin, L, tol_abs=tol_abs)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    d, fx, _ = shrink(P)

    # ---- 主な比べ：±0.5mm と ±1% ----
    main_rows = []
    fins = {}
    for L in (50, 100, 200):
        fin, p_abs = run_len(d, fx, L, tol_abs=TOL_MM)
        _, p_pct = run_len(d, fx, L)
        dev = fin - L
        fins[L] = fin
        main_rows.append({"target_mm": L, "mold_mm": float(mold_div(L, S_TOTAL)),
                          "tol_abs_mm": TOL_MM, "tol_abs_as_pct": 100 * TOL_MM / L,
                          "pass_abs05_pct": 100 * p_abs, "pass_pct1_pct": 100 * p_pct,
                          "n_pass_abs05": int(round(p_abs * len(fin))),
                          "dev_mean_mm": float(dev.mean()), "dev_sd_mm": float(dev.std()),
                          "dev_sd_pct_of_target": float(100 * dev.std() / L)})
    by = {r["target_mm"]: r for r in main_rows}
    out["main"] = {"by_length": main_rows,
                   "pass_50_abs05_equals_common_100_pct1": by[50]["n_pass_abs05"] == int(round(pass_rate(finish(mold_div(100, S_TOTAL), d, fx)) * len(d))),
                   "gap_50_minus_200_pt": by[50]["pass_abs05_pct"] - by[200]["pass_abs05_pct"],
                   "sd_ratio_200_over_50": by[200]["dev_sd_mm"] / by[50]["dev_sd_mm"]}
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：許容差 ±1mm、厚さ3mm だけ ----
    rob = []
    d3, fx3, _ = shrink(P, t=3)
    for name, dd, ff, tol in [("±0.5mm（主な比べ）", d, fx, 0.5), ("±1mm", d, fx, 1.0), ("±0.5mm・厚さ3mm だけ", d3, fx3, 0.5),
                              ("±1%（長さに比例）", d, fx, None)]:
        row = {"variant": name}
        for L in (50, 100, 200):
            row[f"pass_{L}_pct"] = 100 * run_len(dd, ff, L, tol_abs=tol)[1]
        rob.append(row)
    out["robust"] = rob

    # ---- 長さを並べる（20〜300mm、10mm おき）----
    curve = []
    for L in range(20, 301, 10):
        curve.append({"target_mm": L, "pass_abs05_pct": 100 * run_len(d, fx, L, tol_abs=0.5)[1],
                      "pass_abs1_pct": 100 * run_len(d, fx, L, tol_abs=1.0)[1],
                      "pass_pct1_pct": 100 * run_len(d, fx, L)[1]})
    out["curve_note"] = "data/curve_by_length.csv（20〜300mm、10mm おき）"
    c = {r["target_mm"]: r for r in curve}
    out["curve_pick"] = {str(L): c[L] for L in (20, 50, 100, 150, 200, 300)}

    # ---- 書き出し ----
    with open(RES / "a2597_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_length.csv", main_rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "curve_by_length.csv", curve)
    edges = np.round(np.arange(-7.5, 7.5001, 0.1), 1)
    h50, _ = np.histogram(fins[50] - 50, bins=edges)
    h200, _ = np.histogram(fins[200] - 200, bins=edges)
    with open(DATA / "dev_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_lo_mm,bin_hi_mm,count_50mm,count_200mm\n")
        for i in range(len(h50)):
            f.write(f"{edges[i]:.1f},{edges[i + 1]:.1f},{h50[i]},{h200[i]}\n")

    # ---- 図1：長さごとの入る割合（±0.5mm と ±1%）----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(3)
    v_abs = [by[L]["pass_abs05_pct"] for L in (50, 100, 200)]
    v_pct = [by[L]["pass_pct1_pct"] for L in (50, 100, 200)]
    ax.bar(x - 0.18, v_abs, width=0.36, color=BLUE, label="許容差 ±0.5mm")
    ax.bar(x + 0.18, v_pct, width=0.36, color=GRAY, label="許容差 ±1%")
    for i in range(3):
        ax.text(x[i] - 0.18, v_abs[i] + 1.5, f"{v_abs[i]:.2f}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, v_pct[i] + 1.5, f"{v_pct[i]:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"狙い{L}mm\n（±0.5mm＝±{100 * 0.5 / L:g}%）" for L in (50, 100, 200)], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("許容差に入る割合（%）")
    ax.set_title("同じ縮みのばらつきで、許容差を mm で決めた場合と割合で決めた場合")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2597_pass_by_length.png", SRC + "。型は狙い÷0.846、10,000個")

    # ---- 図2：長さを並べる ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    Ls = [r["target_mm"] for r in curve]
    ax.plot(Ls, [r["pass_abs05_pct"] for r in curve], color=BLUE, marker="o", ms=3, label="±0.5mm")
    ax.plot(Ls, [r["pass_abs1_pct"] for r in curve], color=GREEN, marker="o", ms=3, label="±1mm")
    ax.plot(Ls, [r["pass_pct1_pct"] for r in curve], color=GRAY, ls="--", label="±1%（長さに比例）")
    for L in (50, 200):
        ax.plot([L], [by[L]["pass_abs05_pct"]], "o", color=ORANGE, ms=7, zorder=5)
        if L == 50:
            ax.annotate(f"{L}mm：{by[L]['pass_abs05_pct']:.2f}%", (L, by[L]["pass_abs05_pct"]), xytext=(110, 94),
                        textcoords="data", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
        else:
            ax.annotate(f"{L}mm：{by[L]['pass_abs05_pct']:.2f}%", (L, by[L]["pass_abs05_pct"]), xytext=(8, 6),
                        textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(0, 310); ax.set_ylim(0, 105)
    ax.set_xlabel("狙いの長さ（mm）"); ax.set_ylabel("許容差に入る割合（%）")
    ax.set_title("許容差を mm で決めると、長い物ほど入る割合が下がる")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, "a2597_pass_curve.png", SRC + "。20〜300mm を10mm おき")

    # ---- 図3：仕上がりのずれの分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    mids = (edges[:-1] + edges[1:]) / 2
    ax.step(mids, h50, where="mid", color=BLUE, label=f"狙い50mm（標準偏差{by[50]['dev_sd_mm']:.3f}mm）")
    ax.step(mids, h200, where="mid", color=ORANGE, label=f"狙い200mm（標準偏差{by[200]['dev_sd_mm']:.3f}mm）")
    ax.axvspan(-0.5, 0.5, color=LIGHT, alpha=0.4, lw=0, label="±0.5mm")
    ax.set_xlim(-7.5, 7.5); ax.set_ylim(0, None)
    ax.set_xlabel("仕上がり−狙い（mm）"); ax.set_ylabel("物の数（0.1mm ごと）")
    ax.set_title("縮みのばらつきは同じでも、mm のずれは長さに比例して広がる")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2597_dev_hist.png", SRC + "。10,000個")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
