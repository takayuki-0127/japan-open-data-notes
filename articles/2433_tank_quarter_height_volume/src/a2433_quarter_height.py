"""2433 寝かせた直径2mの円い槽で、高さが半分の1mなら量は半分なのに、高さ0.5mのとき量は満杯の何%なのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（直径2.0m・長さ6.0m・両端が平ら）。
数える量＝vol_hcyl(0.5)÷満杯。式（弓形の面積）の値と、0.1mm 刻みの足し算の値を並べる。
高さ0〜2m の量の曲線（10cm ごと）も出す。
確かめ：直径1m で0.25m・3m で0.75m、足し算の刻み1mm・1cm、高さ0.2・1.5m。
この場面は乱数を使わない（場の確かめだけ field_check() を流す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, vol_hcyl_fine, seg_area, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2433
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の寝かせた円い槽（直径2.0m・長さ6.0m・両端が平ら）"


def frac(h, D=D_TANK, L=L_TANK):
    return float(vol_hcyl(h, D, L) / vol_hcyl(D, D, L) * 100)


def frac_fine(h, D=D_TANK, L=L_TANK, dh=1e-4):
    return vol_hcyl_fine(h, D, L, dh) / float(vol_hcyl(D, D, L)) * 100


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    full_L = float(vol_hcyl(D_TANK)) * 1000

    # ---- 主な値：高さ0.5m ----
    h = 0.5
    main = {"D_m": D_TANK, "L_m": L_TANK, "h_m": h, "full_L": full_L,
            "vol_formula_L": float(vol_hcyl(h)) * 1000, "vol_fine_L": vol_hcyl_fine(h) * 1000,
            "frac_formula_pct": frac(h), "frac_fine_pct": frac_fine(h),
            "fine_minus_formula_pt": frac_fine(h) - frac(h),
            "height_ratio_pct": h / D_TANK * 100,
            "frac_h1_formula_pct": frac(1.0), "frac_h1_fine_pct": frac_fine(1.0)}
    main["frac_over_height_ratio"] = main["frac_formula_pct"] / main["height_ratio_pct"]
    out["main"] = main

    # ---- 曲線：高さ0〜2m の10cm ごと ----
    curve = []
    for i in range(21):
        hh = i / 10
        curve.append({"h_cm": i * 10, "vol_formula_L": float(vol_hcyl(hh)) * 1000,
                      "vol_fine_L": vol_hcyl_fine(hh) * 1000,
                      "frac_formula_pct": frac(hh), "frac_fine_pct": frac_fine(hh),
                      "height_ratio_pct": hh / D_TANK * 100})
    out["curve_10cm"] = curve

    # ---- 確かめ1：直径を変える（高さ÷直径＝0.25） ----
    by_D = []
    for D in (1.0, 2.0, 3.0):
        hh = D / 4
        by_D.append({"D_m": D, "h_m": hh, "full_L": float(vol_hcyl(D, D, L_TANK)) * 1000,
                     "vol_formula_L": float(vol_hcyl(hh, D, L_TANK)) * 1000,
                     "frac_formula_pct": frac(hh, D), "frac_fine_pct": frac_fine(hh, D)})
    out["by_diameter"] = by_D
    # 長さを変えても割合は同じ（作りどおり）
    out["by_length"] = [{"L_m": L, "frac_formula_pct": frac(0.5, D_TANK, L)} for L in (4.0, 6.0, 8.0)]

    # ---- 確かめ2：足し算の刻み ----
    by_dh = []
    for dh, nm in ((1e-4, "0.1mm"), (1e-3, "1mm"), (1e-2, "1cm")):
        v = frac_fine(0.5, dh=dh)
        by_dh.append({"step": nm, "dh_m": dh, "frac_fine_pct": v, "minus_formula_pt": v - frac(0.5)})
    for a, b in zip(by_dh[1:], by_dh[:-1]):
        a["diff_over_finer_step_diff"] = a["minus_formula_pt"] / b["minus_formula_pt"]
    out["by_fine_step"] = by_dh

    # ---- 確かめ3：ほかの高さ ----
    out["other_heights"] = [{"h_m": hh, "frac_formula_pct": frac(hh), "frac_fine_pct": frac_fine(hh),
                             "height_ratio_pct": hh / D_TANK * 100} for hh in (0.2, 0.5, 1.0, 1.5)]
    # 上下の対称：h と D−h の割合の和は100%（作りどおり）
    out["symmetry_0p5_1p5_sum_pct"] = frac(0.5) + frac(1.5)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "checks.csv",
         [{"check": f"直径{x['D_m']:.0f}m・高さ{x['h_m']}m", "frac_formula_pct": x["frac_formula_pct"],
           "frac_fine_pct": x["frac_fine_pct"]} for x in by_D]
         + [{"check": f"足し算の刻み{x['step']}（高さ0.5m）", "frac_formula_pct": frac(0.5),
             "frac_fine_pct": x["frac_fine_pct"]} for x in by_dh]
         + [{"check": f"高さ{x['h_m']}m", "frac_formula_pct": x["frac_formula_pct"],
             "frac_fine_pct": x["frac_fine_pct"]} for x in out["other_heights"]])
    wcsv(DATA / "curve_10cm.csv", curve)

    # ---- 図1：高さと量の割合の曲線 ----
    hs = np.linspace(0, D_TANK, 401)
    fr = vol_hcyl(hs) / vol_hcyl(D_TANK) * 100
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(hs * 100, hs / D_TANK * 100, "--", color=GRAY, lw=1.2, label="高さの割合（高さ÷直径）")
    ax.plot(hs * 100, fr, color=BLUE, lw=2.2, label="量の割合（式）")
    ax.plot([c["h_cm"] for c in curve], [c["frac_fine_pct"] for c in curve], "o", color=ORANGE, ms=4.5,
            label="0.1mm 刻みの足し算（10cm ごと）")
    for hh, dy in ((0.5, -7), (1.0, -9), (1.5, -9)):
        v = frac(hh)
        ax.plot(hh * 100, v, "o", color=INK, ms=6, zorder=5)
        ax.annotate(f"高さ{hh * 100:.0f}cm：{v:.3f}%", (hh * 100, v), xytext=(hh * 100 + 6, v + dy - 2),
                    fontsize=9.5, color=INK)
    ax.set_xlim(0, 200); ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 201, 25)); ax.set_yticks(range(0, 101, 10))
    ax.set_xlabel("液の高さ（cm）"); ax.set_ylabel("満杯に対する量（%）")
    ax.grid(color="#eeeeee", lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("高さ0.5m（直径の4分の1）で、量は満杯の19.550%")
    save(fig, f"a{NO}_height_vs_volume.png", SRC + "。量の割合は直径・長さによらない（作りどおり）")

    # ---- 図2：断面の図（高さ0.5m と1.0m） ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, hh in zip(axes, (0.5, 1.0)):
        ax.add_patch(plt.Circle((0, 1), 1, fill=False, ec=INK, lw=1.5, zorder=3))
        y = np.linspace(0, hh, 300)
        w = np.sqrt(np.maximum(y * (2 - y), 0))
        ax.fill_betweenx(y, -w, w, color=LIGHT)
        ax.plot([-1.25, 1.25], [hh, hh], color=BLUE, lw=1.2)
        ax.text(1.28, hh, f"高さ{hh * 100:.0f}cm", va="center", fontsize=9.5, color=BLUE)
        ax.text(0, hh / 2 if hh < 0.8 else 0.45, f"断面の\n{frac(hh):.3f}%", ha="center", va="center", fontsize=10)
        ax.plot([1.18, 1.18], [0, 2], color=GRAY, lw=0.8)
        ax.text(1.22, 1.55, "直径\n200cm", fontsize=8.5, color=GRAY)
        ax.set_aspect("equal"); ax.set_xlim(-1.3, 2.0); ax.set_ylim(-0.05, 2.05); ax.axis("off")
        ax.set_title(f"高さ{hh * 100:.0f}cm（直径の{hh / 2 * 100:.0f}%）", fontsize=11)
    fig.suptitle("底のほうは幅が狭いので、高さの4分の1でも量は2割に届かない", fontsize=12.5)
    save(fig, f"a{NO}_cross_section.png", SRC + "。断面を槽の端から見た図（量の割合は断面の面積の割合と同じ）")

    # ---- 図3：足し算の刻みと式の値の差 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = [x["step"] for x in by_dh]; vals = [x["minus_formula_pt"] for x in by_dh]
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, vals, 0.5, color=[ORANGE, LIGHT, GRAY])
    for y, v in zip(yy, vals):
        ax.text(v * 1.08 if v > 0 else 0, y, f" +{v:.6f}ポイント", va="center", fontsize=9.5)
    ax.set_yticks(yy); ax.set_yticklabels([f"刻み{n}" for n in names])
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1e-1)
    ax.set_xlabel("足し算の割合−式の割合（ポイント、対数の目盛り）")
    ax.set_title("高さ0.5m：刻みを10分の1にするごとに、式との差は約31分の1に縮んだ")
    save(fig, f"a{NO}_fine_step.png", SRC + "。足し算は各切れの真ん中の幅×刻み×長さを足したもの")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
