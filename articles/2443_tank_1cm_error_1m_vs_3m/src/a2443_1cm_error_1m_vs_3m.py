"""2443 高さの読みを1cm誤ったときの量のずれは、直径1mの槽と3mの槽とで、満杯の量に対してそれぞれ何%なのか？（容器の目盛り）

企画137の共通の場（場の種2433）の寝かせた円い槽の式を使い、直径1m と3m（長さはどちらも6m）で、
高さ h の読みを＋1cm 誤ったときのずれ＝(vol_hcyl(h＋0.01)−vol_hcyl(h))÷満杯 を、高さ0〜(直径−1cm) の
0.1mm ごとに数える。主な量＝いちばん大きいずれと平均。参考に直径2m。乱数は使わない（場の確かめだけ流す）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, vol_hcyl, vol_hcyl_fine, width, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2443）。企画137の寝かせた円い槽の式（乱数は使わない）"
DIAS = (1.0, 2.0, 3.0)
GRID = 1e-4


def err_curve(D, L=6.0, e=0.01):
    """高さ h（0.1mm ごと）の読みを e 誤ったときの量のずれ（満杯に対する%、と L）。
    e＞0：h は 0〜D−e、ずれ＝V(h＋e)−V(h)。e＜0：h は |e|〜D、ずれ＝V(h)−V(h−|e|)（大きさで返す）"""
    a = abs(e)
    n = int(round((D - a) / GRID))
    base = np.arange(n + 1) * GRID
    if e > 0:
        hs = base
        d = vol_hcyl(hs + a, D, L) - vol_hcyl(hs, D, L)
    else:
        hs = base + a
        d = vol_hcyl(hs, D, L) - vol_hcyl(hs - a, D, L)
    full = vol_hcyl(D, D, L)
    return hs, d / full * 100, d * 1000


def summary(D, L=6.0, e=0.01):
    hs, pct, lit = err_curve(D, L, e)
    i = int(np.argmax(pct))
    full = vol_hcyl(D, D, L)
    a = abs(e)
    mid = (vol_hcyl(D / 2 + a / 2, D, L) - vol_hcyl(D / 2 - a / 2, D, L))
    return {"D_m": D, "L_m": L, "err_m": e, "full_L": float(full * 1000),
            "max_pct": float(pct[i]), "max_L": float(lit[i]), "max_at_h_m": float(hs[i]),
            "mean_pct": float(pct.mean()), "mean_L": float(lit.mean()), "min_pct": float(pct.min()),
            "middle_centered_pct": float(mid / full * 100), "middle_centered_L": float(mid * 1000),
            "formula_middle_pct": float(2 * a / (np.pi * D / 2) * 100),
            "formula_mean_pct_approx": float(a / D * 100),
            "n_heights": int(len(hs))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["main"] = {str(D): summary(D) for D in DIAS}
    m1, m3 = out["main"]["1.0"], out["main"]["3.0"]
    out["main"]["ratio_1m_over_3m"] = {"max_pct": m1["max_pct"] / m3["max_pct"], "mean_pct": m1["mean_pct"] / m3["mean_pct"],
                                       "max_L_3m_over_1m": m3["max_L"] / m1["max_L"]}
    # 細かく刻んだ足し算で真ん中の1cm を確かめる
    out["fine_check"] = {str(D): {"middle_fine_pct": (vol_hcyl_fine(D / 2 + 0.005, D) - vol_hcyl_fine(D / 2 - 0.005, D))
                                  / vol_hcyl(D, D) * 100} for D in DIAS}
    # 確かめ：誤りの大きさ・向き、長さ
    robust = []
    for D in DIAS:
        for e in (0.005, 0.01, 0.02, -0.01):
            robust.append(summary(D, 6.0, e))
        for L in (2.0, 8.0):
            robust.append(summary(D, L, 0.01))
    out["robust"] = robust
    # 高さの割合ごとの表（10分の1ごと）
    table = []
    for D in DIAS:
        for f in np.round(np.arange(0.0, 1.0, 0.1), 1):
            h = f * D
            if h > D - 0.01 + 1e-9:
                continue
            d = vol_hcyl(h + 0.01, D) - vol_hcyl(h, D)
            table.append({"D_m": D, "h_over_D": float(f), "h_m": float(round(h, 4)),
                          "err_pct": float(d / vol_hcyl(D, D) * 100), "err_L": float(d * 1000)})
    out["by_height_share"] = table

    with open(RES / "a2443_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["D_m", "L_m", "err_m", "full_L", "max_pct", "max_L", "max_at_h_m", "mean_pct", "mean_L",
            "formula_middle_pct", "formula_mean_pct_approx"]
    with open(RES / "robust.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys)
        for r in robust:
            w.writerow([round(r[k], 6) if isinstance(r[k], float) else r[k] for k in keys])
    with open(RES / "by_height_share.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in table:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    # data：1cm ごとの高さでのずれ（3つの直径）
    with open(DATA / "err_curve_1cm.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["D_m", "h_m", "err_pct", "err_L"])
        for D in DIAS:
            for k in range(int(round(D * 100))):
                h = k / 100
                d = vol_hcyl(h + 0.01, D) - vol_hcyl(h, D)
                w.writerow([D, h, round(float(d / vol_hcyl(D, D) * 100), 6), round(float(d * 1000), 4)])

    colors = {1.0: ORANGE, 2.0: GRAY, 3.0: BLUE}
    # 図1：高さ÷直径に対する%ずれ
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for D in DIAS:
        hs, pct, lit = err_curve(D)
        ax.plot((hs + 0.005) / D, pct, color=colors[D], lw=2, label=f"直径{D:.0f}m（いちばん大きい{out['main'][str(D)]['max_pct']:.3f}%）")
    ax.set_xlabel("読んだ高さ÷直径（誤った1cm の真ん中の高さ）")
    ax.set_ylabel("満杯に対するずれ（%）")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.65)
    ax.set_title("高さを1cm 誤ったときの量のずれ（満杯に対する%、長さ6m）")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2443_pct_by_height.png", SRC)

    # 図2：L で見たずれ
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for D in DIAS:
        hs, pct, lit = err_curve(D)
        ax.plot(hs + 0.005, lit, color=colors[D], lw=2, label=f"直径{D:.0f}m（満杯{out['main'][str(D)]['full_L']:,.0f}L）")
    ax.set_xlabel("誤った1cm の真ん中の高さ（m）")
    ax.set_ylabel("1cm の誤りの量（L）")
    ax.set_xlim(0, 3); ax.set_ylim(0, 200)
    ax.set_title("L で見ると、直径3m の槽のほうが1cm の量は大きい")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2443_liters_by_height.png", SRC)

    # 図3：いちばん大きいずれと平均（直径ごと）
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(3); wbar = 0.36
    mx = [out["main"][str(D)]["max_pct"] for D in DIAS]
    mn = [out["main"][str(D)]["mean_pct"] for D in DIAS]
    b1 = ax.bar(x - wbar / 2, mx, wbar, color=ORANGE, label="いちばん大きい（真ん中の高さ）")
    b2 = ax.bar(x + wbar / 2, mn, wbar, color=LIGHT, edgecolor=BLUE, label="高さ0.1mm ごとの平均")
    for bars, vals in ((b1, mx), (b2, mn)):
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.02, f"{v:.3f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"直径{D:.0f}m" for D in DIAS])
    ax.set_ylabel("満杯に対するずれ（%）")
    ax.set_ylim(0, 1.5)
    ax.set_title("1cm の読み誤り：細い槽ほど満杯に対する割合で大きい")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2443_max_mean_by_diameter.png", SRC)

    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
