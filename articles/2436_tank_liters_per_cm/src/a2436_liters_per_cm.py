"""2436 高さを1cm刻みで読むと、直径2m・長さ6mの槽では、底の近くと真ん中とで量の刻みはそれぞれ何リットルになるのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（直径2.0m・長さ6.0m・両端が平ら）。
「底の近く」＝0〜1cm、「真ん中」＝100〜101cm（99〜100cm と同じ、作りどおり）。
1cm 刻みの量の表（0〜200cm の200行）を data に出す。比べる式：真ん中は長さ×幅×0.01m ≒ 120L。
確かめ：5〜6cm・10〜11cm、長さ4m・8m、読みの刻み5mm・2cm。
この場面は乱数を使わない（場の確かめだけ field_check() を流す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, vol_hcyl_fine, width, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2436
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の寝かせた円い槽（直径2.0m・長さ6.0m・両端が平ら）"


def band_L(a_cm, b_cm, D=D_TANK, L=L_TANK):
    """高さ a〜b cm の間の量（L）"""
    return float(vol_hcyl(b_cm / 100, D, L) - vol_hcyl(a_cm / 100, D, L)) * 1000


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 1cm 刻みの表（200行） ----
    edges = np.arange(201) / 100
    v = vol_hcyl(edges) * 1000
    per_cm = np.diff(v)
    table = []
    for i in range(200):
        table.append({"from_cm": i, "to_cm": i + 1, "L_per_cm": float(per_cm[i]),
                      "cum_L_at_to": float(v[i + 1]),
                      "guide_len_x_width_mid_L": float(L_TANK * width((i + 0.5) / 100) * 0.01 * 1000)})

    # ---- 主な値 ----
    bottom = band_L(0, 1); middle = band_L(100, 101)
    out["main"] = {"bottom_0_1cm_L": bottom, "middle_100_101cm_L": middle, "middle_99_100cm_L": band_L(99, 100),
                   "ratio_middle_over_bottom": middle / bottom,
                   "guide_middle_L": L_TANK * D_TANK * 0.01 * 1000,
                   "bottom_fine_0p1mm_L": vol_hcyl_fine(0.01) * 1000,
                   "middle_fine_0p1mm_L": (vol_hcyl_fine(1.01) - vol_hcyl_fine(1.0)) * 1000,
                   "max_L_per_cm": float(per_cm.max()), "min_L_per_cm": float(per_cm.min()),
                   "full_L": float(v[-1]),
                   "rows_below_60L": int((per_cm < 60).sum()),
                   "rows_at_least_100L": int((per_cm >= 100).sum())}

    # ---- 確かめ1：ほかの帯 ----
    out["bands"] = [{"band": f"{a}〜{a + 1}cm", "L": band_L(a, a + 1), "over_bottom": band_L(a, a + 1) / bottom,
                     "over_middle": band_L(a, a + 1) / middle}
                    for a in (0, 1, 2, 5, 10, 20, 50, 100, 150, 199)]
    # ---- 確かめ2：長さ4m・8m ----
    out["by_length"] = [{"L_m": L, "bottom_L": band_L(0, 1, D_TANK, L), "middle_L": band_L(100, 101, D_TANK, L),
                         "ratio": band_L(100, 101, D_TANK, L) / band_L(0, 1, D_TANK, L)} for L in (4.0, 6.0, 8.0)]
    # ---- 確かめ3：読みの刻み5mm・2cm ----
    out["by_read_step"] = [{"step_cm": s, "bottom_L": band_L(0, s), "middle_L": band_L(100, 100 + s),
                            "ratio": band_L(100, 100 + s) / band_L(0, s)} for s in (0.5, 1.0, 2.0)]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(DATA / "liters_per_cm_table.csv", table)
    wcsv(RES / "bands.csv", out["bands"])
    wcsv(RES / "checks.csv",
         [{"check": f"長さ{x['L_m']:.0f}m・刻み1cm", "bottom_L": x["bottom_L"], "middle_L": x["middle_L"], "ratio": x["ratio"]}
          for x in out["by_length"]]
         + [{"check": f"長さ6m・刻み{x['step_cm']:g}cm", "bottom_L": x["bottom_L"], "middle_L": x["middle_L"], "ratio": x["ratio"]}
            for x in out["by_read_step"] if x["step_cm"] != 1.0])

    # ---- 図1：1cm ごとの量 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(200) + 0.5
    ax.bar(x, per_cm, 1.0, color=LIGHT, ec="none")
    ax.axhline(120, color=GRAY, ls="--", lw=1.0)
    ax.text(203, 120, "目安 120L\n（6m×2m×1cm）", va="center", fontsize=8.5, color=GRAY)
    for i, col in ((0, ORANGE), (100, GREEN)):
        ax.bar(i + 0.5, per_cm[i], 1.6, color=col)
    ax.annotate(f"0〜1cm：{bottom:.3f}L", (1, bottom), xytext=(12, 30), fontsize=9.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.annotate(f"100〜101cm：{middle:.3f}L", (100.5, middle), xytext=(108, 140), fontsize=9.5, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8))
    ax.set_xlim(0, 200); ax.set_ylim(0, 155); ax.set_xticks(range(0, 201, 20))
    ax.set_xlabel("液の高さ（cm）"); ax.set_ylabel("その1cm の量（L）")
    ax.set_title("1cm の量は、底の近くで11.297L、真ん中で119.998L（10.622倍）")
    save(fig, f"a{NO}_liters_per_cm.png", SRC + "。棒1本が1cm 分の量")

    # ---- 図2：帯ごとの量 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bs = [b for b in out["bands"] if b["band"] in ("0〜1cm", "1〜2cm", "5〜6cm", "10〜11cm", "20〜21cm", "50〜51cm", "100〜101cm")]
    xx = np.arange(len(bs))
    ax.bar(xx, [b["L"] for b in bs], 0.6, color=[ORANGE] + [LIGHT] * (len(bs) - 2) + [GREEN])
    for xi, b in zip(xx, bs):
        ax.text(xi, b["L"] + 2, f"{b['L']:.3f}L\n（{b['over_bottom']:.2f}倍）", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([b["band"] for b in bs], fontsize=9)
    ax.set_ylim(0, 150); ax.set_ylabel("その1cm の量（L）")
    ax.set_xlabel("高さの帯。かっこは0〜1cm に対する倍")
    ax.set_title("底から5cm 上がるだけで、1cm の量は3倍あまりになる")
    save(fig, f"a{NO}_bands.png", SRC)

    # ---- 図3：長さと読みの刻みを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, rows, lab, ttl in ((axes[0], out["by_length"], lambda r: f"長さ{r['L_m']:.0f}m", "長さを変える（刻み1cm）"),
                               (axes[1], out["by_read_step"], lambda r: f"刻み{r['step_cm']:g}cm", "読みの刻みを変える（長さ6m）")):
        xx = np.arange(len(rows)); w = 0.36
        bt = [r["bottom_L"] for r in rows]; md = [r["middle_L"] for r in rows]
        ax.bar(xx - w / 2, bt, w, color=ORANGE, label="底の近く（0cm から1刻み）")
        ax.bar(xx + w / 2, md, w, color=GREEN, label="真ん中（100cm から1刻み）")
        for xi, a, b, r in zip(xx, bt, md, rows):
            ax.text(xi - w / 2, a + 3, f"{a:.1f}", ha="center", va="bottom", fontsize=8.5)
            ax.text(xi + w / 2, b + 3, f"{b:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(xx); ax.set_xticklabels([f"{lab(r)}\n真ん中÷底 {r['ratio']:.2f}倍" for r in rows], fontsize=9)
        ax.set_ylim(0, 290); ax.set_ylabel("1刻みの量（L）")
        ax.set_title(ttl, fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("長さを変えても倍は同じ。刻みが粗いほど、底と真ん中の倍は小さくなる", fontsize=12.5)
    fig.tight_layout()
    save(fig, f"a{NO}_length_and_step.png", SRC + "")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
