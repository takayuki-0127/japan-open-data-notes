"""2437 口が上に広がる円すいの器で高さの目盛りを等間隔に引くと、いちばん下の1目盛りといちばん上の1目盛りの量は何倍違うのか？（容器の目盛り）

企画137の共通の場（場の種2433）の円すいの器（底が平ら、底の半径0.2m・口の半径0.6m・高さ1.0m）。
高さ10cm ごとに目盛りを引き（10目盛り）、1目盛りの量＝vol_cone の差を出す。
主な量＝いちばん上の1目盛りの量÷いちばん下の1目盛りの量。
比べる式：1目盛りの量＝π×Δh×(r下²＋r下r上＋r上²)÷3（作りどおり）。
確かめ：0.1mm 刻みの足し算、先のとがった形（底の半径0）、底の半径0.3m など、目盛り5等分・20等分。
乱数は使わない（場面の種2437は使わない）。場の確かめ field_check は行う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_cone, field_check, FIELD_EXPECTED, CONE_R0, CONE_R1, CONE_H, FINE_DH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2437
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。口が上に広がる底の平らな円すいの器、式どおりの値"


def radius(y, r0=CONE_R0, r1=CONE_R1, H=CONE_H):
    return r0 + (r1 - r0) * np.asarray(y, dtype=float) / H


def per_mark(n=10, r0=CONE_R0, r1=CONE_R1, H=CONE_H):
    """高さを n 等分した目盛りの、1目盛りの量（L）"""
    hs = np.arange(n + 1) * H / n
    return np.diff(vol_cone(hs, r0, r1, H)) * 1000, hs


def per_mark_formula(n=10, r0=CONE_R0, r1=CONE_R1, H=CONE_H):
    """比べる式：π×Δh×(r下²＋r下r上＋r上²)÷3（L）"""
    hs = np.arange(n + 1) * H / n
    a, b = radius(hs[:-1], r0, r1, H), radius(hs[1:], r0, r1, H)
    return np.pi * (H / n) * (a * a + a * b + b * b) / 3 * 1000


def per_mark_fine(n=10, r0=CONE_R0, r1=CONE_R1, H=CONE_H, dh=FINE_DH):
    """0.1mm 刻みの足し算：各切れの真ん中の高さの円の面積×dh を足す（L）"""
    k = int(round(H / n / dh))
    out = []
    for a in range(n):
        y = (np.arange(a * k, (a + 1) * k) + 0.5) * dh
        out.append(float((np.pi * radius(y, r0, r1, H) ** 2).sum() * dh * 1000))
    return np.array(out)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    v, hs = per_mark(10)
    vf = per_mark_formula(10)
    vfine = per_mark_fine(10)
    full = float(vol_cone(CONE_H) * 1000)
    rows = []
    for i in range(10):
        rows.append({"mark": i + 1, "h_from_cm": round(hs[i] * 100), "h_to_cm": round(hs[i + 1] * 100),
                     "r_from_m": float(radius(hs[i])), "r_to_m": float(radius(hs[i + 1])),
                     "vol_L": float(v[i]), "formula_L": float(vf[i]), "fine_L": float(vfine[i]),
                     "share_of_full_pct": float(v[i] / full * 100),
                     "cum_pct": float(vol_cone(hs[i + 1]) * 1000 / full * 100)})
    out["main"] = {
        "full_L": full, "per_mark": rows,
        "bottom_mark_L": float(v[0]), "top_mark_L": float(v[-1]),
        "ratio_top_over_bottom": float(v[-1] / v[0]),
        "ratio_formula": float(vf[-1] / vf[0]), "ratio_fine": float(vfine[-1] / vfine[0]),
        "ratio_area_top_over_bottom_rim": float((CONE_R1 / CONE_R0) ** 2),
        "max_abs_formula_minus_vol_L": float(np.max(np.abs(vf - v))),
        "max_abs_fine_minus_vol_L": float(np.max(np.abs(vfine - v))),
        "bottom_half_pct_of_full": float(vol_cone(0.5) * 1000 / full * 100),
        "even_share_pct": 10.0, "tenth_of_full_L": full / 10,
    }

    # ---- 確かめ：形と目盛りの数 ----
    rob = []
    for name, r0, n in [("既定（底0.2m・10等分）", 0.2, 10), ("先のとがった形（底0）", 0.0, 10),
                        ("底の半径0.1m", 0.1, 10), ("底の半径0.3m", 0.3, 10), ("底の半径0.4m", 0.4, 10),
                        ("目盛り5等分", 0.2, 5), ("目盛り20等分", 0.2, 20)]:
        vv, _ = per_mark(n, r0)
        ff = per_mark_fine(n, r0)
        rob.append({"variant": name, "r0_m": r0, "r1_m": CONE_R1, "n_marks": n,
                    "bottom_mark_L": float(vv[0]), "top_mark_L": float(vv[-1]),
                    "ratio_top_over_bottom": float(vv[-1] / vv[0]), "ratio_fine": float(ff[-1] / ff[0]),
                    "full_L": float(vol_cone(CONE_H, r0) * 1000)})
    out["robust"] = rob
    # 底の半径を細かく変えた比（図3）
    r0s = np.round(np.arange(0.02, 0.601, 0.02), 2)
    sweep = [{"r0_m": float(r), "ratio_top_over_bottom": float(per_mark(10, r)[0][-1] / per_mark(10, r)[0][0])} for r in r0s]
    out["sweep_r0"] = sweep

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "per_mark.csv", rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "ratio_by_bottom_radius.csv", sweep)
    wcsv(DATA / "per_mark_10.csv", [{"mark": r["mark"], "h_from_cm": r["h_from_cm"], "h_to_cm": r["h_to_cm"],
                                     "vol_L": r["vol_L"]} for r in rows])

    # ---- 図1：1目盛りの量 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(10)
    cols = [BLUE] + [LIGHT] * 8 + [ORANGE]
    ax.bar(x, v, color=cols, width=0.65, label="1目盛りの量（式どおり）")
    ax.plot(x, vfine, "o", color=INK, ms=4, label="0.1mm 刻みの足し算")
    for xi, vv in zip(x, v):
        ax.text(xi, vv + 1.5, f"{vv:.1f}", ha="center", fontsize=8.5)
    ax.axhline(full / 10, color=GRAY, lw=1, ls="--")
    ax.text(-0.3, full / 10 + 1.5, f"満杯の10分の1（{full / 10:.1f}L）", ha="left", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels([f"{i * 10}〜\n{(i + 1) * 10}cm" for i in range(10)], fontsize=8.5)
    ax.set_ylabel("1目盛りの量（L）"); ax.set_ylim(0, max(v) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"いちばん上の1目盛りは、いちばん下の{v[-1] / v[0]:.3f}倍")
    save(fig, f"a{NO}_per_mark.png", SRC + "。底の半径0.2m・口の半径0.6m・高さ1.0m、目盛りは10cm ごと")

    # ---- 図2：器の形と目盛り（断面） ----
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot([-CONE_R0, -CONE_R1], [0, CONE_H], color=INK, lw=1.5)
    ax.plot([CONE_R0, CONE_R1], [0, CONE_H], color=INK, lw=1.5)
    ax.plot([-CONE_R0, CONE_R0], [0, 0], color=INK, lw=1.5)
    for i, (lo, hi) in enumerate(zip(hs[:-1], hs[1:])):
        c = BLUE if i == 0 else (ORANGE if i == 9 else LIGHT)
        if i in (0, 9):
            xs = [-radius(lo), radius(lo), radius(hi), -radius(hi)]
            ax.fill(xs, [lo, lo, hi, hi], color=c, alpha=0.8)
    for h in hs:
        ax.plot([radius(h), radius(h) + 0.04], [h, h], color=GRAY, lw=1)
        ax.text(radius(h) + 0.06, h, f"{h * 100:.0f}cm", va="center", fontsize=8, color=GRAY)
    ax.text(0, 0.05, f"いちばん下\n{v[0]:.3f}L", ha="center", va="center", fontsize=9, color="white")
    ax.text(0, 0.95, f"いちばん上 {v[-1]:.3f}L", ha="center", va="center", fontsize=9, color="white")
    ax.set_aspect("equal"); ax.set_xlim(-0.75, 0.85); ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("中心からの距離（m）"); ax.set_ylabel("底からの高さ（m）")
    ax.set_title("目盛りの間隔は同じでも、上ほど広い所を受け持つ")
    save(fig, f"a{NO}_shape.png", SRC + "。器を縦に切った断面")

    # ---- 図3：底の半径と比 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rr = [s["r0_m"] for s in sweep]; ra = [s["ratio_top_over_bottom"] for s in sweep]
    ax.plot(rr, ra, "-o", color=BLUE, ms=3.5)
    ax.plot([CONE_R0], [v[-1] / v[0]], "o", color=ORANGE, ms=8, zorder=5)
    ax.annotate(f"既定（底0.2m）\n{v[-1] / v[0]:.3f}倍", (CONE_R0, v[-1] / v[0]), xytext=(0.3, 30),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("底の半径（m）　口の半径0.6m・高さ1.0m はそのまま")
    ax.set_ylabel("いちばん上÷いちばん下（倍、対数の目盛り）")
    ax.set_title("底が細いほど、上と下の1目盛りの差は大きい")
    save(fig, f"a{NO}_ratio_by_bottom.png", SRC + "。底の半径を0.02m ごとに、目盛りは10等分。\n底の半径0（とがった形）は271倍で図の外")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
