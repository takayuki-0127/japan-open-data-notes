"""2439 断面を高さ10cmごとの台形で足して量の表を作ると、本当の量より何%小さく出るのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（寝かせた円い槽、直径2m・長さ6m、両端が平ら）。
表の量＝vol_trap(h, step=0.1)：高さ10cm ごとの液の面の幅を直線で結んだ台形を足し、長さを掛けた量。
本当の量＝vol_hcyl(h)（弓形の面積の式）。主な量＝満杯での%ずれ（表−本当）÷本当。
高さ10cm ごとの表（20行）で、どの高さの切れで足りなくなるかも出す。
確かめ：刻み5cm・20cm（ほか1・2・25・50cm）、直径1m・3m、0.1mm 刻みの足し算との比べ。
乱数は使わない（場面の種2439は使わない）。場の確かめ field_check は行う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, vol_trap, vol_hcyl_fine, width, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2439
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。直径2m・長さ6m の寝かせた円い槽、式どおりの値"


def pct(a, b):
    return (a - b) / b * 100


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    full = float(vol_hcyl(D_TANK))

    # ---- 10cm ごとの表（20行） ----
    rows = []
    for i in range(20):
        lo, hi = round(i * 0.1, 1), round((i + 1) * 0.1, 1)
        t_cum, r_cum = float(vol_hcyl(hi)), vol_trap(hi)
        t_sl = float(vol_hcyl(hi) - vol_hcyl(lo))
        w0, w1 = float(width(lo)), float(width(hi))
        r_sl = (w0 + w1) / 2 * 0.1 * L_TANK
        rows.append({"h_from_cm": round(lo * 100), "h_to_cm": round(hi * 100), "width_from_m": w0, "width_to_m": w1,
                     "slice_true_L": t_sl * 1000, "slice_table_L": r_sl * 1000, "slice_short_L": (r_sl - t_sl) * 1000,
                     "slice_pct": pct(r_sl, t_sl), "cum_true_L": t_cum * 1000, "cum_table_L": r_cum * 1000,
                     "cum_diff_L": (r_cum - t_cum) * 1000, "cum_pct": pct(r_cum, t_cum)})
    out["main"] = {
        "full_true_L": full * 1000, "full_table_L": vol_trap(D_TANK) * 1000,
        "full_diff_L": (vol_trap(D_TANK) - full) * 1000, "full_pct": pct(vol_trap(D_TANK), full),
        "at_h": {str(h): pct(vol_trap(h), float(vol_hcyl(h))) for h in (0.1, 0.2, 0.5, 1.0, 1.5)},
        "bottom_slice_short_L": rows[0]["slice_short_L"], "bottom_slice_pct": rows[0]["slice_pct"],
        "top_slice_short_L": rows[-1]["slice_short_L"],
        "bottom_two_slices_share_of_short_pct": (rows[0]["slice_short_L"] + rows[1]["slice_short_L"]) / (vol_trap(D_TANK) - full) / 1000 * 100,
        "ends_two_slices_share_of_short_pct": (rows[0]["slice_short_L"] + rows[-1]["slice_short_L"]) / (vol_trap(D_TANK) - full) / 1000 * 100,
        "any_slice_over": bool(any(r["slice_short_L"] > 0 for r in rows)),
    }
    # 細かい高さ（1cm ごと）で表の量のずれ：どこでも小さいか
    hh = np.round(np.arange(0.01, 2.0001, 0.01), 2)
    fine_curve = [{"h_cm": int(round(h * 100)), "table_pct": pct(vol_trap(h), float(vol_hcyl(h)))} for h in hh]
    out["main"]["max_table_pct_1cm_grid"] = max(r["table_pct"] for r in fine_curve)
    out["main"]["min_table_pct_1cm_grid"] = min(r["table_pct"] for r in fine_curve)

    # ---- 確かめ ----
    rob = []
    for name, D, step in [("刻み1cm", 2.0, 0.01), ("刻み2cm", 2.0, 0.02), ("刻み5cm", 2.0, 0.05), ("刻み10cm（主）", 2.0, 0.1),
                          ("刻み20cm", 2.0, 0.2), ("刻み25cm", 2.0, 0.25), ("刻み50cm", 2.0, 0.5),
                          ("直径1m・刻み10cm", 1.0, 0.1), ("直径3m・刻み10cm", 3.0, 0.1),
                          ("直径1m・刻み5cm（刻み÷直径が同じ）", 1.0, 0.05)]:
        ft = float(vol_hcyl(D, D)); tr = vol_trap(D, D, L_TANK, step)
        rob.append({"variant": name, "D_m": D, "step_m": step, "step_over_D": step / D,
                    "full_true_L": ft * 1000, "full_table_L": tr * 1000, "full_diff_L": (tr - ft) * 1000,
                    "full_pct": pct(tr, ft), "quarter_h_pct": pct(vol_trap(D / 4, D, L_TANK, step), float(vol_hcyl(D / 4, D)))})
    out["robust"] = rob
    fine_full = vol_hcyl_fine(D_TANK); fine_05 = vol_hcyl_fine(0.5)
    out["fine_sum"] = {"full_fine_L": fine_full * 1000, "full_fine_pct_vs_formula": pct(fine_full, full),
                       "h0.5_fine_pct_vs_formula": pct(fine_05, float(vol_hcyl(0.5))),
                       "full_table_pct_vs_fine": pct(vol_trap(D_TANK), fine_full)}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "table_10cm.csv", rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "table_pct_by_1cm.csv", fine_curve)
    wcsv(DATA / "slice_short_10cm.csv", [{"h_from_cm": r["h_from_cm"], "h_to_cm": r["h_to_cm"],
                                          "slice_short_L": r["slice_short_L"], "slice_pct": r["slice_pct"]} for r in rows])

    # ---- 図1：高さごとの表の量のずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    fc = [r for r in fine_curve if r["h_cm"] >= 10]
    ax.plot([r["h_cm"] / 100 for r in fc], [r["table_pct"] for r in fc], color=LIGHT, lw=1.5,
            label="1cm ごとの高さ（10cm から。行の間は直線で足す）")
    ax.plot([r["h_to_cm"] / 100 for r in rows], [r["cum_pct"] for r in rows], "o", color=BLUE, ms=5, label="表の行（10cm ごと）")
    for r in rows:
        if r["h_to_cm"] in (10, 20, 50, 100, 150, 200):
            ax.annotate(f"{r['cum_pct']:.3f}%", (r["h_to_cm"] / 100, r["cum_pct"]), xytext=(6, -12),
                        textcoords="offset points", fontsize=8.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("高さ（m）"); ax.set_ylabel("表の量のずれ（本当の量に対する%）")
    ax.set_ylim(-30, 2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"台形で足した表はどの高さでも小さく、満杯で{out['main']['full_pct']:.3f}%")
    save(fig, f"a{NO}_pct_by_height.png", SRC + "。刻み10cm の台形で足した表の量と、弓形の面積の式の量。\n"
         f"0〜10cm の間は図の外（高さ1cm で{out['main']['min_table_pct_1cm_grid']:.3f}%）")

    # ---- 図2：切れごとの足りない量 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(20)
    sh = [-r["slice_short_L"] for r in rows]
    ax.bar(x, sh, color=[ORANGE if i in (0, 19) else BLUE for i in range(20)], width=0.7)
    for i in (0, 1, 18, 19):
        ax.text(i, sh[i] + 0.8, f"{sh[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x[::2]); ax.set_xticklabels([f"{r['h_from_cm']}〜{r['h_to_cm']}" for r in rows[::2]], fontsize=8.5)
    ax.set_xlabel("高さの切れ（cm）"); ax.set_ylabel("台形で足して足りない量（L）")
    ax.set_ylim(0, max(sh) * 1.15)
    ax.set_title("いちばん下といちばん上の切れで、足りない量が大きい")
    save(fig, f"a{NO}_short_by_slice.png", SRC + "。各10cm の切れで、本当の量−台形の量")

    # ---- 図3：刻みと満杯のずれ ----
    sel = [r for r in rob if r["D_m"] == 2.0]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(len(sel))
    vals = [r["full_pct"] for r in sel]
    ax.bar(xs, vals, color=[ORANGE if abs(r["step_m"] - 0.1) < 1e-9 else LIGHT for r in sel], width=0.6)
    for xi, vv in zip(xs, vals):
        ax.text(xi, vv - 0.15, f"{vv:.3f}%", ha="center", va="top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['step_m'] * 100:g}cm" for r in sel])
    ax.set_xlabel("台形の刻み"); ax.set_ylabel("満杯での表の量のずれ（%）")
    ax.set_ylim(min(vals) * 1.25, 0.5)
    ax.set_title("刻みを細かくするほど足りない量は小さいが、0にはならない")
    save(fig, f"a{NO}_by_step.png", SRC + "。満杯（高さ2m）で比べた")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
