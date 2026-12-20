"""2438 槽が長さの向きに1度傾いていると、真ん中で測った高さから読む量は何%ずれ、端で測るとどれだけずれるのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（寝かせた円い槽、直径2m・長さ6m、両端が平ら）を、長さの向きに1度傾ける。
本当の量＝vol_tilt(h_mid, 1)（長さを6,000切れに分けた足し算）。読む量＝傾きを知らずに、測った深さを vol_hcyl に入れた量。
測る位置：真ん中（深さ h_mid）・低い端（h_mid＋3·tan1°）・高い端（h_mid−3·tan1°）。
主な場面は真ん中の深さ0.5m。深さ0.3・1.0・1.5・1.7m も並べ、0.1〜1.9m の10cm ごとも数える。
確かめ：傾き0.5度・2度、長さ4m・8m、足し算の切れの数（6,000と24,000）。
乱数は使わない（場面の種2438は使わない）。場の確かめ field_check は行う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, vol_tilt, depth_at, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2438
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。直径2m・長さ6m の寝かせた円い槽を長さの向きに傾けた"


def case(h_mid, deg=1.0, L=L_TANK, n=6000):
    """真ん中・低い端・高い端で測った深さから読む量と、本当の量の差"""
    vt = vol_tilt(h_mid, deg, D_TANK, L, n)
    d_lo = float(depth_at(h_mid, L / 2, deg)); d_hi = float(depth_at(h_mid, -L / 2, deg))
    r = {"h_mid_m": float(h_mid), "deg": float(deg), "L_m": float(L), "true_L": vt * 1000,
         "depth_low_end_m": d_lo, "depth_high_end_m": d_hi}
    for key, d in (("mid", h_mid), ("low_end", d_lo), ("high_end", d_hi)):
        vr = float(vol_hcyl(d, D_TANK, L))
        r[f"read_{key}_L"] = vr * 1000
        r[f"{key}_diff_L"] = (vr - vt) * 1000
        r[f"{key}_pct"] = (vr - vt) / vt * 100
    return r


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    main_rows = [case(h) for h in (0.3, 0.5, 1.0, 1.5, 1.7)]
    hs = np.round(np.arange(0.1, 1.901, 0.1), 1)
    sweep = [case(float(h)) for h in hs]
    mids = np.array([s["mid_pct"] for s in sweep])
    out["main"] = {
        "end_offset_cm": float(L_TANK / 2 * np.tan(np.radians(1.0)) * 100),
        "at_0.5m": main_rows[1], "levels": main_rows,
        "mid_maxabs_pct_0.1to1.9": float(np.max(np.abs(mids))),
        "mid_maxabs_at_h": float(hs[np.argmax(np.abs(mids))]),
        "low_end_pct_range_0.1to1.9": [float(min(s["low_end_pct"] for s in sweep)), float(max(s["low_end_pct"] for s in sweep))],
        "low_end_L_range_0.1to1.9": [float(min(s["low_end_diff_L"] for s in sweep)), float(max(s["low_end_diff_L"] for s in sweep))],
        "high_end_pct_range_0.1to1.9": [float(min(s["high_end_pct"] for s in sweep)), float(max(s["high_end_pct"] for s in sweep))],
        "mid_abs_L_max_0.1to1.9": float(max(abs(s["mid_diff_L"]) for s in sweep)),
    }

    # ---- 確かめ ----
    rob = []
    for name, deg, L, n in [("既定（1度・6m）", 1.0, 6.0, 6000), ("傾き0.5度", 0.5, 6.0, 6000), ("傾き2度", 2.0, 6.0, 6000),
                            ("長さ4m", 1.0, 4.0, 6000), ("長さ8m", 1.0, 8.0, 6000), ("切れ24,000（1度・6m）", 1.0, 6.0, 24000)]:
        r = case(0.5, deg, L, n)
        rob.append({"variant": name, "deg": deg, "L_m": L, "n_slices": n, "h_mid_m": 0.5,
                    "end_offset_cm": float(L / 2 * np.tan(np.radians(deg)) * 100), "true_L": r["true_L"],
                    "mid_pct": r["mid_pct"], "low_end_pct": r["low_end_pct"], "high_end_pct": r["high_end_pct"],
                    "mid_diff_L": r["mid_diff_L"], "low_end_diff_L": r["low_end_diff_L"]})
    out["robust"] = rob
    out["slices_24000_minus_6000_true_L"] = rob[-1]["true_L"] - rob[0]["true_L"]
    degs = np.round(np.arange(0.0, 2.001, 0.25), 2)
    by_deg = []
    for dg in degs:
        r = case(0.5, float(dg))
        by_deg.append({"deg": float(dg), "mid_pct": r["mid_pct"] + 0.0, "low_end_pct": r["low_end_pct"] + 0.0,
                       "high_end_pct": r["high_end_pct"] + 0.0})
    out["by_deg_h0.5"] = by_deg

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "levels.csv", main_rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "sweep_h_mid.csv", [{"h_mid_m": s["h_mid_m"], "true_L": s["true_L"], "mid_pct": s["mid_pct"],
                                     "low_end_pct": s["low_end_pct"], "high_end_pct": s["high_end_pct"]} for s in sweep])
    wcsv(DATA / "by_deg_h0.5.csv", by_deg)

    # ---- 図1：深さ0.5m で、測る位置ごとのずれ ----
    m = main_rows[1]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    lab = [f"高い端\n（深さ{m['depth_high_end_m'] * 100:.1f}cm）", f"真ん中\n（深さ{m['h_mid_m'] * 100:.0f}cm）",
           f"低い端\n（深さ{m['depth_low_end_m'] * 100:.1f}cm）"]
    vals = [m["high_end_pct"], m["mid_pct"], m["low_end_pct"]]
    ax.bar([0, 1, 2], vals, color=[ORANGE, GRAY, BLUE], width=0.55)
    for i, vv in enumerate(vals):
        ax.text(i, vv + (0.6 if vv >= 0 else -0.6), f"{vv:+.3f}%", ha="center", va="bottom" if vv >= 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(-19, 19); ax.set_ylabel("読む量のずれ（本当の量に対する%）")
    ax.set_title("1度傾いた槽、真ん中の深さ0.5m：測る位置でずれが変わる")
    save(fig, f"a{NO}_dip_position.png", SRC + "（1度）。読む量は傾きを知らずに平らな槽の式に深さを入れた量")

    # ---- 図2：真ん中の深さごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = [s["h_mid_m"] for s in sweep]
    ax.plot(x, [s["low_end_pct"] for s in sweep], "-o", color=BLUE, ms=3.5, label="低い端で測る")
    ax.plot(x, [s["mid_pct"] for s in sweep], "-o", color=INK, ms=3.5, label="真ん中で測る")
    ax.plot(x, [s["high_end_pct"] for s in sweep], "-o", color=ORANGE, ms=3.5, label="高い端で測る")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("真ん中で測った深さ（m）"); ax.set_ylabel("読む量のずれ（本当の量に対する%）")
    ax.set_xticks(np.arange(0.1, 1.95, 0.2))
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("真ん中で測れば、どの深さでもずれは小さい（1度）")
    save(fig, f"a{NO}_by_depth.png", SRC + "（1度）。真ん中の深さ0.1〜1.9m を10cm ごと")

    # ---- 図3：傾きの大きさ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    dd = [b["deg"] for b in by_deg]
    ax.plot(dd, [b["low_end_pct"] for b in by_deg], "-o", color=BLUE, ms=4, label="低い端で測る")
    ax.plot(dd, [b["mid_pct"] for b in by_deg], "-o", color=INK, ms=4, label="真ん中で測る")
    ax.plot(dd, [b["high_end_pct"] for b in by_deg], "-o", color=ORANGE, ms=4, label="高い端で測る")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("長さの向きの傾き（度）"); ax.set_ylabel("読む量のずれ（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("真ん中の深さ0.5m：端で測るずれは傾きとともに広がる")
    save(fig, f"a{NO}_by_tilt.png", SRC + "。真ん中の深さ0.5m、傾き0〜2度を0.25度ごと")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
