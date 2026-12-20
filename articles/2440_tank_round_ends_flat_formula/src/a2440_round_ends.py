"""2440 両端が丸い槽を、両端が平らな円い槽の式で読むと、量を何%少なく見るのか？（容器の目盛り）

企画137の共通の場（場の種2433）の両端が丸い槽：直径2m、円い柱の部分6.0m、両端に深さ0.5m の丸い端
（断面は直径2m の円の、半分の回転だ円体）を1つずつ付ける。
読む量＝vol_hcyl(h, L=6)（円い柱の部分の長さで、両端が平らな式）。本当の量＝vol_hcyl_heads(h)。
主な量＝満杯での%ずれ（読む−本当）÷本当。高さ0.2・0.5・1.0・1.5m も並べ、5cm ごとにも数える。
確かめ：丸い端の深さ0.25m・1.0m（半球）、円い柱の部分4m・8m、端から端までの長さ7m を平らな式に入れた場合。
乱数は使わない（場面の種2440は使わない）。場の確かめ field_check は行う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, vol_heads, vol_hcyl_heads, field_check, FIELD_EXPECTED, D_TANK, L_TANK, HEAD_DEPTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2440
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。直径2m の寝かせた円い槽の両端に丸い端を付けた、式どおりの値"


def pct(a, b):
    return (a - b) / b * 100


def errs(h, L=L_TANK, c=HEAD_DEPTH, L_read=None):
    L_read = L if L_read is None else L_read
    t = float(vol_hcyl_heads(h, D_TANK, L, c)); r = float(vol_hcyl(h, D_TANK, L_read))
    return {"true_L": t * 1000, "read_L": r * 1000, "diff_L": (r - t) * 1000, "pct": pct(r, t),
            "heads_L": float(vol_heads(h, D_TANK, c)) * 1000}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    levels = [dict(h_m=h, **errs(h)) for h in (0.2, 0.5, 1.0, 1.5, 2.0)]
    hs = np.round(np.arange(0.05, 2.0001, 0.05), 2)
    sweep = []
    for h in hs:
        a = errs(h); b = errs(h, L_read=L_TANK + 2 * HEAD_DEPTH)
        sweep.append({"h_m": float(h), "true_L": a["true_L"], "flat6_pct": a["pct"], "flat7_pct": b["pct"],
                      "flat6_diff_L": a["diff_L"], "flat7_diff_L": b["diff_L"]})
    # 最も少なく見る高さ（1mm ごと）
    hm = np.round(np.arange(0.001, 2.0001, 0.001), 3)
    p6 = np.array([errs(h)["pct"] for h in hm])
    full = errs(2.0)
    out["main"] = {
        "full": full, "levels": levels,
        "heads_full_L": float(vol_heads(2.0)) * 1000, "cyl_full_L": float(vol_hcyl(2.0)) * 1000,
        "formula_heads_full_L": 4 / 3 * np.pi * 1.0 ** 2 * HEAD_DEPTH * 1000,
        "most_under_pct_1mm_grid": float(p6.min()), "most_under_at_h_m": float(hm[np.argmin(p6)]),
        "least_under_pct_1mm_grid": float(p6.max()), "least_under_at_h_m": float(hm[np.argmax(p6)]),
        "flat7_full_pct": errs(2.0, L_read=7.0)["pct"],
    }

    # ---- 確かめ ----
    rob = []
    for name, L, c, Lr in [("既定（柱6m・端0.5m）", 6.0, 0.5, 6.0), ("丸い端の深さ0.25m", 6.0, 0.25, 6.0),
                           ("丸い端の深さ1.0m（半球）", 6.0, 1.0, 6.0), ("円い柱の部分4m", 4.0, 0.5, 4.0),
                           ("円い柱の部分8m", 8.0, 0.5, 8.0), ("端から端まで7m を平らな式に入れる", 6.0, 0.5, 7.0)]:
        row = {"variant": name, "L_cyl_m": L, "head_depth_m": c, "L_read_m": Lr}
        for h in (0.2, 0.5, 1.0, 1.5, 2.0):
            row[f"pct_h{h}"] = errs(h, L, c, Lr)["pct"]
        row["full_diff_L"] = errs(2.0, L, c, Lr)["diff_L"]
        rob.append(row)
    out["robust"] = rob
    cs = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    by_c = [{"head_depth_m": float(c), "full_pct_L4": errs(2.0, 4.0, c)["pct"] + 0.0,
             "full_pct_L6": errs(2.0, 6.0, c)["pct"] + 0.0, "full_pct_L8": errs(2.0, 8.0, c)["pct"] + 0.0} for c in cs]
    out["by_head_depth_full"] = by_c

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "levels.csv", levels)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "pct_by_height_5cm.csv", sweep)
    wcsv(DATA / "full_pct_by_head_depth.csv", by_c)

    # ---- 図1：高さごとのずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = [s["h_m"] for s in sweep]
    ax.plot(x, [s["flat6_pct"] for s in sweep], "-o", color=BLUE, ms=3.5, label="円い柱の部分6m を平らな式に入れる")
    ax.plot(x, [s["flat7_pct"] for s in sweep], "-o", color=ORANGE, ms=3.5, label="端から端まで7m を平らな式に入れる（確かめ）")
    ax.axhline(0, color=INK, lw=0.8)
    for lv in levels:
        ax.annotate(f"{lv['pct']:.3f}%", (lv["h_m"], lv["pct"]), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8.5, color=BLUE)
    ax.set_xlabel("高さ（m）"); ax.set_ylabel("読む量のずれ（本当の量に対する%）")
    ax.set_ylim(-14, 15)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"平らな式（6m）では満杯で{full['pct']:.3f}%、高さでずれの割合が動く")
    save(fig, f"a{NO}_pct_by_height.png", SRC + "。円い柱の部分6m、丸い端の深さ0.5m、高さ5cm ごと")

    # ---- 図2：量の内わけ（L） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    xs = np.arange(len(levels))
    rd = [lv["read_L"] for lv in levels]; hd = [lv["heads_L"] for lv in levels]
    ax.bar(xs, rd, color=BLUE, width=0.6, label="平らな式で読む量（円い柱の部分）")
    ax.bar(xs, hd, bottom=rd, color=ORANGE, width=0.6, label="読み落とす丸い端2つ分")
    for xi, lv in zip(xs, levels):
        ax.text(xi, lv["true_L"] + 300, f"{lv['heads_L']:,.1f}L\n（{lv['pct']:.3f}%）", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"高さ{lv['h_m']:g}m" for lv in levels])
    ax.set_ylabel("量（L）"); ax.set_ylim(0, max(lv["true_L"] for lv in levels) * 1.22)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("読み落とすのは丸い端2つ分")
    save(fig, f"a{NO}_breakdown.png", SRC + "。棒の上の数字は丸い端2つ分の量と、本当の量に対するずれ")

    # ---- 図3：丸い端の深さと満杯のずれ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    cc = [b["head_depth_m"] for b in by_c]
    ax.plot(cc, [b["full_pct_L4"] for b in by_c], "-o", color=ORANGE, ms=3.5, label="円い柱の部分4m")
    ax.plot(cc, [b["full_pct_L6"] for b in by_c], "-o", color=BLUE, ms=3.5, label="6m（既定）")
    ax.plot(cc, [b["full_pct_L8"] for b in by_c], "-o", color=GREEN, ms=3.5, label="8m")
    ax.plot([HEAD_DEPTH], [full["pct"]], "o", color=INK, ms=7, zorder=5)
    ax.annotate(f"既定 {full['pct']:.3f}%", (HEAD_DEPTH, full["pct"]), xytext=(0.72, -5.5), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("丸い端の深さ（m）"); ax.set_ylabel("満杯での読む量のずれ（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("丸い端が深く、円い柱の部分が短いほど少なく見る")
    save(fig, f"a{NO}_by_head_depth.png", SRC + "。満杯（高さ2m）、丸い端の深さ0〜1m を0.05m ごと")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
