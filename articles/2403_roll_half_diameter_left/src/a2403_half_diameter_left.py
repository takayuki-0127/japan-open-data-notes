"""2403 使いかけで外の直径が300mmから150mmに半分になった巻きには、はじめの長さの何%が残っているのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%、巻きごとのばらつき z_std）を
外から1巻きずつほどき、外の直径が150mm 以下になったとき（remaining_at(S, 150)）の残り÷はじめの本当の長さを数える。
比べる式：(150²−76²)/(300²−76²)。
場面の乱数（場面の種2403）は、確かめの芯50mm の巻きだけに使う：芯50mm は1,226巻きになり、決まった巻きの
巻きごとの乱数 z_std（1,200個）では足りないので、z_std の後ろに rng(2403).standard_normal(200) をつないで使う
（1〜1,200巻き目は決まった巻きと同じ乱数）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, std_roll, remaining_at, read_mm, est_len, field_check, round_half_up, FIELD_EXPECTED,
                    STD_CORE, STD_OUTER, STD_T, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2403
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画134の共通の場（乱数 seed 2397）"


def left(roll, d_now, core):
    """1巻きずつほどいた残りの割合と式の割合（%）"""
    rem = remaining_at(roll, d_now)
    return {"d_now_mm": d_now, "rem_m": float(rem / 1000), "sim_pct": float(100 * rem / roll["L"]),
            "formula_pct": float(100 * max(d_now ** 2 - core ** 2, 0) / (STD_OUTER ** 2 - core ** 2)),
            "formula_trueD_pct": float(100 * max(d_now ** 2 - core ** 2, 0) / (roll["D"] ** 2 - core ** 2)),
            "diameter_ratio_pct": float(100 * d_now / STD_OUTER),
            "nocore_pct": float(100 * (d_now / STD_OUTER) ** 2)}


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    S = std_roll(f)
    z_ext = np.concatenate([f["z_std"], np.random.default_rng(NO).standard_normal(200)])

    m = left(S, 150.0, STD_CORE)
    N = S["N"]
    keep = 2 * S["r"][:N] <= 150.0
    main_res = {
        "N": int(N), "N_left": int(keep.sum()), "D_true_mm": float(S["D"]), "true_m": float(S["L"] / 1000),
        **m,
        "D_left_true_mm": float(2 * S["r"][:N][keep][-1]),
        "est_ratio_pct": float(100 * est_len(150.0, STD_CORE, STD_T) / est_len(read_mm(S["D"]), STD_CORE, STD_T)),
        "sim_minus_formula_pt": m["sim_pct"] - m["formula_pct"],
        "sim_minus_formula_trueD_pt": m["sim_pct"] - m["formula_trueD_pct"],
        "used_pct": 100 - m["sim_pct"],
    }

    robust = []
    settings = [("芯76mm（主な置き方）", S, STD_CORE, 0.02), ("芯50mm", std_roll(f, core=50.0, z=z_ext), 50.0, 0.02),
                ("芯100mm", std_roll(f, core=100.0), 100.0, 0.02), ("芯76mm・すき間0", std_roll(f, air=0.0), STD_CORE, 0.0)]
    for name, roll, core, air in settings:
        for frac_name, d_now in [("2/3（200mm）", 200.0), ("1/2（150mm）", 150.0), ("1/3（100mm）", 100.0)]:
            r = left(roll, d_now, core)
            robust.append({"case": name, "core_mm": core, "air": air, "N": int(roll["N"]), "at": frac_name, **r})

    curve = []
    for d in range(300, 75, -1):
        r = left(S, float(d), STD_CORE)
        curve.append({"d_now_mm": d, "sim_pct": r["sim_pct"], "formula_pct": r["formula_pct"],
                      "diameter_ratio_pct": r["diameter_ratio_pct"], "nocore_pct": r["nocore_pct"]})

    out = {"field_check": fc, "main": main_res, "robust": robust}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        keys = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as fo:
            w = csv.writer(fo, lineterminator="\n")
            w.writerow(keys)
            for r in rows:
                w.writerow([repr(r[k]) if isinstance(r[k], float) else r[k] for k in keys])

    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "left_by_diameter.csv", curve)

    # ---------- 図 ----------
    d = [c["d_now_mm"] for c in curve]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(d, [c["diameter_ratio_pct"] for c in curve], ":", color=GRAY, lw=1.6, label="直径の比（いまの直径÷300）")
    ax.plot(d, [c["nocore_pct"] for c in curve], "--", color=GRAY, lw=1.2, label="芯がないときの式（直径の比の2乗）")
    ax.plot(d, [c["sim_pct"] for c in curve], color=ORANGE, lw=2.2, label="1巻きずつほどいて数えた残り")
    ax.plot(d, [c["formula_pct"] for c in curve], "--", color=INK, lw=1.0, label="式（D²−76²）÷（300²−76²）")
    ax.axvline(150, color=BLUE, lw=0.8)
    ax.annotate(f"150mm：{round_half_up(m['sim_pct'], 3):.3f}%", (150, m["sim_pct"]), xytext=(145, 29),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(305, 70)
    ax.set_ylim(0, 102)
    ax.set_xlabel("いまの外の直径（mm。左がはじめの300mm）")
    ax.set_ylabel("はじめの長さに対する残り（%）")
    ax.set_title("図1　外の直径が減るにつれて残る長さ（芯76mm）")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    save(fig, f"a{NO}_left_by_diameter.png", SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = ["直径の比\n（150÷300）", "芯がないときの式\n（直径の比の2乗）", "芯を引いた式", "1巻きずつ\nほどいて数えた"]
    vals = [m["diameter_ratio_pct"], m["nocore_pct"], m["formula_pct"], m["sim_pct"]]
    cols = [GRAY, GRAY, INK, ORANGE]
    x = np.arange(4)
    ax.bar(x, vals, color=cols, width=0.6)
    for xx, v in zip(x, vals):
        ax.text(xx, v + 1.2, f"{round_half_up(v, 3):.3f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 58)
    ax.set_ylabel("はじめの長さに対する残り（%）")
    ax.set_title("図2　外の直径が150mm のときの残り（芯76mm・外300mm）")
    save(fig, f"a{NO}_at_150.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = [s[0] for s in settings]
    ats = ["2/3（200mm）", "1/2（150mm）", "1/3（100mm）"]
    colors = [LIGHT, ORANGE, GREEN]
    w = 0.26
    for j, at in enumerate(ats):
        vals = [next(r["sim_pct"] for r in robust if r["case"] == n and r["at"] == at) for n in names]
        fv = [next(r["formula_pct"] for r in robust if r["case"] == n and r["at"] == at) for n in names]
        xs = np.arange(len(names)) + (j - 1) * w
        ax.bar(xs, vals, width=w, color=colors[j], label=f"外の直径が{at}")
        ax.scatter(xs, fv, marker="_", s=160, color=INK, zorder=3)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.8, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=7.5)
    ax.scatter([], [], marker="_", s=160, color=INK, label="式の値")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 62)
    ax.set_ylabel("はじめの長さに対する残り（%）")
    ax.set_title("図3　芯の太さ・すき間・減り方を変えた確かめ")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    save(fig, f"a{NO}_checks.png", SRC + "、芯50mm の1,201巻き目からは seed 2403")

    print(json.dumps({"all_equal": fc["all_equal"], "sim_pct": m["sim_pct"], "run_sec": round(time.time() - t0, 2)}))


if __name__ == "__main__":
    main()
