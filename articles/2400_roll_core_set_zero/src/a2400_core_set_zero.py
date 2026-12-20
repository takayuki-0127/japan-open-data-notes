"""2400 芯の直径を入れずに0と置くと、芯76mm・外300mmの巻きの長さを何%多く見るのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%）。
多く見る割合＝見込み(芯0)÷見込み(芯76)−1（見込み＝輪の面積÷厚さ、外は読み300mm）。式は d²/(D²−d²)。
確かめに、使いかけ（外150mm）、共通の場の1,000巻、芯の直径を5mm 違えて読んだ場合。場面の乱数は使わない（場面の種2400は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_rolls, std_roll, remaining_at, read_mm, est_len, field_check, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_T, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2400）。企画134の共通の場（乱数 seed 2397）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
        for x in rows:
            fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = std_roll(f)
    W = field_rolls(f)

    # ---- 主な比べ：決まった巻き ----
    Dr = float(read_mm(S["D"]))
    e76 = float(est_len(Dr, STD_CORE, STD_T)); e0 = float(est_len(Dr, 0.0, STD_T))
    L = float(S["L"])
    out["main"] = {"D": float(S["D"]), "D_read": Dr, "true_m": L / 1000, "est_core76_m": e76 / 1000, "est_core0_m": e0 / 1000,
                   "extra_m": (e0 - e76) / 1000, "over_pct": 100 * (e0 / e76 - 1),
                   "formula_pct": 100 * STD_CORE ** 2 / (Dr ** 2 - STD_CORE ** 2),
                   "core_area_share_pct": 100 * STD_CORE ** 2 / Dr ** 2,
                   "est_core76_vs_true_pct": 100 * (e76 / L - 1), "est_core0_vs_true_pct": 100 * (e0 / L - 1)}

    # ---- 使いかけ（外150mm） ----
    rem = float(remaining_at(S, 150.0))
    a76 = float(est_len(150.0, STD_CORE, STD_T)); a0 = float(est_len(150.0, 0.0, STD_T))
    out["used150"] = {"remaining_true_m": rem / 1000, "est_core76_m": a76 / 1000, "est_core0_m": a0 / 1000,
                      "extra_m": (a0 - a76) / 1000, "over_pct": 100 * (a0 / a76 - 1),
                      "formula_pct": 100 * STD_CORE ** 2 / (150.0 ** 2 - STD_CORE ** 2),
                      "est_core0_vs_true_pct": 100 * (a0 / rem - 1)}

    # ---- 確かめ：芯の直径を5mm 違えて読む（71mm・81mm）、外300mm と150mm ----
    rob = []
    for D in (300.0, 150.0):
        base = float(est_len(D, STD_CORE, STD_T))
        for c in (0.0, 71.0, 81.0):
            e = float(est_len(D, c, STD_T))
            rob.append({"D_read_mm": D, "core_used_mm": c, "est_m": e / 1000, "vs_core76_pct": 100 * (e / base - 1)})
    out["robust"] = rob

    # ---- 共通の場の1,000巻 ----
    Drf = read_mm(W["D"])
    fc = 100 * (est_len(Drf, 0.0, f["t"]) / est_len(Drf, f["core"], f["t"]) - 1)
    fc_true = 100 * (W["D"] ** 2 / (W["D"] ** 2 - f["core"] ** 2) - 1)
    jm = int(np.argmax(fc))
    out["field"] = {"over_pct": summ(fc), "over_pct_trueD": summ(fc_true),
                    "max_abs_diff_read_vs_trueD_pt": float(np.abs(fc - fc_true).max()),
                    "n_over_10pct": int((fc > 10).sum()), "n_over_50pct": int((fc > 50).sum()), "n_over_100pct": int((fc > 100).sum()),
                    "argmax_roll": f"R{jm + 1:04d}", "argmax_core_mm": float(f["core"][jm]), "argmax_D_read_mm": float(Drf[jm]),
                    "sum_est_core_m": float(est_len(Drf, f["core"], f["t"]).sum() / 1000),
                    "sum_est_core0_m": float(est_len(Drf, 0.0, f["t"]).sum() / 1000)}
    out["field"]["sum_over_pct"] = 100 * (out["field"]["sum_est_core0_m"] / out["field"]["sum_est_core_m"] - 1)

    with open(RES / "a2400_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "rolls_core0.csv", "w", encoding="utf-8") as fh:
        fh.write("roll,core_mm,D_read_mm,t_mm,est_core_m,est_core0_m,over_pct\n")
        for j in range(len(fc)):
            fh.write(f"R{j + 1:04d},{int(f['core'][j])},{int(Drf[j])},{f['t'][j]:.6f},{est_len(Drf[j], f['core'][j], f['t'][j]) / 1000:.6f},"
                     f"{est_len(Drf[j], 0.0, f['t'][j]) / 1000:.6f},{fc[j]:.6f}\n")
    Ds = np.arange(90, 601, 2).astype(float)
    with open(DATA / "core76_by_D.csv", "w", encoding="utf-8") as fh:
        fh.write("D_mm,over_pct\n")
        for D in Ds:
            fh.write(f"{int(D)},{100 * STD_CORE ** 2 / (D ** 2 - STD_CORE ** 2):.6f}\n")

    # ---- 図1：芯76mm で外の直径を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    yy = 100 * STD_CORE ** 2 / (Ds ** 2 - STD_CORE ** 2)
    ax.plot(Ds, yy, color=BLUE, lw=1.6)
    ax.set_yscale("log")
    tk = [1, 2, 5, 10, 20, 50, 100, 200]
    ax.set_yticks(tk); ax.set_yticklabels([f"{v:g}" for v in tk]); ax.minorticks_off()
    for D, v in [(300.0, out["main"]["over_pct"]), (150.0, out["used150"]["over_pct"])]:
        ax.plot([D], [v], "o", color=ORANGE, ms=8, mec=INK, mew=0.6)
        ax.text(D + 10, v * 1.12, f"外{int(D)}mm：+{v:.3f}%", fontsize=9.5)
    ax.set_xlabel("外の直径の読み（mm）"); ax.set_ylabel("芯を0と置いたときの多さ（%、対数目盛り）")
    ax.set_title("芯76mm：外の直径が芯に近いほど、芯を忘れた分が大きい")
    save(fig, "a2400_core76_by_D.png", SRC + "。割合は厚さによらない")

    # ---- 図2：共通の場の1,000巻の分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    bins = np.logspace(np.log10(fc.min() * 0.9), np.log10(fc.max() * 1.1), 40)
    ax.hist(fc, bins=bins, color=LIGHT, edgecolor=BLUE, lw=0.5)
    ax.set_xscale("log")
    tk = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    ax.set_xticks(tk); ax.set_xticklabels([f"{v:g}" for v in tk]); ax.minorticks_off()
    ytop = ax.get_ylim()[1] * 1.25
    ax.set_ylim(0, ytop)
    for key, lab, col, ls in [("q50", "中央値", ORANGE, "-"), ("q90", "90%点", GRAY, "--"), ("mean", "平均", GREEN, ":")]:
        v = out["field"]["over_pct"][key]
        ax.axvline(v, color=col, lw=1.1, ls=ls)
        ax.text(v * 1.06, ytop * 0.98, f"{lab}\n+{v:.3f}%", fontsize=8, va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xlabel("芯を0と置いたときの多さ（%、対数目盛り）"); ax.set_ylabel("巻き物の数")
    ax.set_title("共通の場の1,000巻：芯に近い細い巻きほど大きく多く見る")
    save(fig, "a2400_field_hist.png", SRC)

    # ---- 図3：芯を0・71・81mm と読んだときの見込みの違い ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(3); w = 0.36
    v300 = [r["vs_core76_pct"] for r in rob if r["D_read_mm"] == 300.0]
    v150 = [r["vs_core76_pct"] for r in rob if r["D_read_mm"] == 150.0]
    ax.bar(x - w / 2, v300, w, color=BLUE, label="外300mm")
    ax.bar(x + w / 2, v150, w, color=ORANGE, label="外150mm（使いかけ）")
    for i in range(3):
        for xx, v in [(x[i] - w / 2, v300[i]), (x[i] + w / 2, v150[i])]:
            ax.text(xx, v + (0.8 if v >= 0 else -0.8), f"{v:+.3f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(["芯を0と置く", "芯を71mm と読む\n（5mm 細く）", "芯を81mm と読む\n（5mm 太く）"])
    ax.set_ylim(-12, 40); ax.set_ylabel("芯76mm で出した見込みとの違い（%）")
    ax.set_title("芯の入れ方で見込みはどれだけ動くか（芯76mm・厚さ0.1mm）")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2400_core_misread.png", SRC)

    print("sec", round(time.time() - t0, 2), "all_equal", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
