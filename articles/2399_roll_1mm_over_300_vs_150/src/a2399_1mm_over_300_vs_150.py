"""2399 外の直径を1mm大きく読むと、外の直径300mmの巻きと150mmの巻きとで、長さは何%ずつ多く出るのか？（巻いた長さ）

企画134の共通の場（場の種2397）。芯76mm・厚さ0.1mm で、外300mm（決まった巻き）と150mm（決まった巻きを使いかけにした所）。
多く出る割合＝見込み(D＋1)÷見込み(D)−1（見込み＝輪の面積÷厚さ）。式は (2D＋1)/(D²−d²)。
確かめに、芯0・50・100mm、1mm 小さく読んだ場合、共通の場の1,000巻。場面の乱数は使わない（場面の種2399は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_rolls, std_roll, remaining_at, read_mm, est_len, field_check, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_T, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2399）。企画134の共通の場（乱数 seed 2397）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def over(D, core, dD=1.0, t=STD_T):
    return 100 * (est_len(D + dD, core, t) / est_len(D, core, t) - 1)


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

    # ---- 使いかけ150mm の所（決まった巻きを外からほどき、外の直径が150mm 以下になった所） ----
    N = S["N"]; r = S["r"][:N]
    keep = 2 * r <= 150.0
    D150 = float(2 * r[keep].max())
    used = {"D_true_mm": D150, "D_read_mm": float(read_mm(D150)), "remaining_m": float(remaining_at(S, 150.0)) / 1000,
            "turns_left": int(keep.sum())}

    # ---- 主な比べ ----
    o300 = float(over(300.0, STD_CORE)); o150 = float(over(150.0, STD_CORE))
    f300 = 100 * (2 * 300 + 1) / (300 ** 2 - STD_CORE ** 2); f150 = 100 * (2 * 150 + 1) / (150 ** 2 - STD_CORE ** 2)
    n300 = float(over(300.0, 0.0)); n150 = float(over(150.0, 0.0))
    out["main"] = {"core_mm": STD_CORE, "t_mm": STD_T,
                   "est300_m": float(est_len(300.0, STD_CORE, STD_T)) / 1000, "est301_m": float(est_len(301.0, STD_CORE, STD_T)) / 1000,
                   "est150_m": float(est_len(150.0, STD_CORE, STD_T)) / 1000, "est151_m": float(est_len(151.0, STD_CORE, STD_T)) / 1000,
                   "over300_pct": o300, "over150_pct": o150, "ratio_150_over_300": o150 / o300,
                   "formula300_pct": f300, "formula150_pct": f150,
                   "nocore300_pct": n300, "nocore150_pct": n150, "nocore_ratio": n150 / n300,
                   "diameter_ratio": 300.0 / 150.0,
                   "std_D_true_mm": float(S["D"]), "std_D_read_mm": float(read_mm(S["D"])), "used_at_150": used}

    # ---- 確かめ：芯の直径、1mm 小さく読む ----
    rob = []
    for c in (0.0, 50.0, 76.0, 100.0):
        a, b = float(over(300.0, c)), float(over(150.0, c))
        am, bm = float(over(300.0, c, -1.0)), float(over(150.0, c, -1.0))
        rob.append({"core_mm": c, "over300_pct": a, "over150_pct": b, "ratio": b / a,
                    "under300_pct": am, "under150_pct": bm, "ratio_under": bm / am})
    out["robust"] = rob

    # ---- 確かめ：共通の場の1,000巻（読みを1mm 大きく・小さく） ----
    Dr = read_mm(W["D"])
    fo = over(Dr, f["core"], 1.0, f["t"]); fu = over(Dr, f["core"], -1.0, f["t"])
    ffo = 100 * (2 * Dr + 1) / (Dr ** 2 - f["core"] ** 2)
    out["field"] = {"over_pct": summ(fo), "under_pct": summ(fu), "formula_max_abs_diff_pt": float(np.abs(fo - ffo).max()),
                    "argmax_roll": f"R{int(np.argmax(fo)) + 1:04d}", "argmax_core_mm": float(f["core"][np.argmax(fo)]),
                    "argmax_D_read_mm": float(Dr[np.argmax(fo)]),
                    "argmin_roll": f"R{int(np.argmin(fo)) + 1:04d}", "argmin_core_mm": float(f["core"][np.argmin(fo)]),
                    "argmin_D_read_mm": float(Dr[np.argmin(fo)]),
                    "n_over_1pct": int((fo > 1).sum())}

    with open(RES / "a2399_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "rolls_over_1mm.csv", "w", encoding="utf-8") as fh:
        fh.write("roll,core_mm,D_read_mm,over_pct,under_pct\n")
        for j in range(len(fo)):
            fh.write(f"R{j + 1:04d},{int(f['core'][j])},{int(Dr[j])},{fo[j]:.6f},{fu[j]:.6f}\n")
    Ds = np.arange(110, 601, 5).astype(float)
    with open(DATA / "over_by_D_core.csv", "w", encoding="utf-8") as fh:
        fh.write("D_mm,core0_pct,core50_pct,core76_pct,core100_pct\n")
        for D in Ds:
            fh.write(f"{int(D)}," + ",".join(f"{float(over(D, c)):.6f}" for c in (0.0, 50.0, 76.0, 100.0)) + "\n")

    # ---- 図1：外の直径と多く出る割合（芯ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for c, col, ls in [(0.0, GRAY, "--"), (50.0, GREEN, "-"), (76.0, BLUE, "-"), (100.0, ORANGE, "-")]:
        ax.plot(Ds, [float(over(D, c)) for D in Ds], ls, color=col, lw=1.4, label=f"芯{int(c)}mm" if c else "芯なし（0mm）")
    for D, v in [(300.0, o300), (150.0, o150)]:
        ax.plot([D], [v], "o", color=BLUE, ms=7, mec=INK, mew=0.6)
        ax.text(D + 8, v + 0.08, f"外{int(D)}mm：+{v:.3f}%", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    ax.set_xlabel("外の直径の読み（mm）"); ax.set_ylabel("1mm 大きく読んだときの見込みの増え（%）")
    ax.set_ylim(0, 3.2); ax.set_xlim(100, 610)
    ax.set_title("1mm の読み違いは、細い巻きほど大きな割合で効く")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a2399_over_by_D.png", SRC + "。厚さ0.1mm（割合は厚さによらない）")

    # ---- 図2：300mm と150mm、芯なしと芯76mm ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(2); w = 0.36
    v_n = [n300, n150]; v_c = [o300, o150]
    ax.bar(x - w / 2, v_n, w, color=GRAY, label="芯なし（0mm）")
    ax.bar(x + w / 2, v_c, w, color=BLUE, label="芯76mm")
    for i in range(2):
        ax.text(x[i] - w / 2, v_n[i] + 0.03, f"+{v_n[i]:.3f}%", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, v_c[i] + 0.03, f"+{v_c[i]:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["外の直径300mm", "外の直径150mm"])
    ax.set_ylim(0, 2.1); ax.set_ylabel("1mm 大きく読んだときの見込みの増え（%）")
    ax.set_title(f"150mm は300mm の{n150 / n300:.3f}倍（芯なし）、{o150 / o300:.3f}倍（芯76mm）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2399_300_vs_150.png", SRC)

    # ---- 図3：共通の場の1,000巻 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    sc = ax.scatter(Dr, fo, c=f["core"], cmap="viridis", s=8, alpha=0.8)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("芯の直径（mm）")
    ax.set_yscale("log")
    tky = [0.3, 0.5, 1, 2, 5]
    ax.set_yticks(tky); ax.set_yticklabels([f"{v:g}" for v in tky]); ax.minorticks_off()
    ax.plot([300, 150], [o300, o150], "*", color=ORANGE, ms=13, mec=INK, mew=0.6, label="芯76mm の300mm・150mm")
    ax.set_xlabel("外の直径の読み（mm）"); ax.set_ylabel("1mm 大きく読んだときの増え（%、対数目盛り）")
    ax.set_title(f"共通の場の1,000巻（平均 +{out['field']['over_pct']['mean']:.3f}%）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a2399_field_scatter.png", SRC)

    print("sec", round(time.time() - t0, 2), "all_equal", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
