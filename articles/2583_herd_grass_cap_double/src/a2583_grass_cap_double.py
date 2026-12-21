"""2583 草の上限を2倍にすると、食べられる側の山は高くなるのに、谷で両方がいなくなる割合はなぜ何%上がるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）の草の上限4,000 を8,000 にする。1匹ずつは種2583 で1,000回。
両方がいなくなる割合（1,000日目までに食べられる側も食べる側も0になった回の割合）を共通の場と比べる。
山の高さ：式の山の平均と、1匹ずつの回ごとのいちばん多い日の平均。
「なぜ」を確かめるため、最初の波（食べられる側の最初の山 → 食べる側の山 → 食べられる側の最初の谷）を並べる。
確かめ：草の上限3,000・6,000（種2583）、同じ種2583 で上限4,000、いなくなった順、式の1本。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2583
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場"
FIRST_PEAK_END = 100      # 最初の山：0〜100日目でいちばん多い日
FIRST_TROUGH_END = 250    # 最初の谷：最初の山の日〜250日目でいちばん少ない値


def first_wave(N, P):
    """回ごとの最初の波：食べられる側の最初の山（0〜100日目の最大）、食べる側の山（同じく0〜250日目の最大）、
    食べられる側の最初の谷（最初の山の日〜250日目の最小）"""
    pkd = np.argmax(N[:FIRST_PEAK_END + 1], axis=0)
    pk = N[:FIRST_PEAK_END + 1].max(axis=0)
    ppk = P[:FIRST_TROUGH_END + 1].max(axis=0)
    tr = np.array([N[d:FIRST_TROUGH_END + 1, j].min() for j, d in enumerate(pkd)])
    return pk, ppk, tr


def summarize(s, label, seed, g_cap):
    N, P = s["N"], s["P"]
    gN, gP = gone_day(N), gone_day(P)
    both = (gN >= 0) & (gP >= 0)
    pk, ppk, tr = first_wave(N, P)
    return {
        "label": label, "seed": seed, "g_cap": g_cap,
        "gone_both_pct": float(100 * both.mean()), "gone_N_pct": float(100 * (gN >= 0).mean()),
        "gone_P_pct": float(100 * (gP >= 0).mean()),
        "both_N_first_runs": int((both & (gN < gP)).sum()), "both_P_first_runs": int((both & (gP < gN)).sum()),
        "both_same_day_runs": int((both & (gN == gP)).sum()),
        "gone_N_by250_pct": float(100 * ((gN >= 0) & (gN <= FIRST_TROUGH_END)).mean()),
        "gone_N_mean_day": float(gN[gN >= 0].mean()) if (gN >= 0).any() else float("nan"),
        "gone_P_mean_day": float(gP[gP >= 0].mean()) if (gP >= 0).any() else float("nan"),
        "max_N_mean": float(N.max(axis=0).mean()),
        "first_peak_N_mean": float(pk.mean()), "peak_P_mean": float(ppk.mean()),
        "first_trough_N_median": float(np.median(tr)), "first_trough_N_mean": float(tr.mean()),
        "first_trough_zero_pct": float(100 * (tr == 0).mean()),
        "mean_N_all": float(N[1:].mean()), "mean_P_all": float(P[1:].mean()),
    }


def det_summary(g_cap):
    d = simulate(det=True, g_cap=g_cap)
    N, P = d["N"][:, 0], d["P"][:, 0]
    w = wave(N)
    pkd = int(np.argmax(N[:FIRST_PEAK_END + 1]))
    return d, {
        "g_cap": g_cap, "peak_mean": w["peak_mean"], "n_peaks": w["n_peaks"], "period": w["period"], "ratio": w["ratio"],
        "first_peak_N": float(N[:FIRST_PEAK_END + 1].max()), "first_peak_day": pkd,
        "peak_P": float(P[:FIRST_TROUGH_END + 1].max()), "peak_P_day": int(np.argmax(P[:FIRST_TROUGH_END + 1])),
        "first_trough_N": float(N[pkd:FIRST_TROUGH_END + 1].min()),
        "first_trough_N_before_zero": float(N[pkd:FIRST_TROUGH_END + 1][N[pkd:FIRST_TROUGH_END + 1] > 0].min()),
        "gone_N_day": gone_day(N), "gone_P_day": gone_day(P),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    plan = [("草の上限3,000", NO, 3000.0), ("共通の場（草の上限4,000）", FIELD_SEED, 4000.0),
            ("草の上限4,000（同じ種2583）", NO, 4000.0), ("草の上限6,000", NO, 6000.0), ("草の上限8,000（2倍）", NO, 8000.0)]
    rows = []
    for label, seed, gc in plan:
        s = simulate(seed=seed, g_cap=gc)
        rows.append(summarize(s, label, seed, gc))
        del s
        print(label, round(time.time() - t0, 1))
    base, dbl = rows[1], rows[4]
    out["main"] = {"base": base, "double": dbl,
                   "rise_both_points": dbl["gone_both_pct"] - base["gone_both_pct"],
                   "rise_both_times": dbl["gone_both_pct"] / base["gone_both_pct"],
                   "rise_both_points_same_seed": dbl["gone_both_pct"] - rows[2]["gone_both_pct"]}
    out["by_g_cap"] = rows

    dets, dsum = {}, []
    for gc in (3000.0, 4000.0, 6000.0, 8000.0):
        d, sm = det_summary(gc)
        dets[gc] = d; dsum.append(sm)
    out["det"] = dsum
    print("calc", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows_:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_g_cap.csv", rows)
    wcsv(RES / "det_by_g_cap.csv", dsum)
    wcsv(DATA / "det_paths_0_300.csv", [{"day": t, "N_cap4000": float(dets[4000.0]["N"][t, 0]), "P_cap4000": float(dets[4000.0]["P"][t, 0]),
                                         "N_cap8000": float(dets[8000.0]["N"][t, 0]), "P_cap8000": float(dets[8000.0]["P"][t, 0])}
                                        for t in range(301)])

    # ---- 図1：両方がいなくなる割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sel = [0, 1, 3, 4]
    lab = ["3,000", "4,000\n（共通の場）", "6,000", "8,000\n（2倍）"]
    v = [rows[i]["gone_both_pct"] for i in sel]
    ax.bar(np.arange(4), v, color=[LIGHT, GRAY, LIGHT, BLUE], width=0.58)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{vv:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(lab)
    ax.set_ylim(0, 110); ax.set_ylabel("1,000日目までに両方がいなくなった割合（%）")
    ax.set_xlabel("草の上限")
    ax.set_title(f"草の上限2倍で {base['gone_both_pct']:.1f}% → {dbl['gone_both_pct']:.1f}%（{out['main']['rise_both_points']:.1f}ポイント上がる）")
    save(fig, f"a{NO}_both_gone.png", SRC + "。1匹ずつ1,000回。4,000 は seed 2577、ほかは seed 2583", y=-0.04)

    # ---- 図2：式の1本の最初の波 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True)
    days = np.arange(301)
    for gc, c, lab_ in [(4000.0, GRAY, "草の上限4,000"), (8000.0, BLUE, "草の上限8,000")]:
        n = dets[gc]["N"][:301, 0].copy(); n[n <= 0] = np.nan
        axes[0].plot(days, n, color=c, lw=2, label=lab_)
        axes[1].plot(days, dets[gc]["P"][:301, 0], color=c if gc == 4000.0 else ORANGE, lw=2, label=lab_)
    axes[0].set_yscale("log"); axes[0].set_ylim(0.8, 3000)
    axes[0].axhline(1, color=INK, lw=0.8, ls=":")
    d8 = dsum[3]
    axes[0].annotate(f"{d8['gone_N_day']}日目に1未満→いなくなる", (d8["gone_N_day"], 1), xytext=(100, 3.0), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=INK))
    axes[0].set_ylabel("食べられる側（匹、対数）"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_ylabel("食べる側（匹）"); axes[1].set_ylim(0, None); axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_xlabel("日目"); axes[1].set_xlim(0, 300)
    axes[0].set_title("式の1本：山が高いほど食べる側が大きく増え、谷が深くなる", fontsize=12)
    save(fig, f"a{NO}_det_first_wave.png", SRC + "。式の1本（乱数を使わない）。点線は1匹")

    # ---- 図3：1匹ずつの最初の波を草の上限ごとに ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    xs = np.arange(4)
    cols = [LIGHT, GRAY, LIGHT, BLUE]
    for ax, key, tt, fmt in [(axes[0], "first_peak_N_mean", "食べられる側の最初の山\n（回ごと、平均）", "{:,.0f}"),
                             (axes[1], "peak_P_mean", "食べる側の山\n（0〜250日目、平均）", "{:.0f}"),
                             (axes[2], "first_trough_zero_pct", "最初の谷で食べられる側が\n0になった回（%）", "{:.1f}%")]:
        vv = [rows[i][key] for i in sel]
        ax.bar(xs, vv, color=cols, width=0.62)
        for i, z in enumerate(vv):
            ax.text(i, z * 1.02 + (0.5 if key.endswith("pct") else 0), fmt.format(z), ha="center", fontsize=8.5)
        ax.set_xticks(xs); ax.set_xticklabels(["3,000", "4,000", "6,000", "8,000"], fontsize=9)
        ax.set_ylim(0, max(vv) * 1.18 + (2 if key.endswith("pct") else 0)); ax.set_title(tt, fontsize=10.5)
        ax.set_xlabel("草の上限", fontsize=9)
    fig.suptitle("1匹ずつ1,000回：山が高いほど食べる側の山も高く、最初の谷で0になる回が増える", y=1.03, fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_first_wave_by_cap.png", SRC + "。1匹ずつ1,000回。4,000 は seed 2577、ほかは seed 2583", y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
