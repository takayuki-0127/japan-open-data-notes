"""2582 隠れる場所を箱庭の2割にすると、食べられる側がいなくなる割合は何%から何%に下がるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）に、隠れる場所2割（1匹ずつ0.2の確率で入る、入れるのは50匹まで）を足す。
1匹ずつは種2582 で1,000回。いなくなる割合＝1,000回のうち1,000日目までに0になった回の割合。共通の場（種2577）と比べる。
確かめ：隠れる場所5%・10%（種2582）、入れる数の上限をなくす、同じ種2582 で隠れる場所なし、種を変える（258201〜258205）、式の波。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, HIDE_SPOTS, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2582
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場"
CUM_DAYS = np.arange(0, 1001, 10)


def summarize(s, label, seed, hide, spots):
    N, P = s["N"], s["P"]
    gN, gP = gone_day(N), gone_day(P)
    aliveN = gN < 0
    S = s["S"][1:]
    Np = N[1:]
    return {
        "label": label, "seed": seed, "hide": hide, "hide_cap": (hide * spots) if spots < 1e8 else "none",
        "gone_N_pct": float(100 * (gN >= 0).mean()), "gone_P_pct": float(100 * (gP >= 0).mean()),
        "gone_both_pct": float(100 * ((gN >= 0) & (gP >= 0)).mean()),
        "gone_N_runs": int((gN >= 0).sum()), "gone_P_runs": int((gP >= 0).sum()),
        "gone_N_by200_pct": float(100 * ((gN >= 0) & (gN <= 200)).mean()),
        "gone_N_by500_pct": float(100 * ((gN >= 0) & (gN <= 500)).mean()),
        "gone_N_mean_day": float(gN[gN >= 0].mean()) if (gN >= 0).any() else float("nan"),
        "mean_N_all": float(N[1:].mean()), "mean_P_all": float(P[1:].mean()),
        "min_N_median_aliveN": float(np.median(N[:, aliveN].min(axis=0))) if aliveN.any() else float("nan"),
        "min_N_q10_aliveN": float(q_inv(N[:, aliveN].min(axis=0), 0.1)) if aliveN.any() else float("nan"),
        "hidden_share_mean": float(S.sum() / Np.sum()) if Np.sum() > 0 else 0.0,
    }, np.array([100 * ((gN >= 0) & (gN <= d)).mean() for d in CUM_DAYS]), \
        np.array([100 * ((gP >= 0) & (gP <= d)).mean() for d in CUM_DAYS])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows, cumN, cumP = [], {}, {}
    plan = [("共通の場（隠れる場所なし）", FIELD_SEED, 0.0, HIDE_SPOTS),
            ("隠れる場所なし（同じ種2582）", NO, 0.0, HIDE_SPOTS),
            ("隠れる場所5%（12.5匹まで）", NO, 0.05, HIDE_SPOTS),
            ("隠れる場所10%（25匹まで）", NO, 0.10, HIDE_SPOTS),
            ("隠れる場所2割（50匹まで）", NO, 0.20, HIDE_SPOTS),
            ("隠れる場所2割・入れる数の上限なし", NO, 0.20, 1e12)]
    for label, seed, hide, spots in plan:
        s = simulate(seed=seed, hide=hide, hide_spots=spots)
        r, cn, cp = summarize(s, label, seed, hide, spots)
        rows.append(r); cumN[label] = cn; cumP[label] = cp
        del s
        print(label, round(time.time() - t0, 1))
    main_base, main_hide = rows[0], rows[4]
    out["main"] = {"base": main_base, "hide20": main_hide,
                   "drop_gone_N_points": main_base["gone_N_pct"] - main_hide["gone_N_pct"],
                   "drop_gone_P_points": main_base["gone_P_pct"] - main_hide["gone_P_pct"]}
    out["by_setting"] = rows

    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        s = simulate(seed=sd, hide=0.2)
        r, _, _ = summarize(s, f"隠れる場所2割（種{sd}）", sd, 0.2, HIDE_SPOTS)
        seeds.append({"seed": sd, "gone_N_pct": r["gone_N_pct"], "gone_P_pct": r["gone_P_pct"], "gone_both_pct": r["gone_both_pct"]})
        del s
    out["robust_seeds"] = seeds
    out["robust_seeds_max_gone_N_pct"] = max(x["gone_N_pct"] for x in seeds)

    # 式の1本
    dets = {}
    for label, hide in [("隠れる場所なし", 0.0), ("隠れる場所5%", 0.05), ("隠れる場所10%", 0.10), ("隠れる場所2割", 0.20)]:
        d = simulate(det=True, hide=hide)
        w = wave(d["N"][:, 0])
        dets[label] = d
        out.setdefault("det", []).append({
            "label": label, "hide": hide, "period": w["period"], "ratio": w["ratio"], "n_peaks": w["n_peaks"],
            "peak_mean": w["peak_mean"], "trough_mean": w["trough_mean"],
            "min_N": float(d["N"][:, 0].min()), "min_P": float(d["P"][:, 0].min()),
            "gone_N_day": gone_day(d["N"][:, 0]), "gone_P_day": gone_day(d["P"][:, 0])})
    print("calc", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows_:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_setting.csv", rows)
    wcsv(RES / "robust_seeds.csv", seeds)
    wcsv(RES / "det_wave.csv", out["det"])
    cum_rows = []
    for i, dd in enumerate(CUM_DAYS):
        r = {"day": int(dd)}
        for j, (label, *_x) in enumerate(plan):
            r[f"gone_N_pct_{j}"] = float(cumN[label][i])
        cum_rows.append(r)
    wcsv(DATA / "gone_N_cum_by_day.csv", cum_rows)
    with open(DATA / "gone_N_cum_columns.txt", "w", encoding="utf-8") as f:
        for j, (label, seed, hide, spots) in enumerate(plan):
            f.write(f"gone_N_pct_{j}: {label}（種{seed}）\n")
    wcsv(DATA / "det_paths.csv", [{"day": t, "N_nohide": float(dets["隠れる場所なし"]["N"][t, 0]),
                                    "P_nohide": float(dets["隠れる場所なし"]["P"][t, 0]),
                                    "N_hide20": float(dets["隠れる場所2割"]["N"][t, 0]),
                                    "P_hide20": float(dets["隠れる場所2割"]["P"][t, 0])} for t in range(1001)])

    # ---- 図1：いなくなる割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sel = [0, 2, 3, 4]
    lab = ["なし\n（共通の場）", "5%\n（12.5匹まで）", "10%\n（25匹まで）", "2割\n（50匹まで）"]
    x = np.arange(len(sel)); w = 0.38
    vN = [rows[i]["gone_N_pct"] for i in sel]; vP = [rows[i]["gone_P_pct"] for i in sel]
    ax.bar(x - w / 2, vN, w, color=BLUE, label="食べられる側")
    ax.bar(x + w / 2, vP, w, color=ORANGE, label="食べる側")
    for xi, a, b in zip(x, vN, vP):
        ax.text(xi - w / 2, a + 0.5, f"{a:.1f}%", ha="center", fontsize=9)
        ax.text(xi + w / 2, b + 0.5, f"{b:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, 27); ax.set_ylabel("1,000日目までにいなくなった割合（%）")
    ax.set_xlabel("隠れる場所（入れる数の上限）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("隠れる場所2割では、1,000回のうち食べられる側がいなくなった回は0回")
    save(fig, f"a{NO}_gone_by_hide.png", SRC + "。1匹ずつ1,000回。なしは seed 2577、ほかは seed 2582", y=-0.04)

    # ---- 図2：いなくなった割合の積み上がり ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, c, ls in [(0, GRAY, "-"), (1, INK, ":"), (2, LIGHT, "-"), (3, GREEN, "-"), (4, BLUE, "-")]:
        label = plan[j][0]
        ax.plot(CUM_DAYS, cumN[label], color=c, lw=2, ls=ls, label=label + ("" if j == 0 else ""))
    ax.set_xlim(0, 1000); ax.set_ylim(0, 25)
    ax.set_xlabel("日目"); ax.set_ylabel("その日までに食べられる側がいなくなった割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("食べられる側がいなくなった回の積み上がり（1,000回のうち）")
    ax.text(990, 0.6, "隠れる場所2割（50匹まで）は1,000日まで0回（横軸に重なる）", ha="right", fontsize=8.5, color=BLUE)
    save(fig, f"a{NO}_gone_cum.png", SRC + "。1匹ずつ1,000回、10日ごと。共通の場は seed 2577、ほかは seed 2582")

    # ---- 図3：式の1本 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True)
    days = np.arange(1001)
    for ax, key, col, tt in [(axes[0], "N", BLUE, "食べられる側"), (axes[1], "P", ORANGE, "食べる側")]:
        ax.plot(days, dets["隠れる場所なし"][key][:, 0], color=GRAY, lw=1.3, label="隠れる場所なし")
        ax.plot(days, dets["隠れる場所2割"][key][:, 0], color=col, lw=1.8, label="隠れる場所2割（50匹まで）")
        ax.set_ylabel(f"{tt}（匹）"); ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    axes[1].set_xlabel("日目"); axes[1].set_xlim(0, 1000)
    d0 = out["det"][0]; d2 = out["det"][3]
    axes[0].set_title(f"式の1本：開き {d0['ratio']:.2f}倍 → {d2['ratio']:.2f}倍、いちばん少ない日 {d0['min_N']:.1f} → {d2['min_N']:.1f}匹", fontsize=11.5)
    save(fig, f"a{NO}_det_paths.png", SRC + "。式の1本（乱数を使わない）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
