"""2581 最初の50日の増え方をそのまま伸ばすと、200日目の食べられる側を本当の何倍に見込むのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。式の1本と、1匹ずつ1,000回（共通の場の乱数）。
増え方＝50日目の数÷初めの数（50日で何倍か）。見込み＝100×(50日目÷100)^4（同じ増え方を200日まで続ける）。
見込み÷本当（200日目）を、式の1本と1匹ずつの回ごと（200日目が0の回は除く）で数える。
確かめ：0〜50日目の対数に直線を当てた増え方、最初の30・70日、平均どうしの比、種を変える（258101〜258105）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, field_check, FIELD_EXPECTED, FIELD_SEED, N0, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2581
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場（乱数 seed {FIELD_SEED}）"
T_FIT, T_TGT = 50, 200


def proj(n_t, t, tgt=T_TGT, n0=N0):
    """0〜t 日の増え方（t 日で何倍か）をそのまま tgt 日まで続けた見込み"""
    return n0 * (np.asarray(n_t, float) / n0) ** (tgt / t)


def summ(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q25": float(q_inv(x, 0.25)),
            "median": float(np.median(x)), "q75": float(q_inv(x, 0.75)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def sto_block(N, t=T_FIT):
    pj = proj(N[t], t)
    tr = N[T_TGT]
    ok = tr > 0
    r = pj[ok] / tr[ok]
    return pj, tr, ok, r, {
        "fit_days": t, "runs": int(N.shape[1]), "runs_true200_zero": int((~ok).sum()),
        "ratio_per_run": summ(r), "ratio_per_run_ge1_pct": float(100 * (r >= 1).mean()),
        "runs_nt_below_100": int((N[t] < N0).sum()),
        "mean_proj": float(pj.mean()), "mean_true200": float(tr.mean()), "ratio_of_means": float(pj.mean() / tr.mean()),
        "mean_nt": float(N[t].mean()),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    d = simulate(det=True)
    dN = d["N"][:, 0]
    s = simulate()                      # 共通の場の1匹ずつ（種2577）
    N = s["N"]

    # ---- 式の1本 ----
    det = {"N50": float(dN[50]), "growth_50": float(dN[50] / N0), "proj200": float(proj(dN[50], 50)),
           "true200": float(dN[200]), "ratio": float(proj(dN[50], 50) / dN[200]),
           "first_peak_day": int(np.argmax(dN[:100])), "first_peak": float(dN[:100].max()),
           "min_day_0_200": int(np.argmin(dN[:201])), "min_0_200": float(dN[:201].min())}
    tt = np.arange(T_FIT + 1)
    sl, ic = np.polyfit(tt, np.log(dN[:T_FIT + 1]), 1)
    det["loglinear_slope_per_day"] = float(sl)
    det["loglinear_growth_pct_per_day"] = float(100 * (np.exp(sl) - 1))
    det["loglinear_proj200"] = float(np.exp(ic + sl * T_TGT))
    det["loglinear_ratio"] = float(np.exp(ic + sl * T_TGT) / dN[200])
    horizons = []
    for t in (30, 50, 70):
        horizons.append({"fit_days": t, "det_Nt": float(dN[t]), "det_proj200": float(proj(dN[t], t)),
                         "det_ratio": float(proj(dN[t], t) / dN[200])})
    out["det"] = det

    # ---- 1匹ずつ ----
    pj, tr, ok, r, main_sto = sto_block(N, 50)
    out["sto"] = main_sto
    for h in horizons:
        _, _, _, _, b = sto_block(N, h["fit_days"])
        h["sto_ratio_median"] = b["ratio_per_run"]["median"]
        h["sto_ratio_of_means"] = b["ratio_of_means"]
        h["sto_runs_nt_below_100"] = b["runs_nt_below_100"]
    out["by_fit_days"] = horizons

    # 50日目が100を下回った回と上回った回
    below = N[50] < N0
    out["sto_split_n50"] = {
        "below100": {"runs": int(below.sum()), "ratio_median": float(np.median((pj / np.where(tr > 0, tr, np.nan))[below & ok])),
                     "ratio_lt1_runs": int(((pj < tr) & below & ok).sum())},
        "ge100": {"runs": int((~below).sum()), "ratio_median": float(np.median((pj / np.where(tr > 0, tr, np.nan))[(~below) & ok])),
                  "ratio_lt1_runs": int(((pj < tr) & (~below) & ok).sum())},
    }

    # 種を変える
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        ss = simulate(seed=sd)
        _, _, _, _, b = sto_block(ss["N"], 50)
        seeds.append({"seed": sd, "ratio_median": b["ratio_per_run"]["median"], "ratio_of_means": b["ratio_of_means"],
                      "runs_true200_zero": b["runs_true200_zero"]})
    out["robust_seeds"] = seeds
    print("calc", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_fit_days.csv", horizons)
    wcsv(RES / "robust_seeds.csv", seeds)
    rows = [{"run": j + 1, "n50": int(N[50, j]), "n200": int(N[200, j]), "proj200": float(pj[j]),
             "ratio": float(pj[j] / tr[j]) if tr[j] > 0 else "NA"} for j in range(N.shape[1])]
    wcsv(DATA / "runs_proj200.csv", rows)
    wcsv(DATA / "det_path_0_200.csv", [{"day": t, "det_N": float(dN[t]), "det_P": float(d["P"][t, 0]),
                                         "proj_from50": float(N0 * (dN[50] / N0) ** (t / 50))} for t in range(201)])

    # ---- 図1：式の1本と、50日の増え方を伸ばした線 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    days = np.arange(201)
    ax.plot(days, dN[:201], color=BLUE, lw=2, label="式の食べられる側（本当）")
    ax.plot(days, N0 * (dN[50] / N0) ** (days / 50), color=ORANGE, lw=2, ls="--",
            label="0〜50日目の増え方をそのまま伸ばした見込み")
    ax.plot([50], [dN[50]], "o", color=INK, ms=5)
    ax.plot([200, 200], [dN[200], proj(dN[50], 50)], "o", color=INK, ms=5)
    ax.annotate(f"50日目 {dN[50]:.1f}", (50, dN[50]), xytext=(62, 330), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.annotate(f"見込み {proj(dN[50], 50):.1f}", (200, proj(dN[50], 50)), xytext=(150, 250), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.annotate(f"本当 {dN[200]:.1f}", (200, dN[200]), xytext=(150, 80), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlim(0, 205); ax.set_ylim(0, 800)
    ax.set_xlabel("日目"); ax.set_ylabel("食べられる側（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"50日目はもう山（{det['first_peak_day']}日目）を越えて下がっている")
    save(fig, f"a{NO}_det_path.png", SRC + "。式の1本")

    # ---- 図2：1匹ずつの回ごとの見込み÷本当 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bins = np.logspace(np.log10(r.min() * 0.9), np.log10(r.max() * 1.1), 40)
    ax.hist(r, bins=bins, color=LIGHT, edgecolor="white")
    ax.set_xscale("log")
    ax.axvline(1, color=GRAY, lw=1, ls=":")
    ax.axvline(np.median(r), color=BLUE, lw=2, label=f"回ごとの中央値 {np.median(r):.3f}倍")
    ax.axvline(det["ratio"], color=ORANGE, lw=2, ls="--", label=f"式の1本 {det['ratio']:.3f}倍")
    ax.set_xlabel("200日目の見込み÷本当（対数の目盛り。点線は1倍）"); ax.set_ylabel("回の数")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"1匹ずつ{len(r):,}回（200日目が0の{main_sto['runs_true200_zero']}回を除く）")
    save(fig, f"a{NO}_ratio_hist.png", SRC + "。1匹ずつ1,000回")

    # ---- 図3：伸ばす元の日数を変える ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(3)
    w = 0.38
    v1 = [h["det_ratio"] for h in horizons]; v2 = [h["sto_ratio_median"] for h in horizons]
    ax.bar(x - w / 2, v1, w, color=ORANGE, label="式の1本")
    ax.bar(x + w / 2, v2, w, color=BLUE, label="1匹ずつの回ごとの中央値")
    def fmt(v):
        return f"{v:,.0f}" if v >= 1000 else (f"{v:.2f}" if v >= 1 else f"{v:.3f}")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - w / 2, a * 1.3, fmt(a), ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b * 1.3, fmt(b), ha="center", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(0.005, max(v1 + v2) * 30)
    ax.axhline(1, color=GRAY, lw=1, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([f"最初の{h['fit_days']}日" for h in horizons])
    ax.set_ylabel("200日目の見込み÷本当（対数の目盛り）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("どの日数まで見て伸ばすかで、見込みは大きく変わる")
    save(fig, f"a{NO}_by_fit_days.png", SRC + "。点線は1倍（見込みと本当が同じ）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
