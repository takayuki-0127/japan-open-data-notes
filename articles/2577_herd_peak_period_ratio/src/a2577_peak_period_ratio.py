"""2577 食べる側10匹・食べられる側100匹から始めると、食べられる側の数の山は何日ごとに来て、山と谷は何倍開くのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。式の1本と、1匹ずつ1,000回のうち1,000日目まで食べられる側がいた回の、
回ごとの周期（となりあう山の日の差の平均）と開き（山の平均÷谷の平均）を数える。
確かめ：山の見つけ方の前後の日数（10・30日）、最初の山と次の谷だけの開き、種を変える（257701〜257705）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, peaks, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, q_inv, round_half_up as r,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2577
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭のゲーム、企画149の共通の場（場の種2577）"


def first_ratio(x, w=20):
    """最初の山と、その次の山までの谷（いちばん小さい値）の比。山が2つ未満なら nan"""
    pk = peaks(x, w)
    if len(pk) < 2:
        return np.nan, np.nan, np.nan
    tr = float(x[pk[0]:pk[1] + 1].min())
    return float(x[pk[0]]), tr, (float(x[pk[0]]) / tr if tr > 0 else np.inf)


def run_waves(N, w=20):
    """1,000日目まで食べられる側がいた回の、回ごとの波"""
    alive = gone_day(N) < 0
    rows = []
    for j in np.nonzero(alive)[0]:
        x = N[:, j]
        wv = wave(x, w=w)
        fp, ft, fr = first_ratio(x, w)
        rows.append({"run": int(j + 1), "n_peaks": wv["n_peaks"], "period": wv["period"], "peak_mean": wv["peak_mean"],
                     "trough_mean": wv["trough_mean"], "ratio": wv["ratio"], "first_peak": fp, "first_trough": ft,
                     "first_ratio": fr})
    return alive, rows


def summ_runs(rows, alive):
    per = np.array([x["period"] for x in rows]); rat = np.array([x["ratio"] for x in rows])
    fr = np.array([x["first_ratio"] for x in rows]); npk = np.array([x["n_peaks"] for x in rows])
    ok = ~np.isnan(per)
    rk = rat[ok]
    return {"runs_alive_N": int(alive.sum()), "runs_with_2peaks": int(ok.sum()),
            "n_peaks_mean": r(npk.mean(), 3),
            "period_mean": r(per[ok].mean(), 3), "period_median": r(np.median(per[ok]), 3),
            "period_q10": r(q_inv(per[ok], 0.1), 3), "period_q90": r(q_inv(per[ok], 0.9), 3),
            "ratio_median": r(np.median(rk), 3), "ratio_mean": r(rk.mean(), 3),
            "ratio_q10": r(q_inv(rk, 0.1), 3), "ratio_q90": r(q_inv(rk, 0.9), 3),
            "first_ratio_median": r(np.median(fr[~np.isnan(fr)]), 3)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    d = simulate(det=True)
    dN, dP = d["N"][:, 0], d["P"][:, 0]
    s = simulate()
    N = s["N"]

    wd = wave(dN)
    pk = wd["peak_days"]
    tr_days = [int(a + np.argmin(dN[a:b + 1])) for a, b in zip(pk[:-1], pk[1:])]
    fp, ft, fr = first_ratio(dN)
    det = {"peak_days": [int(v) for v in pk], "peak_values": [r(dN[v], 3) for v in pk],
           "trough_days": tr_days, "trough_values": [r(dN[v], 3) for v in tr_days],
           "period": r(wd["period"], 3), "peak_mean": r(wd["peak_mean"], 3), "trough_mean": r(wd["trough_mean"], 3),
           "ratio": r(wd["ratio"], 3), "first_peak": r(fp, 3), "first_trough": r(ft, 3), "first_ratio": r(fr, 3),
           "last_peak": r(dN[pk[-1]], 3), "peak_gaps": [int(v) for v in np.diff(pk)]}
    alive, rows = run_waves(N)
    sto = summ_runs(rows, alive)
    gP = gone_day(s["P"])
    pg = {j + 1 for j in np.nonzero(gP >= 0)[0]}
    rat_all = np.array([x["ratio"] for x in rows])
    pg_mask = np.array([x["run"] in pg for x in rows])
    sto.update({"runs_predator_gone_among": int(pg_mask.sum()),
                "ratio_lt3_runs": int((rat_all < 3).sum()),
                "ratio_lt3_runs_predator_gone": int(((rat_all < 3) & pg_mask).sum()),
                "ratio_median_predator_gone_runs": r(np.median(rat_all[pg_mask]), 3) if pg_mask.any() else "",
                "ratio_median_both_stayed": r(np.median(rat_all[~pg_mask]), 3),
                "runs_both_stayed": int((~pg_mask).sum())})
    out["main"] = {"formula": det, "individual": sto}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    for w in (10, 20, 30):
        wv = wave(dN, w=w)
        al, rw = run_waves(N, w=w)
        sm = summ_runs(rw, al)
        rob.append({"variant": f"山の見つけ方 前後{w}日" + ("（主な数え方）" if w == 20 else ""), "seed": FIELD_SEED,
                    "det_n_peaks": int(wv["n_peaks"]), "det_period": r(wv["period"], 3), "det_ratio": r(wv["ratio"], 3),
                    "runs_alive_N": sm["runs_alive_N"], "sto_period_mean": sm["period_mean"],
                    "sto_ratio_median": sm["ratio_median"], "sto_first_ratio_median": sm["first_ratio_median"]})
    for k in range(1, 6):
        sd = NO * 100 + k
        sk = simulate(seed=sd)
        al, rw = run_waves(sk["N"])
        sm = summ_runs(rw, al)
        rob.append({"variant": f"種{sd}", "seed": sd, "det_n_peaks": "", "det_period": "", "det_ratio": "",
                    "runs_alive_N": sm["runs_alive_N"], "sto_period_mean": sm["period_mean"],
                    "sto_ratio_median": sm["ratio_median"], "sto_first_ratio_median": sm["first_ratio_median"]})
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    with open(DATA / "formula_series.csv", "w", encoding="utf-8") as f:
        f.write("day,prey,predator,grass\n")
        for t in range(len(dN)):
            f.write(f"{t},{dN[t]:.6f},{dP[t]:.6f},{d['G'][t, 0]:.6f}\n")
    with open(DATA / "runs_wave.csv", "w", encoding="utf-8") as f:
        ks = ["run", "n_peaks", "period", "peak_mean", "trough_mean", "ratio", "first_ratio"]
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) if isinstance(x[k], int) else f"{x[k]:.6f}" for k in ks) + "\n")

    # ---- 図1：式の1本 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    days = np.arange(len(dN))
    ax.plot(days, dN, color=BLUE, lw=1.4, label="食べられる側（式）")
    ax.plot(days, dP, color=ORANGE, lw=1.2, label="食べる側（式）")
    ax.plot(pk, dN[pk], "v", color=INK, ms=6, label="食べられる側の山")
    ax.plot(tr_days, dN[tr_days], "^", color=GREEN, ms=6, label="食べられる側の谷")
    ax.set_xlabel("日"); ax.set_ylabel("数（匹）"); ax.set_xlim(0, 1000); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title(f"式の1本：山は{det['period']:.3f}日ごと、山の平均÷谷の平均＝{det['ratio']:.3f}倍")
    save(fig, f"a{NO}_formula_wave.png", SRC + "。式＝1日ずつ期待値で進めた1本")

    # ---- 図2：1匹ずつの回ごとの周期と開き ----
    per = np.array([x["period"] for x in rows]); rat = np.array([x["ratio"] for x in rows])
    ok = ~np.isnan(per)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].hist(per[ok], bins=np.arange(90, 150, 2), color=LIGHT, edgecolor="white")
    axes[0].axvline(det["period"], color=INK, lw=1.2, ls="--", label=f"式 {det['period']:.3f}日")
    axes[0].axvline(sto["period_mean"], color=BLUE, lw=1.6, label=f"1匹ずつの平均 {sto['period_mean']:.3f}日")
    axes[0].set_xlabel("周期（となりあう山の日の差の平均、日）"); axes[0].set_ylabel("回の数")
    axes[0].legend(frameon=False, fontsize=8.5); axes[0].set_title("周期")
    lb = np.log10(rat[ok])
    axes[1].hist(lb, bins=np.arange(np.floor(lb.min() * 10) / 10, lb.max() + 0.1, 0.05), color=LIGHT, edgecolor="white")
    axes[1].axvline(np.log10(det["ratio"]), color=INK, lw=1.2, ls="--", label=f"式 {det['ratio']:.3f}倍")
    axes[1].axvline(np.log10(sto["ratio_median"]), color=BLUE, lw=1.6, label=f"1匹ずつの中央値 {sto['ratio_median']:.3f}倍")
    tk = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    tk = [v for v in tk if lb.min() - 0.1 <= np.log10(v) <= lb.max() + 0.1]
    axes[1].set_xticks(np.log10(tk)); axes[1].set_xticklabels([str(v) for v in tk])
    axes[1].set_xlabel("開き（山の平均÷谷の平均、倍。目盛りは対数）"); axes[1].set_ylabel("回の数")
    axes[1].legend(frameon=False, fontsize=8.5); axes[1].set_title("開き")
    fig.suptitle(f"1匹ずつ：1,000日目まで食べられる側がいた{sto['runs_alive_N']}回の、回ごとの値", y=1.02)
    save(fig, f"a{NO}_runs_period_ratio.png", SRC + "。1匹ずつ1,000回（種2577）のうち食べられる側が1,000日いた回")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labs = [x["variant"].replace("（主な数え方）", "（主）").replace("山の見つけ方 ", "山の見つけ方\n") for x in rob]
    v = [x["sto_ratio_median"] for x in rob]
    cols = [BLUE if "主" in x["variant"] else (GRAY if "種" in x["variant"] else LIGHT) for x in rob]
    ax.bar(range(len(rob)), v, color=cols, width=0.6, label="1匹ずつの開きの中央値")
    for i, x in enumerate(rob):
        ax.text(i, v[i] + 0.6, f"{v[i]:.3f}", ha="center", fontsize=8.5)
        if x["det_ratio"] != "":
            ax.plot(i + 0.38, x["det_ratio"], "D", color=INK, ms=5, label="式の開き" if i == 0 else None)
    ax.set_xticks(range(len(rob))); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("開き（倍）"); ax.set_ylim(0, max(v) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"1匹ずつの開きの中央値は、山の見つけ方と種を変えて{min(v):.3f}〜{max(v):.3f}倍")
    save(fig, f"a{NO}_robust.png", SRC + "。種257701〜257705 は1匹ずつだけ流し直した")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
