"""2580 食べる側の山は食べられる側の山から何日遅れて来て、同じ日の数どうしで比べると、2つの数の関わり方をどれだけ読み違えるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。
遅れ＝食べられる側の山の日から、そのあと最初の食べる側の山の日までの日数（式の1本）。
関わり方＝201〜1,000日目の、同じ日の数どうしの相関係数と、食べる側を0〜80日あとへずらした相関係数のいちばん大きい値
（1匹ずつは両方が1,000日いた回ごとに出して平均）。
確かめ：数える区間を1〜1,000日目・501〜1,000日目、ずらす日の上限を60・120日。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, peaks, gone_day, field_check, FIELD_EXPECTED, q_inv, round_half_up as r,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2580
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭のゲーム、企画149の共通の場（場の種2577）"


def corr_cols(x, y):
    """列ごとの相関係数（x, y は 日×回）"""
    xc = x - x.mean(axis=0); yc = y - y.mean(axis=0)
    return (xc * yc).sum(axis=0) / np.sqrt((xc * xc).sum(axis=0) * (yc * yc).sum(axis=0))


def corr_by_lag(N, P, a, b, maxlag):
    """a〜b 日目で、食べられる側の d 日目と食べる側の d+L 日目の相関（L＝0〜maxlag）。返り値 (maxlag+1)×回"""
    out = []
    for L in range(maxlag + 1):
        out.append(corr_cols(N[a:b + 1 - L], P[a + L:b + 1]))
    return np.array(out)


def peak_lags(xN, xP):
    pn, pp = peaks(xN), peaks(xP)
    return [int(pp[pp > a].min() - a) for a in pn if (pp > a).any()], pn, pp


def summarize(cN, cP, a, b, maxlag, dN, dP):
    cd = corr_by_lag(dN[:, None], dP[:, None], a, b, maxlag)[:, 0]
    cs = corr_by_lag(cN, cP, a, b, maxlag)
    best = cs.max(axis=0); bl = cs.argmax(axis=0)
    return {"days": f"{a}〜{b}", "max_lag": maxlag,
            "det_same_day_corr": r(cd[0], 3), "det_best_corr": r(cd.max(), 3), "det_best_lag": int(cd.argmax()),
            "sto_same_day_corr_mean": r(cs[0].mean(), 3), "sto_same_day_corr_q10": r(q_inv(cs[0], 0.1), 3),
            "sto_same_day_corr_q90": r(q_inv(cs[0], 0.9), 3),
            "sto_best_corr_mean": r(best.mean(), 3), "sto_best_lag_median": r(q_inv(bl, 0.5), 3),
            "sto_best_lag_q10": r(q_inv(bl, 0.1), 3), "sto_best_lag_q90": r(q_inv(bl, 0.9), 3),
            "sto_best_lag_at_max_pct": r(100 * (bl == maxlag).mean(), 1)}, cd, cs


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    d = simulate(det=True)
    dN, dP = d["N"][:, 0], d["P"][:, 0]
    s = simulate()
    N, P = s["N"], s["P"]
    al = (gone_day(N) < 0) & (gone_day(P) < 0)
    cN, cP = N[:, al], P[:, al]

    lags, pn, pp = peak_lags(dN, dP)
    # 1匹ずつの回ごとの山の遅れ（201〜1,000日目の食べられる側の山について）
    run_lag = []
    for j in range(cN.shape[1]):
        pnj, ppj = peaks(cN[:, j]), peaks(cP[:, j])
        lg = [int(ppj[ppj > a].min() - a) for a in pnj if a >= 201 and (ppj > a).any()]
        if lg:
            run_lag.append(float(np.mean(lg)))
    run_lag = np.array(run_lag)
    main_s, cd, cs = summarize(cN, cP, 201, 1000, 80, dN, dP)
    out["main"] = {
        "formula": {"prey_peak_days": [int(v) for v in pn], "predator_peak_days": [int(v) for v in pp],
                    "lags": lags, "lag_mean": r(np.mean(lags), 3), "lag_mean_from_wave2": r(np.mean(lags[1:]), 3),
                    "same_day_corr_201_1000": main_s["det_same_day_corr"], "best_corr_201_1000": main_s["det_best_corr"],
                    "best_lag_201_1000": main_s["det_best_lag"]},
        "individual": {"runs_alive_both": int(al.sum()),
                       "same_day_corr_mean": main_s["sto_same_day_corr_mean"],
                       "same_day_corr_q10": main_s["sto_same_day_corr_q10"], "same_day_corr_q90": main_s["sto_same_day_corr_q90"],
                       "best_corr_mean": main_s["sto_best_corr_mean"], "best_lag_median": main_s["sto_best_lag_median"],
                       "best_lag_q10": main_s["sto_best_lag_q10"], "best_lag_q90": main_s["sto_best_lag_q90"],
                       "same_day_corr_abs_lt_0_2_pct": r(100 * (np.abs(cs[0]) < 0.2).mean(), 1),
                       "best_corr_gt_0_8_pct": r(100 * (cs.max(axis=0) > 0.8).mean(), 1),
                       "peak_lag_runs": int(len(run_lag)), "peak_lag_run_mean_median": r(q_inv(run_lag, 0.5), 3),
                       "peak_lag_run_mean_q10": r(q_inv(run_lag, 0.1), 3), "peak_lag_run_mean_q90": r(q_inv(run_lag, 0.9), 3)},
    }
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [dict(variant="201〜1,000日目、ずらす上限80日（主な数え方）", **main_s)]
    for a, b, ml, nm in [(1, 1000, 80, "1〜1,000日目"), (501, 1000, 80, "501〜1,000日目"),
                         (201, 1000, 60, "ずらす上限60日"), (201, 1000, 120, "ずらす上限120日")]:
        sm, _, _ = summarize(cN, cP, a, b, ml, dN, dP)
        rob.append(dict(variant=nm, **sm))
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    with open(DATA / "corr_by_lag.csv", "w", encoding="utf-8") as f:
        f.write("lag_days,formula_corr,individual_corr_mean,individual_corr_q10,individual_corr_q90\n")
        for L in range(81):
            f.write(f"{L},{cd[L]:.6f},{cs[L].mean():.6f},{q_inv(cs[L], 0.1):.6f},{q_inv(cs[L], 0.9):.6f}\n")
    runs_idx = np.nonzero(al)[0] + 1
    with open(DATA / "runs_corr.csv", "w", encoding="utf-8") as f:
        f.write("run,same_day_corr,best_corr,best_lag\n")
        for k, j in enumerate(runs_idx):
            f.write(f"{j},{cs[0, k]:.6f},{cs[:, k].max():.6f},{int(cs[:, k].argmax())}\n")

    # ---- 図1：式の1本で、山の遅れ ----
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    days = np.arange(1001)
    ax.plot(days, dN, color=BLUE, lw=1.4, label="食べられる側（式）")
    ax.plot(days, dP, color=ORANGE, lw=1.4, label="食べる側（式）")
    ax.plot(pn, dN[pn], "v", color=BLUE, ms=6)
    ax.plot(pp, dP[pp], "v", color=ORANGE, ms=6)
    for a, g in zip(pn, lags):
        if a > 420:
            break
        ax.annotate("", xy=(a + g, dP[a + g] + 25), xytext=(a, dP[a + g] + 25),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
        ax.text(a + g / 2, dP[a + g] + 38, f"{g}日", ha="center", fontsize=9)
    ax.set_xlim(0, 420); ax.set_ylim(0, None)
    ax.set_xlabel("日（0〜420日目）"); ax.set_ylabel("数（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"式の1本：食べる側の山は食べられる側の山の{lags[0]}・{lags[1]}・{lags[2]}・{lags[3]}日あと")
    save(fig, f"a{NO}_peak_lag.png", SRC + "。式＝1日ずつ期待値で進めた1本。山は前後20日の中でいちばん大きい日")

    # ---- 図2：ずらす日数と相関 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    Ls = np.arange(81)
    ax.fill_between(Ls, [q_inv(cs[L], 0.1) for L in Ls], [q_inv(cs[L], 0.9) for L in Ls], color=LIGHT, alpha=0.6,
                    label="1匹ずつの10%点〜90%点")
    ax.plot(Ls, cs.mean(axis=1), color=BLUE, lw=1.8, label=f"1匹ずつの平均（{int(al.sum())}回）")
    ax.plot(Ls, cd, color=INK, lw=1.2, ls="--", label="式の1本")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.plot(0, cs[0].mean(), "o", color=BLUE, ms=6)
    ax.text(2, cs[0].mean() - 0.12, f"同じ日：{main_s['sto_same_day_corr_mean']:.3f}", fontsize=9)
    ax.set_xlim(0, 80); ax.set_ylim(-1, 1)
    ax.set_xlabel("食べる側を何日あとへずらしたか（日）"); ax.set_ylabel("相関係数（201〜1,000日目）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("同じ日どうしでは0に近く、20日あまりずらすと0.9を超える")
    save(fig, f"a{NO}_corr_by_lag.png", SRC + "。1匹ずつ1,000回（種2577）のうち両方が1,000日いた回")

    # ---- 図3：回ごとの、同じ日の相関とずらした相関 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = np.arange(-1, 1.0001, 0.05)
    ax.hist(cs[0], bins=bins, color=GRAY, alpha=0.85, label="同じ日どうし")
    ax.hist(cs.max(axis=0), bins=bins, color=BLUE, alpha=0.85, label="いちばん合うようにずらしたとき（0〜80日）")
    ax.set_xlim(-1, 1)
    ax.set_xlabel("相関係数（201〜1,000日目）"); ax.set_ylabel("回の数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"1匹ずつ{int(al.sum())}回の、回ごとの相関係数")
    save(fig, f"a{NO}_runs_corr_hist.png", SRC + "。1匹ずつ1,000回（種2577）のうち両方が1,000日いた回")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
