"""1354 点検の時間を延ばすと、計画した停止を分母から外した稼働率は上がり続けるが、良品の数がいちばん多くなる点検の長さはどこか？（架空のデータ）

作成者が置いた架空の工場の印刷機（1日の計画の時間480分、本来の速さ1分50枚）。
毎日のはじめに点検を m 分（0〜120分、5分きざみ）行い、残りの 480−m 分を動かす時間とする。
突然の停止：動いている時間1分あたりの起きやすさ λ(m)＝λ_min＋(λ0−λ_min)×exp(−m/τ)（基本 λ0＝1/60、λ_min＝1/600、τ＝30分）。
  止まるまでに動く時間は平均 1/λ(m) 分、1回の停止の長さは平均 R 分（基本15分）のどちらも指数分布の乱数。日をまたがない。
速さの率は0.90（日ごとに対数で標準偏差0.02の振れ）、良品の率は0.97（不良の個数は二項の乱数）で、点検の長さによらない。
2つの稼働率：
  ①計画した停止を分母から外す：動いた時間÷（480−m）
  ②計画した停止も分母に入れる：動いた時間÷480
良品の数（1日）と、①②を掛けた2つの効率を、点検の長さごとに4,000日ずつ数える。
見込みの式：①の見込み＝1/(1＋λ(m)R)、1日の良品の見込み＝(480−m)×①の見込み×50×0.90×0.97。
試して選ぶ：0・15・…・120分の9通りを20日ずつ試し、良品の合計がいちばん多い長さを選ぶ（500回）。
確かめ：λ0 1/120・1/60・1/30 × τ 15・30・60分 × R 5・15・45分 の27通り（各長さ1,500日）。seed 1354
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1354
SRC = "架空の工場の印刷機（作成者が置いた停止の起きやすさ・点検の効き方からの乱数、seed 1354）"
T_DAY, RATE, P0, Q0 = 480.0, 50.0, 0.90, 0.97
BASE = {"l0": 1 / 60, "lmin": 1 / 600, "tau": 30.0, "R": 15.0}
MS = np.arange(0, 121, 5)
TRY_MS = np.arange(0, 121, 15)
N_DAYS, N_GRID_DAYS, N_TRY, TRY_DAYS = 4000, 1500, 500, 20
K = 80


def r(x, d=4):
    return round(float(x), d)


def lam(m, c):
    return c["lmin"] + (c["l0"] - c["lmin"]) * np.exp(-m / c["tau"])


def sim_days(rng, m, c, n):
    W = T_DAY - m
    l = lam(m, c)
    run = rng.exponential(1 / l, (n, K))
    stp = rng.exponential(c["R"], (n, K))
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(run + stp, axis=1)[:, :-1]], axis=1)
    assert (S[:, -1] > W).all()
    up = np.clip(np.minimum(W - S, run), 0, None).sum(axis=1)
    nstop = ((S + run) < W).sum(axis=1)
    p = np.minimum(1.0, P0 * np.exp(rng.normal(0, 0.02, n)))
    made = np.round(RATE * up * p).astype(np.int64)
    good = made - rng.binomial(made, 1 - Q0)
    return up, nstop, good


def expect(m, c):
    a = 1 / (1 + lam(m, c) * c["R"])
    return a, (T_DAY - m) * a * RATE * P0 * Q0


def curve(rng, c, n):
    rows = []
    for m in MS:
        up, nstop, good = sim_days(rng, m, c, n)
        a_ex, g_ex = expect(m, c)
        rows.append(dict(m=int(m), avail_excl=up.mean() / (T_DAY - m) * 100, avail_incl=up.mean() / T_DAY * 100,
                         good=good.mean(), nstop=nstop.mean(), stop_min=(T_DAY - m - up).mean(),
                         avail_excl_formula=a_ex * 100, good_formula=g_ex))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c = BASE
    cv = curve(rng, c, N_DAYS)
    ipk = int(cv.good.idxmax())
    pk = cv.loc[ipk]
    peak_good = pk.good
    # 稼働率①が95%に届く最初の長さ
    i95 = cv.index[cv.avail_excl >= 95.0]
    m95 = int(cv.m[i95[0]]) if len(i95) else None
    row95 = cv.loc[i95[0]] if len(i95) else None
    last = cv.iloc[-1]
    # 稼働率①が下がった長さの数（隣の長さより下がった回）
    drops = int((np.diff(cv.avail_excl.values) < 0).sum())
    base = {
        "peak_m": int(pk.m), "peak_good": r(pk.good, 1), "peak_avail_excl_pct": r(pk.avail_excl, 2), "peak_avail_incl_pct": r(pk.avail_incl, 2),
        "peak_nstop": r(pk.nstop, 3),
        "m0_good": r(cv.good[0], 1), "m0_avail_excl_pct": r(cv.avail_excl[0], 2), "m0_nstop": r(cv.nstop[0], 3),
        "m0_vs_peak_pct": r((cv.good[0] / peak_good - 1) * 100, 2),
        "m95": m95, "m95_good": r(row95.good, 1) if m95 is not None else None,
        "m95_vs_peak_pct": r((row95.good / peak_good - 1) * 100, 2) if m95 is not None else None,
        "m95_avail_excl_pct": r(row95.avail_excl, 2) if m95 is not None else None,
        "m95_avail_incl_pct": r(row95.avail_incl, 2) if m95 is not None else None,
        "m95_nstop": r(row95.nstop, 3) if m95 is not None else None,
        "m120_avail_incl_pct": r(last.avail_incl, 2),
        "m0_avail_incl_pct": r(cv.avail_incl[0], 2),
        "m120_avail_excl_pct": r(last.avail_excl, 2), "m120_good": r(last.good, 1), "m120_vs_peak_pct": r((last.good / peak_good - 1) * 100, 2),
        "m120_nstop": r(last.nstop, 3),
        "avail_excl_drops_between_steps": drops,
        "formula_peak_m": int(cv.m[cv.good_formula.idxmax()]),
        "formula_peak_good": r(cv.good_formula.max(), 1),
        "max_abs_gap_good_vs_formula_pct": r(((cv.good / cv.good_formula - 1).abs() * 100).max(), 2),
        "near_peak_m_within_1pct": [int(x) for x in cv.m[cv.good >= peak_good * 0.99]],
        "avail_incl_peak_m": int(cv.m[cv.avail_incl.idxmax()]),
    }
    cv.round(4).to_csv(RES / "curve_base.csv", index=False)

    # 試して選ぶ
    picks, losses, pick_excl = [], [], []
    true_good = dict(zip(cv.m, cv.good))
    for _ in range(N_TRY):
        tot, ae = [], []
        for m in TRY_MS:
            up, _, good = sim_days(rng, m, c, TRY_DAYS)
            tot.append(good.sum())
            ae.append(up.sum() / ((T_DAY - m) * TRY_DAYS))
        mm = int(TRY_MS[int(np.argmax(tot))])
        picks.append(mm)
        losses.append((true_good[mm] / peak_good - 1) * 100)
        pick_excl.append(int(TRY_MS[int(np.argmax(ae))]))
    picks, losses = np.array(picks), np.array(losses)
    tr = {"pick_share_pct": {str(int(m)): r((picks == m).mean() * 100, 2) for m in TRY_MS},
          "loss_mean_pct": r(losses.mean(), 3), "loss_p90_pct": r(np.percentile(losses, 10), 3), "loss_worst_pct": r(losses.min(), 3),
          "pick_by_avail_excl_share_pct": {str(int(m)): r((np.array(pick_excl) == m).mean() * 100, 2) for m in TRY_MS},
          "pick_by_avail_excl_90to120_pct": r((np.array(pick_excl) >= 90).mean() * 100, 2),
          "best_in_try_m": int(TRY_MS[np.argmax([true_good[int(m)] for m in TRY_MS])])}
    pd.DataFrame({"trial": np.arange(1, N_TRY + 1), "pick_by_good": picks, "pick_by_avail_excl": pick_excl,
                  "good_vs_peak_pct": np.round(losses, 4)}).to_csv(RES / "trials.csv", index=False)

    # 確かめ：27通り
    grid = []
    for l0 in (1 / 120, 1 / 60, 1 / 30):
        for tau in (15.0, 30.0, 60.0):
            for R in (5.0, 15.0, 45.0):
                cc = {"l0": l0, "lmin": BASE["lmin"], "tau": tau, "R": R}
                g = curve(rng, cc, N_GRID_DAYS)
                gp = g.loc[g.good.idxmax()]
                gf = g.loc[g.good_formula.idxmax()]
                i95 = g.index[g.avail_excl >= 95.0]
                grid.append(dict(l0_inv=int(round(1 / l0)), tau=int(tau), R=int(R), peak_m=int(gp.m), formula_peak_m=int(gf.m),
                                 avail_excl_m0=r(g.avail_excl[0], 2), avail_excl_peak=r(gp.avail_excl, 2), avail_excl_m120=r(g.avail_excl.iloc[-1], 2),
                                 m0_vs_peak_pct=r((g.good[0] / gp.good - 1) * 100, 2),
                                 m120_vs_peak_pct=r((g.good.iloc[-1] / gp.good - 1) * 100, 2),
                                 m95=int(g.m[i95[0]]) if len(i95) else -1,
                                 m95_vs_peak_pct=r((g.good[i95[0]] / gp.good - 1) * 100, 2) if len(i95) else None,
                                 avail_excl_formula_increasing=bool((np.diff(g.avail_excl_formula) > 0).all())))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    gs = {"peak_m_min": int(gdf.peak_m.min()), "peak_m_max": int(gdf.peak_m.max()),
          "n_peak_m0": int((gdf.peak_m == 0).sum()), "n_peak_m120": int((gdf.peak_m == 120).sum()),
          "m120_vs_peak_min": r(gdf.m120_vs_peak_pct.min(), 2), "m120_vs_peak_max": r(gdf.m120_vs_peak_pct.max(), 2),
          "n_reach95": int((gdf.m95 >= 0).sum()),
          "m95_vs_peak_min": r(gdf.m95_vs_peak_pct.dropna().min(), 2), "m95_vs_peak_max": r(gdf.m95_vs_peak_pct.dropna().max(), 2),
          "n_formula_increasing": int(gdf.avail_excl_formula_increasing.sum()),
          "n_peak_equal_formula": int((gdf.peak_m == gdf.formula_peak_m).sum()),
          "max_peak_gap_m": int((gdf.peak_m - gdf.formula_peak_m).abs().max())}

    # data：基本の置き方の、点検の長さ0・30・120分の最初の30日
    rows = []
    for m in (0, int(pk.m), 120):
        up, nstop, good = sim_days(np.random.default_rng(SEED + m), m, c, 30)
        for d in range(30):
            rows.append(dict(maint_min=m, day=d + 1, run_min=r(up[d], 3), sudden_stops=int(nstop[d]), good=int(good[d])))
    pd.DataFrame(rows).to_csv(DATA / "example_days.csv", index=False)

    res = {"setting": {"plan_min": T_DAY, "rate_per_min": RATE, "speed": P0, "good_rate": Q0, "l0_mean_gap_min": 60, "lmin_mean_gap_min": 600,
                       "tau_min": BASE["tau"], "R_min": BASE["R"]},
           "base": base, "trials": tr, "grid_summary": gs}
    with open(RES / "a1354_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：稼働率①②と良品の数
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(cv.m, cv.avail_excl, "o-", color=BLUE, ms=3, label="① 計画した停止を分母から外す")
    ax[0].plot(cv.m, cv.avail_incl, "o-", color=ORANGE, ms=3, label="② 計画した停止も分母に入れる")
    ax[0].set_ylim(0, 100)
    ax[0].set_xlabel("1日の点検の長さ（分）")
    ax[0].set_ylabel("稼働率（%）")
    ax[0].set_title("①は点検を延ばすほど上がり続ける", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    ax[1].plot(cv.m, cv.good, "o-", color=GREEN, ms=3)
    ax[1].axvline(pk.m, color=GRAY, ls="--", lw=1)
    ax[1].text(pk.m + 2, cv.good.min() * 0.3, f"いちばん多い\n{int(pk.m)}分", color=INK, fontsize=9)
    ax[1].set_ylim(0, cv.good.max() * 1.1)
    ax[1].set_xlabel("1日の点検の長さ（分）")
    ax[1].set_ylabel("1日の良品の数（枚、4,000日の平均）")
    ax[1].set_title("良品の数には山がある", fontsize=11)
    save(fig, "a1354_curve.png", "出典：" + SRC)

    # 図2：試して選んだ長さ
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs = [int(m) for m in TRY_MS]
    v = [tr["pick_share_pct"][str(m)] for m in xs]
    ax.bar([str(m) for m in xs], v, color=BLUE)
    for i, y in enumerate(v):
        ax.text(i, y + 1, f"{y}%", ha="center", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("選ばれた点検の長さ（分）")
    ax.set_ylabel("500回のうちの割合（%）")
    ax.set_title("9通りを20日ずつ試し、良品の合計がいちばん多い長さを選ぶと")
    save(fig, "a1354_trials.png", "出典：" + SRC)

    # 図3：27通りのいちばん多くなる長さと、120分のときの減り方
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    lab = [f"{a}/{b}/{c_}" for a, b, c_ in zip(gdf.l0_inv, gdf.tau, gdf.R)]
    y = np.arange(len(gdf))
    ax[0].barh(y, gdf.peak_m, color=GREEN)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(lab, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 125)
    ax[0].set_xlabel("良品がいちばん多い点検の長さ（分）")
    ax[0].set_title("27通り（点検なしの停止の間隔/点検が効く長さ/\n1回の停止の長さ、どれも分）", fontsize=10)
    for i, v in enumerate(gdf.peak_m):
        if v == 0:
            ax[0].text(1, i, "0分", va="center", fontsize=7)
    ax[1].barh(y, -gdf.m120_vs_peak_pct, color=ORANGE)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([])
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, max(1, (-gdf.m120_vs_peak_pct).max() * 1.15))
    ax[1].set_xlabel("点検120分のときの良品の減り（いちばん多い長さとの差、%）")
    ax[1].set_title("点検を120分まで延ばすと", fontsize=10)
    save(fig, "a1354_grid.png", "出典：" + SRC)

    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
