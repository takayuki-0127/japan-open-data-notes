"""A1586 2つの品を1個ずつ交互に作り、片方の品を作った分の半分がもう片方の慣れにも入ると、
品ごとの記録だけで当てた減り方は、本当の減り方とどれだけ違って見えるのか

共通の場（企画66）：架空の工房の1つの持ち場で、名前を付けない木の小物をくり返し作る記録。
この場面では品を2つ（品A・品B、どちらも名前を付けない木の小物）にし、A1, B1, A2, B2, … と1個ずつ交互に作る。
本当の1個の時間：慣れの量 E が2倍になるごとに8割（60×E^(log2 0.8)分、1個目60分）。
  慣れの量 E＝その品をそれまでに作った数（この1個を含む）＋0.5×もう片方の品をそれまでに作った数。
  A の k 個目：E＝k＋0.5(k−1)、B の k 個目：E＝k＋0.5k。
記録の振れ：1個ごとに 本当の時間×exp(平均0・標準偏差0.15 の正規の乱数)。注文は1回100個（AとB 50個ずつ）。1日6時間。
見込みの式：両方の目盛りを対数にした図の直線を記録に当てはめる。
  ①品ごとの記録を、その品の個数（1〜50）で並べる
  ②2つの品の記録をまとめて、2つ合わせた個数（1〜100）で並べる
次の注文（確かめ）：A だけを100個作る（B は作らない）。A の51〜150個目の本当の E は k＋25。
くり返し各1万回。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1586
FIRST = 60.0
RATIO = 0.8
NOISE = 0.15
SHARE = 0.5
N_EACH = 50
N_NEXT = 100
DAY_MIN = 360.0
REPS = 10000
GRID_REPS = 1000
SRC = "出典：架空の工房の作業の記録（作成者が置いた1個の時間と乱数、seed 1586）"


def t_of_e(e, ratio=RATIO):
    return FIRST * np.power(np.asarray(e, dtype=float), np.log2(ratio))


def exper(n_each, share):
    k = np.arange(1, n_each + 1, dtype=float)
    ea = k + share * (k - 1)
    eb = k + share * k
    return k, ea, eb


def fit(y, x):
    X = np.c_[np.ones_like(x), np.log(x)]
    a, b = np.linalg.lstsq(X, np.log(y).T, rcond=None)[0]
    return a, b


def r(x, k=2):
    return float(round(float(x), k))


def run(rng, reps, ratio, n_each, share, noise=NOISE):
    k, ea, eb = exper(n_each, share)
    ta, tb = t_of_e(ea, ratio), t_of_e(eb, ratio)
    ra = ta * np.exp(noise * rng.standard_normal((reps, n_each)))
    rb = tb * np.exp(noise * rng.standard_normal((reps, n_each)))
    aa, ba = fit(ra, k)
    ab, bb = fit(rb, k)
    tot = np.empty(2 * n_each); tot[0::2] = 2 * k - 1; tot[1::2] = 2 * k
    rr = np.empty((reps, 2 * n_each)); rr[:, 0::2] = ra; rr[:, 1::2] = rb
    at, bt = fit(rr, tot)
    # 次の注文：A だけ N_NEXT 個
    kn = np.arange(n_each + 1, n_each + N_NEXT + 1, dtype=float)
    en = kn + share * n_each
    d_true = t_of_e(en, ratio).sum() / DAY_MIN
    p_own = (np.exp(aa)[:, None] * np.power(kn[None, :], ba[:, None])).sum(axis=1) / DAY_MIN
    tn = 2 * n_each + np.arange(1, N_NEXT + 1, dtype=float)
    p_tot = (np.exp(at)[:, None] * np.power(tn[None, :], bt[:, None])).sum(axis=1) / DAY_MIN
    # 交互に続ける場合（確かめ）：A の51〜100個目、B も同じだけ
    k2 = np.arange(n_each + 1, 2 * n_each + 1, dtype=float)
    ea2 = k2 + share * (k2 - 1)
    d_alt_true = t_of_e(ea2, ratio).sum() / DAY_MIN
    p_alt_own = (np.exp(aa)[:, None] * np.power(k2[None, :], ba[:, None])).sum(axis=1) / DAY_MIN
    return dict(k=k, ta=ta, tb=tb, ra=ra, rb=rb, aa=aa, ba=ba, ab=ab, bb=bb, at=at, bt=bt,
                d_true=d_true, p_own=p_own, p_tot=p_tot, d_alt_true=d_alt_true, p_alt_own=p_alt_own)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    R = run(rng, REPS, RATIO, N_EACH, SHARE)
    out = {"base": {
        "true_ratio": RATIO,
        "own_A_fitted_ratio_mean": r(np.mean(2 ** R["ba"]), 4),
        "own_A_ratio_minus_true": r(np.mean(2 ** R["ba"]) - RATIO, 4),
        "own_B_ratio_minus_true": r(np.mean(2 ** R["bb"]) - RATIO, 4),
        "own_A_fitted_ratio_p5": r(np.percentile(2 ** R["ba"], 5), 4),
        "own_A_fitted_ratio_p95": r(np.percentile(2 ** R["ba"], 95), 4),
        "own_B_fitted_ratio_mean": r(np.mean(2 ** R["bb"]), 4),
        "own_B_fitted_ratio_p5": r(np.percentile(2 ** R["bb"], 5), 4),
        "own_B_fitted_ratio_p95": r(np.percentile(2 ** R["bb"], 95), 4),
        "total_fitted_ratio_mean": r(np.mean(2 ** R["bt"]), 4),
        "total_fitted_ratio_p5": r(np.percentile(2 ** R["bt"], 5), 4),
        "total_fitted_ratio_p95": r(np.percentile(2 ** R["bt"], 95), 4),
        "own_A_fitted_first_min_mean": r(np.mean(np.exp(R["aa"])), 2),
        "own_B_fitted_first_min_mean": r(np.mean(np.exp(R["ab"])), 2),
        "true_A_first_min": r(R["ta"][0], 3), "true_B_first_min": r(R["tb"][0], 3),
        "true_A_50th_min": r(R["ta"][-1], 3), "true_B_50th_min": r(R["tb"][-1], 3),
        "true_alone_50th_min": r(t_of_e(N_EACH), 3),
        "true_A_50th_as_alone_unit": r(N_EACH + SHARE * (N_EACH - 1), 1),
        "next_A_only_days_true": r(R["d_true"], 3),
        "next_A_only_own_pred_days_mean": r(R["p_own"].mean(), 3),
        "next_A_only_own_diff_days": r(R["p_own"].mean() - R["d_true"], 3),
        "next_A_only_own_diff_pct": r((R["p_own"].mean() / R["d_true"] - 1) * 100, 2),
        "next_A_only_own_diff_days_p5": r(np.percentile(R["p_own"] - R["d_true"], 5), 3),
        "next_A_only_own_diff_days_p95": r(np.percentile(R["p_own"] - R["d_true"], 95), 3),
        "next_A_only_own_shorter_share_pct": r(np.mean(R["p_own"] < R["d_true"]) * 100, 2),
        "next_A_only_total_pred_days_mean": r(R["p_tot"].mean(), 3),
        "next_A_only_total_diff_pct": r((R["p_tot"].mean() / R["d_true"] - 1) * 100, 2),
        "alt_continue_A_days_true": r(R["d_alt_true"], 3),
        "alt_continue_A_own_diff_pct": r((R["p_alt_own"].mean() / R["d_alt_true"] - 1) * 100, 2),
    }}
    # 品ごとの記録で見た、2倍ごとの本当の割合（式どおり）
    lr = []
    for k0 in [1, 2, 4, 8, 16, 25]:
        k1 = 2 * k0
        _, ea, eb = exper(max(k1, N_EACH), SHARE)
        lr.append({"from_own": k0, "to_own": k1,
                   "A_true_ratio": r(t_of_e(ea[k1 - 1]) / t_of_e(ea[k0 - 1]), 4),
                   "B_true_ratio": r(t_of_e(eb[k1 - 1]) / t_of_e(eb[k0 - 1]), 4),
                   "A_exper_from": r(ea[k0 - 1], 1), "A_exper_to": r(ea[k1 - 1], 1),
                   "B_exper_from": r(eb[k0 - 1], 1), "B_exper_to": r(eb[k1 - 1], 1)})
    pd.DataFrame(lr).to_csv(RES / "own_count_true_ratio.csv", index=False)
    # 確かめ
    grid = []
    for ratio in [0.8, 0.85, 0.9]:
        for n_each in [25, 50, 200]:
            for share in [0.0, 0.25, 0.5, 0.75, 1.0]:
                G = run(rng, GRID_REPS, ratio, n_each, share)
                grid.append({"ratio": ratio, "n_each": n_each, "share": share,
                             "own_A_fitted_ratio": r(np.mean(2 ** G["ba"]), 4),
                             "own_B_fitted_ratio": r(np.mean(2 ** G["bb"]), 4),
                             "total_fitted_ratio": r(np.mean(2 ** G["bt"]), 4),
                             "own_A_fitted_first_min": r(np.mean(np.exp(G["aa"])), 2),
                             "own_B_fitted_first_min": r(np.mean(np.exp(G["ab"])), 2),
                             "next_A_only_own_diff_pct": r((G["p_own"].mean() / G["d_true"] - 1) * 100, 2),
                             "next_A_only_total_diff_pct": r((G["p_tot"].mean() / G["d_true"] - 1) * 100, 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g = grid[grid.share > 0]
    out["grid_summary"] = {
        "cases_all": int(len(grid)), "cases_with_share": int(len(g)), "cases_share0": int((grid.share == 0).sum()),
        "own_A_ratio_minus_true_min": r((g.own_A_fitted_ratio - g.ratio).min(), 4),
        "own_A_ratio_minus_true_max": r((g.own_A_fitted_ratio - g.ratio).max(), 4),
        "own_B_ratio_minus_true_min": r((g.own_B_fitted_ratio - g.ratio).min(), 4),
        "own_B_ratio_minus_true_max": r((g.own_B_fitted_ratio - g.ratio).max(), 4),
        "own_B_first_min_min": r(g.own_B_fitted_first_min.min(), 2), "own_B_first_min_max": r(g.own_B_fitted_first_min.max(), 2),
        "next_A_only_own_diff_pct_min": r(g.next_A_only_own_diff_pct.min(), 2),
        "next_A_only_own_diff_pct_max": r(g.next_A_only_own_diff_pct.max(), 2),
        "next_A_only_total_diff_pct_min": r(g.next_A_only_total_diff_pct.min(), 2),
        "next_A_only_total_diff_pct_max": r(g.next_A_only_total_diff_pct.max(), 2),
        "share0_own_A_ratio_minus_true_abs_max": r((grid[grid.share == 0].own_A_fitted_ratio - grid[grid.share == 0].ratio).abs().max(), 4),
        "share0_next_own_abs_max_pct": r(grid[grid.share == 0].next_A_only_own_diff_pct.abs().max(), 2),
    }
    # データ
    k = R["k"]
    pd.DataFrame({"own_unit": np.repeat(k.astype(int), 2), "item": ["A", "B"] * N_EACH,
                  "order_in_run": np.arange(1, 2 * N_EACH + 1),
                  "true_min": np.round(np.column_stack([R["ta"], R["tb"]]).ravel(), 3),
                  "record_min": np.round(np.column_stack([R["ra"][0], R["rb"][0]]).ravel(), 3)}).to_csv(DATA / "records_run1.csv", index=False)
    out["settings"] = {"first_min": FIRST, "ratio": RATIO, "noise_sd": NOISE, "share": SHARE, "n_each": N_EACH,
                       "next_A_only": N_NEXT, "day_min": DAY_MIN, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED}

    # 図1：品ごとの個数で並べた本当の時間と記録
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(k, R["ra"][0], s=10, color=ORANGE, alpha=0.6, label="品Aの記録（1回目）")
    ax.scatter(k, R["rb"][0], s=10, color=BLUE, alpha=0.6, label="品Bの記録（1回目）")
    ax.plot(k, R["ta"], color=ORANGE, lw=2, label="品Aの本当の時間")
    ax.plot(k, R["tb"], color=BLUE, lw=2, label="品Bの本当の時間")
    ax.plot(k, t_of_e(k), color=INK, lw=1.5, ls=":", label="1つの品だけを作ったとき（2倍ごとに0.8）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_yticks([10, 15, 20, 30, 40, 60]); ax.set_yticklabels(["10", "15", "20", "30", "40", "60"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(9, 80)
    ax.set_xlabel("その品の何個目か（対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("品ごとの個数で並べると、傾きは近く、高さが下がって見える")
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    save(fig, "a1586_own_count.png", SRC)

    # 図2：当てた2倍ごとの割合（基本）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["本当\n（慣れの量で）", "①品Aの個数で", "①品Bの個数で", "②2つ合わせた\n個数で"]
    means = [RATIO, np.mean(2 ** R["ba"]), np.mean(2 ** R["bb"]), np.mean(2 ** R["bt"])]
    lo = [0] + [m - np.percentile(2 ** R[x], 5) for m, x in zip(means[1:], ["ba", "bb", "bt"])]
    hi = [0] + [np.percentile(2 ** R[x], 95) - m for m, x in zip(means[1:], ["ba", "bb", "bt"])]
    ax.bar(range(4), means, color=[INK, ORANGE, BLUE, GREEN], yerr=[lo, hi], capsize=4, ecolor=GRAY)
    for i, v in enumerate(means):
        ax.text(i, v + hi[i] + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("当てた「2倍ごとの割合」")
    ax.set_title("記録から当てた2倍ごとの割合（1万回の平均と5〜95%の幅）")
    save(fig, "a1586_fitted_ratio.png", SRC)

    # 図3：A だけの次の注文の見込みの外れ（確かめ）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    gg = grid[grid.n_each == N_EACH]
    shares = [0.0, 0.25, 0.5, 0.75, 1.0]
    w = 0.26
    for i, (ratio, col) in enumerate([(0.8, ORANGE), (0.85, BLUE), (0.9, GREEN)]):
        v = [float(gg[(gg.ratio == ratio) & (gg.share == s)].next_A_only_own_diff_pct.iloc[0]) for s in shares]
        xs = np.arange(5) + (i - 1) * w
        ax.bar(xs, v, w, color=col, label=f"2倍ごとに{ratio}")
        for xx, vv in zip(xs, v):
            ax.text(xx, vv - 0.3, f"{vv:.2f}", ha="center", va="top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{s:g}" for s in shares])
    ax.set_xlabel("もう片方の品から慣れに入る割合（基本0.5）")
    ax.set_ylabel("①の見込み÷本当−1（%、平均）")
    ax.set_ylim(gg.next_A_only_own_diff_pct.min() * 1.3, 1.5)
    ax.set_title("次にAだけ100個作る日数の、品Aの記録からの見込み（各1,000回）")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "a1586_next_a_only.png", SRC)

    with open(RES / "a1586_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
