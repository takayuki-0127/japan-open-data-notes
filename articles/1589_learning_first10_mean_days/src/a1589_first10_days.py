"""1589 100個の注文の日数を「最初の10個の平均の時間×100個」で見込むと、慣れを入れた見込みより何日長く出るのか
企画66の共通の場：1個目60分、累計が2倍になるごとに8割（n個目＝60×n^(log2 0.8)）、記録の振れ exp(N(0, 0.15))、
1回の注文100個、1日に作業する時間6時間。1万回。seed 1589
慣れを入れた見込み：「2倍ごとに8割」の形を決めたまま、最初の10個の記録の平均に合わせて高さを決め、1〜100個目を足す
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1589
REPS = 10000
T1 = 60.0
SIGMA = 0.15
ORDER = 100
K = 10
DAYMIN = 360.0
SRC = "出典：架空の工房の作業の記録（作成者が置いた減り方と振れからの乱数、seed 1589）"


def curve(n, rate):
    return n ** np.log2(rate)


def estimates(first_mean, rate_assumed, k, order):
    """最初の k 個の平均から、①平均×個数 と ②慣れを入れた見込み（形は rate_assumed、高さは最初の k 個の平均に合わせる）"""
    nk = np.arange(1, k + 1, dtype=float)
    no = np.arange(1, order + 1, dtype=float)
    flat = first_mean * order
    scale = first_mean / curve(nk, rate_assumed).mean()
    learn = scale * curve(no, rate_assumed).sum()
    return flat, learn


def q(v, p):
    return float(np.percentile(v, p))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n = np.arange(1, ORDER + 1, dtype=float)
    true = T1 * curve(n, 0.8)
    rec = true * np.exp(rng.normal(0, SIGMA, size=(REPS, ORDER)))
    actual = rec.sum(axis=1)
    m10 = rec[:, :K].mean(axis=1)
    flat, learn = estimates(m10, 0.8, K, ORDER)

    # 雑音なし（作りどおり）
    m10_0 = true[:K].mean()
    flat0, learn0 = estimates(m10_0, 0.8, K, ORDER)
    res = {
        "setting": {"t1_min": T1, "rate": 0.8, "sigma": SIGMA, "order": ORDER, "first_k": K, "day_min": DAYMIN, "reps": REPS, "seed": SEED},
        "noisefree": {
            "first10_mean_min": round(float(m10_0), 3), "time_100th_min": round(float(true[-1]), 3),
            "flat_days": round(float(flat0 / DAYMIN), 3), "learn_days": round(float(learn0 / DAYMIN), 3),
            "true_days": round(float(true.sum() / DAYMIN), 3),
            "flat_minus_learn_days": round(float((flat0 - learn0) / DAYMIN), 3),
            "flat_over_true": round(float(flat0 / true.sum()), 4),
            "mean_time_1_100_min": round(float(true.mean()), 3),
            "rest_11_100_flat_days": round(float(m10_0 * (ORDER - K) / DAYMIN), 3),
            "rest_11_100_true_days": round(float(true[K:].sum() / DAYMIN), 3),
        },
        "sim": {
            "actual_days_mean": round(float(actual.mean() / DAYMIN), 3),
            "actual_days_p5": round(q(actual, 5) / DAYMIN, 3), "actual_days_p95": round(q(actual, 95) / DAYMIN, 3),
            "flat_days_mean": round(float(flat.mean() / DAYMIN), 3),
            "flat_days_p5": round(q(flat, 5) / DAYMIN, 3), "flat_days_p95": round(q(flat, 95) / DAYMIN, 3),
            "learn_days_mean": round(float(learn.mean() / DAYMIN), 3),
            "learn_days_p5": round(q(learn, 5) / DAYMIN, 3), "learn_days_p95": round(q(learn, 95) / DAYMIN, 3),
            "flat_minus_learn_days_mean": round(float((flat - learn).mean() / DAYMIN), 3),
            "flat_minus_learn_days_p5": round(q(flat - learn, 5) / DAYMIN, 3),
            "flat_minus_learn_days_p95": round(q(flat - learn, 95) / DAYMIN, 3),
            "flat_minus_actual_days_mean": round(float((flat - actual).mean() / DAYMIN), 3),
            "flat_minus_actual_days_p5": round(q(flat - actual, 5) / DAYMIN, 3),
            "flat_minus_actual_days_p95": round(q(flat - actual, 95) / DAYMIN, 3),
            "learn_minus_actual_days_mean": round(float((learn - actual).mean() / DAYMIN), 3),
            "learn_minus_actual_days_p5": round(q(learn - actual, 5) / DAYMIN, 3),
            "learn_minus_actual_days_p95": round(q(learn - actual, 95) / DAYMIN, 3),
            "flat_over_actual_mean": round(float((flat / actual).mean()), 4),
            "share_flat_longer_than_actual_pct": round(float((flat > actual).mean()) * 100, 2),
            "share_flat_over_1_5x_actual_pct": round(float((flat > 1.5 * actual).mean()) * 100, 2),
            "share_learn_within_10pct_pct": round(float((np.abs(learn / actual - 1) <= 0.10).mean()) * 100, 2),
            "share_flat_within_10pct_pct": round(float((np.abs(flat / actual - 1) <= 0.10).mean()) * 100, 2),
        },
    }

    # 置き方を変えた確かめ（雑音なし、作りどおり）
    rows = []
    for rate in (0.8, 0.85, 0.9):
        for order in (25, 100, 400):
            for k in (5, 10, 20):
                nn = np.arange(1, order + 1, dtype=float)
                tt = T1 * curve(nn, rate)
                mk = tt[:k].mean()
                for assumed in (0.8, 0.85, 0.9):
                    if (order != 100 or k != 10) and assumed != rate:
                        continue
                    f, l = estimates(mk, assumed, k, order)
                    rows.append({"true_rate": rate, "order": order, "first_k": k, "assumed_rate": assumed,
                                 "true_days": round(float(tt.sum() / DAYMIN), 3), "flat_days": round(float(f / DAYMIN), 3),
                                 "learn_days": round(float(l / DAYMIN), 3),
                                 "flat_minus_true_days": round(float((f - tt.sum()) / DAYMIN), 3) + 0.0,
                                 "learn_minus_true_days": round(float((l - tt.sum()) / DAYMIN), 3) + 0.0,
                                 "flat_over_true": round(float(f / tt.sum()), 4), "learn_over_true": round(float(l / tt.sum()), 4)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid_noisefree.csv", index=False)

    # 振れを0.3にした確かめ（1万回）
    rec3 = true * np.exp(rng.normal(0, 0.3, size=(REPS, ORDER)))
    act3 = rec3.sum(axis=1)
    f3, l3 = estimates(rec3[:, :K].mean(axis=1), 0.8, K, ORDER)
    res["sim_sigma_0_3"] = {"flat_minus_learn_days_mean": round(float((f3 - l3).mean() / DAYMIN), 3),
                            "flat_minus_actual_days_mean": round(float((f3 - act3).mean() / DAYMIN), 3),
                            "flat_minus_actual_days_p5": round(q(f3 - act3, 5) / DAYMIN, 3),
                            "flat_minus_actual_days_p95": round(q(f3 - act3, 95) / DAYMIN, 3),
                            "share_flat_longer_than_actual_pct": round(float((f3 > act3).mean()) * 100, 2),
                            "learn_minus_actual_days_p5": round(q(l3 - act3, 5) / DAYMIN, 3),
                            "learn_minus_actual_days_p95": round(q(l3 - act3, 95) / DAYMIN, 3)}

    pd.DataFrame({"actual_days": np.round(actual / DAYMIN, 4), "flat_days": np.round(flat / DAYMIN, 4),
                  "learn_days": np.round(learn / DAYMIN, 4)}).describe(percentiles=[0.05, 0.5, 0.95]).round(4).to_csv(RES / "days_summary.csv")

    # データ：最初の100回の記録
    k = 100
    pd.DataFrame({"rep": np.repeat(np.arange(1, k + 1), ORDER), "n": np.tile(n.astype(int), k),
                  "true_min": np.round(np.tile(true, k), 3), "record_min": np.round(rec[:k].ravel(), 3)}).to_csv(
        DATA / "records_first100reps.csv", index=False)

    # 図1：累計の日数（雑音なし）
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(n, np.cumsum(true) / DAYMIN, color=INK, lw=2, label="本当の累計（2倍ごとに8割）＝慣れを入れた見込み")
    ax.plot(n, n * m10_0 / DAYMIN, color=ORANGE, lw=2, ls="--", label=f"最初の10個の平均（{m10_0:.3f}分）×個数")
    ax.scatter([ORDER, ORDER], [flat0 / DAYMIN, true.sum() / DAYMIN], color=[ORANGE, INK], zorder=3)
    ax.text(ORDER - 2, flat0 / DAYMIN, f"{flat0 / DAYMIN:.3f}日", ha="right", va="bottom", fontsize=9, color=ORANGE)
    ax.text(ORDER, true.sum() / DAYMIN - 0.35, f"{true.sum() / DAYMIN:.3f}日", ha="center", va="top", fontsize=9, color=INK)
    ax.set_xlim(0, 105); ax.set_ylim(0, None)
    ax.set_xlabel("作った数（個）"); ax.set_ylabel("累計の日数（1日6時間）")
    ax.set_title("100個までの累計の日数（雑音なし、作りどおり）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1589_cumulative_days.png", SRC)

    # 図2：1万回の見込みと実際の日数
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.linspace(4, 14, 101)
    ax.hist(actual / DAYMIN, bins=bins, color=GRAY, alpha=0.8, label="実際の日数（記録の合計）")
    ax.hist(learn / DAYMIN, bins=bins, color=BLUE, alpha=0.55, label="慣れを入れた見込み")
    ax.hist(flat / DAYMIN, bins=bins, color=ORANGE, alpha=0.7, label="最初の10個の平均×100個")
    ax.set_xlabel("100個の日数（1日6時間）"); ax.set_ylabel("回数（1万回のうち）")
    ax.set_title("100個の日数の見込みと実際（1万回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1589_days_hist.png", SRC)

    # 図3：注文の大きさと減り方ごとの、長く出る日数（雑音なし）
    g = grid[(grid.first_k == 10) & (grid.assumed_rate == grid.true_rate)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    w = 0.25
    for i, rate in enumerate((0.8, 0.85, 0.9)):
        s = g[g.true_rate == rate].sort_values("order")
        xs = np.arange(3) + (i - 1) * w
        ax.bar(xs, s.flat_minus_true_days, w, color=[INK, BLUE, LIGHT][i], label=f"2倍ごとに{rate}")
        for xx, v in zip(xs, s.flat_minus_true_days):
            ax.text(xx, v + 0.3, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["25個の注文", "100個の注文", "400個の注文"])
    ax.set_ylim(0, None)
    ax.set_ylabel("平均×個数の見込み − 本当の日数（日）")
    ax.set_title("最初の10個の平均×個数が長く出る日数（雑音なし、作りどおり）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a1589_extra_days_bars.png", SRC)

    (RES / "a1589_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
