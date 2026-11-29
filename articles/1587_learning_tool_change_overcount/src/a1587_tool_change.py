"""1587 50個目で道具を替えて1個の時間が1割短くなると、記録から当てた減り方は、慣れの分をどれだけ大きく見積もるのか
企画66の共通の場：1個目60分、累計が2倍になるごとに8割（n個目＝60×n^(log2 0.8)）、記録の振れ exp(N(0, 0.15))、
1回の注文100個、1日6時間。道具の改善は50個目から1個の時間が1割短くなる。見込みの式は両方の目盛りを対数にした図の直線。1万回。seed 1587
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1587
REPS = 10000
T1 = 60.0
SIGMA = 0.15
NREC = 100          # 当てる記録：1回目の注文の100個
DAYMIN = 360.0      # 1日6時間
SRC = "出典：架空の工房の作業の記録（作成者が置いた減り方と振れからの乱数、seed 1587）"


def true_time(n, rate=0.8, change=50, cut=0.10):
    t = T1 * n ** np.log2(rate)
    if change is not None:
        t = np.where(n >= change, t * (1 - cut), t)
    return t


def fit(n, y):
    """両方の目盛りを対数にした直線：log2(時間) = a + b×log2(個数)（2倍ごとの割合＝2^b）。y は (回, 個数) でもよい"""
    x = np.log2(n)
    xc = x - x.mean()
    ly = np.log2(y)
    b = (ly - ly.mean(axis=-1, keepdims=True)) @ xc / (xc @ xc)
    a = ly.mean(axis=-1) - b * x.mean()
    return a, b


def fit_step(n, y, change):
    """道具を替えた印（change 個目から1）を入れた直線"""
    X = np.column_stack([np.ones(len(n)), np.log2(n), (n >= change).astype(float)])
    coef, *_ = np.linalg.lstsq(X, np.log2(y).T, rcond=None)
    return coef  # (3, 回)


def pred(a, b, m):
    return 2.0 ** (a + b * np.log2(m))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n = np.arange(1, NREC + 1, dtype=float)
    noise = np.exp(rng.normal(0, SIGMA, size=(REPS, NREC)))
    rec_tool = true_time(n) * noise                   # 道具を替えた記録
    rec_none = true_time(n, change=None) * noise      # 替えなかった記録（同じ振れ）
    a_t, b_t = fit(n, rec_tool)
    a_n, b_n = fit(n, rec_none)
    rate_t, rate_n = 2 ** b_t, 2 ** b_n
    coef = fit_step(n, rec_tool, 50)
    rate_s, cut_s = 2 ** coef[1], 1 - 2.0 ** coef[2]

    # 雑音なしの記録に当てた値（作りどおり）
    a0, b0 = fit(n, true_time(n))
    rate0 = 2 ** b0

    def q(v, p):
        return float(np.percentile(v, p))

    def summ(r):
        return {"mean": round(float(r.mean()), 4), "median": round(q(r, 50), 4), "p5": round(q(r, 5), 4), "p95": round(q(r, 95), 4),
                "reduction_mean_pct": round(float((1 - r).mean()) * 100, 2)}

    # 先の見込み（次の注文の101〜200個目、200個目・400個目）
    m2 = np.arange(101, 201, dtype=float)
    true_next = true_time(m2).sum()
    pred_next_t = pred(a_t[:, None], b_t[:, None], m2[None, :]).sum(axis=1)
    pred_next_s = (2.0 ** (coef[0][:, None] + coef[1][:, None] * np.log2(m2)[None, :] + coef[2][:, None])).sum(axis=1)
    out_pred = {}
    for m in (200, 400):
        tm = float(true_time(np.array([m]))[0])
        pt = pred(a_t, b_t, m)
        out_pred[str(m)] = {"true_min": round(tm, 3), "pred_mean_min": round(float(pt.mean()), 3),
                            "pred_over_true_mean": round(float((pt / tm).mean()), 4),
                            "pred_over_true_p5": round(q(pt / tm, 5), 4), "pred_over_true_p95": round(q(pt / tm, 95), 4),
                            "pred_over_true_noisefree": round(float(pred(a0, b0, m) / tm), 4)}

    # 慣れだけで説明した分：1個目→100個目の減り
    learn_drop_true = 1 - 100 ** np.log2(0.8)               # 慣れだけの減り（作りどおり）
    total_drop_true = 1 - 0.9 * 100 ** np.log2(0.8)         # 慣れ＋道具
    learn_drop_fit0 = 1 - 100 ** b0                          # 当てた式が慣れとして読む減り（雑音なし）

    main_res = {
        "setting": {"t1_min": T1, "rate": 0.8, "sigma": SIGMA, "records": NREC, "change_at": 50, "cut": 0.10, "reps": REPS, "seed": SEED},
        "tool_change_fit": summ(rate_t),
        "no_change_fit": summ(rate_n),
        "step_flag_fit": {**summ(rate_s), "cut_mean_pct": round(float(cut_s.mean()) * 100, 2),
                          "cut_p5_pct": round(q(cut_s, 5) * 100, 2), "cut_p95_pct": round(q(cut_s, 95) * 100, 2)},
        "noisefree": {"rate_tool_change": round(float(rate0), 4), "reduction_pct": round(float(1 - rate0) * 100, 2),
                      "reduction_over_true": round(float((1 - rate0) / 0.2), 4),
                      "learn_drop_1to100_true_pct": round(float(learn_drop_true) * 100, 2),
                      "total_drop_1to100_true_pct": round(float(total_drop_true) * 100, 2),
                      "learn_drop_1to100_fit_pct": round(float(learn_drop_fit0) * 100, 2)},
        "share_rate_below_0_8": {"tool_change": round(float((rate_t < 0.8).mean()) * 100, 2),
                                 "no_change": round(float((rate_n < 0.8).mean()) * 100, 2)},
        "share_tool_below_no_change_same_noise": round(float((rate_t < rate_n).mean()) * 100, 2),
        "pred_point": out_pred,
        "next_order_101_200": {"true_days": round(float(true_next / DAYMIN), 3),
                               "pred_days_mean": round(float(pred_next_t.mean() / DAYMIN), 3),
                               "pred_minus_true_days_mean": round(float((pred_next_t - true_next).mean() / DAYMIN), 3),
                               "pred_minus_true_days_p5": round(q(pred_next_t - true_next, 5) / DAYMIN, 3),
                               "pred_minus_true_days_p95": round(q(pred_next_t - true_next, 95) / DAYMIN, 3),
                               "step_flag_pred_days_mean": round(float(pred_next_s.mean() / DAYMIN), 3)},
    }

    # 置き方を変えた確かめ（雑音なしの記録に当てた値＝1万回の平均の傾きと同じ。作りどおり）
    rows = []
    for rate in (0.8, 0.85, 0.9):
        for change in (20, 50, 80):
            for cut in (0.05, 0.10, 0.20):
                _, bb = fit(n, true_time(n, rate, change, cut))
                r = 2 ** bb
                rows.append({"true_rate": rate, "change_at": change, "cut_pct": int(cut * 100), "records": NREC,
                             "fitted_rate": round(float(r), 4), "fitted_reduction_pct": round(float(1 - r) * 100, 2),
                             "true_reduction_pct": round((1 - rate) * 100, 2),
                             "reduction_ratio": round(float((1 - r) / (1 - rate)), 4)})
    for nrec in (60, 100, 200):
        nn = np.arange(1, nrec + 1, dtype=float)
        _, bb = fit(nn, true_time(nn))
        r = 2 ** bb
        rows.append({"true_rate": 0.8, "change_at": 50, "cut_pct": 10, "records": nrec,
                     "fitted_rate": round(float(r), 4), "fitted_reduction_pct": round(float(1 - r) * 100, 2),
                     "true_reduction_pct": 20.0, "reduction_ratio": round(float((1 - r) / 0.2), 4)})
    grid = pd.DataFrame(rows).drop_duplicates()
    grid.to_csv(RES / "grid_noisefree.csv", index=False)

    # 当てた割合を、次の新しい品（1個目60分、道具の改善はもうない）の100個に使ったとき
    nn100 = np.arange(1, 101, dtype=float)
    true_new = (T1 * nn100 ** np.log2(0.8)).sum()
    est_new = (T1 * nn100[None, :] ** b_t[:, None]).sum(axis=1)
    est_new0 = (T1 * nn100 ** b0).sum()
    main_res["new_item_100"] = {"true_days": round(float(true_new / DAYMIN), 3),
                                "est_days_mean": round(float(est_new.mean() / DAYMIN), 3),
                                "est_minus_true_days_mean": round(float((est_new - true_new).mean() / DAYMIN), 3),
                                "est_minus_true_days_p5": round(q(est_new - true_new, 5) / DAYMIN, 3),
                                "est_minus_true_days_p95": round(q(est_new - true_new, 95) / DAYMIN, 3),
                                "est_over_true_mean": round(float((est_new / true_new).mean()), 4),
                                "est_over_true_noisefree": round(float(est_new0 / true_new), 4),
                                "share_est_shorter": round(float((est_new < true_new).mean()) * 100, 2)}

    # 1万回で、平均の傾きが雑音なしの値に合うかの確かめ
    main_res["check_mean_slope_vs_noisefree"] = {"mean_b": round(float(b_t.mean()), 5), "noisefree_b": round(float(b0), 5)}
    main_res["example_rep1_fitted_rate"] = round(float(rate_t[0]), 3)

    dist = pd.DataFrame({"rate_tool_change": np.round(rate_t, 5), "rate_no_change": np.round(rate_n, 5), "rate_step_flag": np.round(rate_s, 5)})
    dist.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_csv(RES / "fitted_rate_summary.csv")

    # データ：最初の100回の記録
    k = 100
    pd.DataFrame({"rep": np.repeat(np.arange(1, k + 1), NREC), "n": np.tile(n.astype(int), k),
                  "true_min": np.round(np.tile(true_time(n), k), 3),
                  "record_min": np.round(rec_tool[:k].ravel(), 3)}).to_csv(DATA / "records_first100reps.csv", index=False)

    # 図1：1回分の記録と直線
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(n, rec_tool[0], s=12, color=GRAY, label="記録（1回分）")
    ax.plot(n, true_time(n, change=None), color=GREEN, lw=1.6, label="慣れだけの本当の時間（2倍ごとに8割）")
    ax.plot(n, true_time(n), color=INK, lw=1.2, ls="--", label="本当の時間（50個目から1割短い）")
    ax.plot(n, pred(a_t[0], b_t[0], n), color=ORANGE, lw=1.8, label=f"記録に当てた直線（2倍ごとに{rate_t[0]:.3f}）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30, 40, 60]); ax.set_yticklabels(["8", "10", "15", "20", "30", "40", "60"])
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("作った数の累計（個目、対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("道具を替えた段差も、直線の傾きに入る（1回分の例）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1587_example_fit.png", SRC)

    # 図2：当てた割合の分かれ方
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.linspace(0.74, 0.86, 61)
    ax.hist(rate_n, bins=bins, color=LIGHT, label="道具を替えなかった記録")
    ax.hist(rate_t, bins=bins, color=ORANGE, alpha=0.7, label="50個目で道具を替えた記録")
    ax.axvline(0.8, color=INK, lw=1, ls="--")
    ax.text(0.8, ax.get_ylim()[1] * 0.95, " 本当の慣れ 0.8", fontsize=9, va="top")
    ax.set_xlabel("記録から当てた「2倍ごとに何割」"); ax.set_ylabel("回数（1万回のうち）")
    ax.set_title("100個の記録から当てた割合の分かれ方（1万回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1587_rate_hist.png", SRC)

    # 図3：替えた個目と短くなった割合ごとの、当てた減り（2倍ごと）
    g = grid[(grid.true_rate == 0.8) & (grid.records == NREC)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    w = 0.25
    for i, cut in enumerate((5, 10, 20)):
        s = g[g.cut_pct == cut].sort_values("change_at")
        ax.bar(np.arange(3) + (i - 1) * w, s.fitted_reduction_pct, w, color=[LIGHT, BLUE, INK][i], label=f"{cut}%短くなる")
        for xx, v in zip(np.arange(3) + (i - 1) * w, s.fitted_reduction_pct):
            ax.text(xx, v + 0.2, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(20, color=ORANGE, lw=1.2, ls="--", label="本当の慣れ 20%")
    ax.set_xticks(range(3)); ax.set_xticklabels(["20個目で替える", "50個目で替える", "80個目で替える"])
    ax.set_ylim(0, 32)
    ax.set_ylabel("当てた式の「2倍ごとに減る割合」（%）")
    ax.set_title("道具の改善の大きさと時期ごとの、当てた減り（雑音なし、100個）")
    ax.legend(fontsize=9, frameon=False, loc="upper left", ncol=4)
    save(fig, "a1587_grid_bars.png", SRC)

    main_res["run_sec"] = round(time.time() - t0, 1)
    sec = main_res.pop("run_sec")
    (RES / "a1587_main.json").write_text(json.dumps(main_res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(grid.to_string())
    print("sec", sec)


if __name__ == "__main__":
    main()
