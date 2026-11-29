"""A1585 次の注文まで4週あくと、戻った分を入れずに前の終わりの速さで見込んだ日数は、どれだけ短く出るのか

共通の場（企画66）：架空の工房の1つの持ち場で、名前を付けない木の小物をくり返し作る記録。
本当の1個の時間：1個目60分。作った数の累計が2倍になるごとに8割（n個目＝60×n^(log2 0.8)分）。下限なし。
記録の振れ：1個ごとに 本当の時間×exp(平均0・標準偏差0.15 の正規の乱数)。注文は1回100個、1日の作業は6時間。
作らない間：4週あくと、慣れの分の一部が戻る（累計の個数が見かけ上半分になったのと同じ速さに戻る）。
  1回目の100個のあと4週あけて2回目の100個を作ると、2回目の j 個目の本当の時間は 50＋j 個目と同じ。
見込み：1回目の100個の記録に、両方の目盛りを対数にした図の直線を当てはめて決める。
  ①戻った分を入れない：101〜200個目として足す（前の終わりの速さから続けて慣れる）
  ②前の終わりの速さのまま：1回目の最後の10個の記録の平均×100個
  ③戻った分を入れる：51〜150個目として足す
くり返し各1万回。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1585
FIRST = 60.0
RATIO = 0.8
NOISE = 0.15
N1 = 100
N2 = 100
KEEP = 0.5
DAY_MIN = 360.0
REPS = 10000
GRID_REPS = 1000
LAST_K = 10
SRC = "出典：架空の工房の作業の記録（作成者が置いた1個の時間と乱数、seed 1585）"


def true_time(n, ratio=RATIO):
    return FIRST * np.power(np.asarray(n, dtype=float), np.log2(ratio))


def r(x, k=2):
    return float(round(float(x), k))


def fit(rec, n):
    x = np.log(n)
    X = np.c_[np.ones_like(x), x]
    a, b = np.linalg.lstsq(X, np.log(rec).T, rcond=None)[0]
    return a, b


def run(rng, reps, ratio, n1, keep, noise=NOISE):
    n = np.arange(1, n1 + 1, dtype=float)
    rec = true_time(n, ratio) * np.exp(noise * rng.standard_normal((reps, n1)))
    a, b = fit(rec, n)
    start = n1 * keep
    j = np.arange(1, N2 + 1, dtype=float)
    true2 = true_time(start + j, ratio)
    cont_units = n1 + j
    ret_units = start + j
    p_cont = np.exp(a)[:, None] * np.power(cont_units[None, :], b[:, None])
    p_ret = np.exp(a)[:, None] * np.power(ret_units[None, :], b[:, None])
    flat = rec[:, -LAST_K:].mean(axis=1)
    d_true = true2.sum() / DAY_MIN
    d_cont = p_cont.sum(axis=1) / DAY_MIN
    d_flat = flat * N2 / DAY_MIN
    d_ret = p_ret.sum(axis=1) / DAY_MIN
    return dict(rec=rec, a=a, b=b, true2=true2, p_cont=p_cont, p_ret=p_ret, flat=flat,
                d_true=d_true, d_cont=d_cont, d_flat=d_flat, d_ret=d_ret)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    R = run(rng, REPS, RATIO, N1, KEEP)
    dt = R["d_true"]
    out = {"base": {
        "days_true": r(dt, 3),
        "days_true_no_gap": r(true_time(np.arange(N1 + 1, N1 + N2 + 1)).sum() / DAY_MIN, 3),
    }}
    for key, lab in [("d_cont", "continue"), ("d_flat", "flat_end"), ("d_ret", "with_return")]:
        d = R[key]
        out["base"][f"{lab}_days_mean"] = r(d.mean(), 3)
        out["base"][f"{lab}_diff_days_mean"] = r(d.mean() - dt, 3)
        out["base"][f"{lab}_diff_pct_mean"] = r((d.mean() / dt - 1) * 100, 2)
        out["base"][f"{lab}_diff_days_p5"] = r(np.percentile(d - dt, 5), 3)
        out["base"][f"{lab}_diff_days_p95"] = r(np.percentile(d - dt, 95), 3)
        out["base"][f"{lab}_shorter_share_pct"] = r(np.mean(d < dt) * 100, 2)
    j = np.arange(1, N2 + 1)
    out["base"]["true_end_of_first_min"] = r(true_time(N1), 3)
    out["base"]["true_second_first_unit_min"] = r(R["true2"][0], 3)
    out["base"]["second_first_unit_vs_end_pct"] = r((R["true2"][0] / true_time(N1) - 1) * 100, 2)
    out["base"]["cont_first_unit_pred_mean_min"] = r(R["p_cont"][:, 0].mean(), 3)
    out["base"]["second_unit_back_to_end_speed"] = int(j[np.argmax(R["true2"] <= true_time(N1) + 1e-9)])
    out["base"]["fitted_ratio_mean"] = r(np.mean(2 ** R["b"]), 4)
    out["base"]["flat_end_min_mean"] = r(R["flat"].mean(), 3)
    # 前半・後半の50個に分けた外れ（①）
    half = []
    for lo, hi in [(1, 25), (26, 50), (51, 75), (76, 100)]:
        sl = slice(lo - 1, hi)
        tsum = R["true2"][sl].sum() / 60
        csum = R["p_cont"][:, sl].sum(axis=1).mean() / 60
        half.append({"units": f"{lo}-{hi}", "true_hours": r(tsum, 3), "continue_pred_hours_mean": r(csum, 3),
                     "diff_hours": r(csum - tsum, 3), "diff_pct": r((csum / tsum - 1) * 100, 2)})
    pd.DataFrame(half).to_csv(RES / "by_quarter.csv", index=False)
    # 1個ごと
    pd.DataFrame({"second_unit": j, "true_min": np.round(R["true2"], 3),
                  "continue_pred_mean_min": np.round(R["p_cont"].mean(axis=0), 3),
                  "with_return_pred_mean_min": np.round(R["p_ret"].mean(axis=0), 3),
                  "flat_end_mean_min": np.round(np.full(N2, R["flat"].mean()), 3)}).to_csv(RES / "by_unit.csv", index=False)
    # 確かめ
    grid = []
    for ratio in [0.8, 0.85, 0.9]:
        for n1 in [25, 100, 400]:
            for keep in [1.0, 0.75, 0.5, 0.25]:
                G = run(rng, GRID_REPS, ratio, n1, keep)
                d = G["d_true"]
                grid.append({"ratio": ratio, "first_order": n1, "keep_share": keep, "days_true": r(d, 3),
                             "continue_diff_pct": r((G["d_cont"].mean() / d - 1) * 100, 2),
                             "continue_diff_days": r(G["d_cont"].mean() - d, 3),
                             "flat_end_diff_pct": r((G["d_flat"].mean() / d - 1) * 100, 2),
                             "with_return_diff_pct": r((G["d_ret"].mean() / d - 1) * 100, 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g = grid[grid.keep_share < 1]
    g0 = grid[grid.keep_share == 1]
    out["grid_summary"] = {
        "cases_all": int(len(grid)), "cases_with_loss": int(len(g)), "cases_no_loss": int(len(g0)),
        "continue_diff_pct_min": r(g.continue_diff_pct.min(), 2), "continue_diff_pct_max": r(g.continue_diff_pct.max(), 2),
        "continue_diff_days_min": r(g.continue_diff_days.min(), 3), "continue_diff_days_max": r(g.continue_diff_days.max(), 3),
        "flat_end_diff_pct_min": r(g.flat_end_diff_pct.min(), 2), "flat_end_diff_pct_max": r(g.flat_end_diff_pct.max(), 2),
        "no_loss_continue_abs_max_pct": r(g0.continue_diff_pct.abs().max(), 2),
        "no_loss_flat_end_min_pct": r(g0.flat_end_diff_pct.min(), 2), "no_loss_flat_end_max_pct": r(g0.flat_end_diff_pct.max(), 2),
        "with_return_abs_max_pct": r(grid.with_return_diff_pct.abs().max(), 2),
    }
    # データ
    pd.DataFrame({"unit": np.arange(1, N1 + 1), "true_min": np.round(true_time(np.arange(1, N1 + 1)), 3),
                  "record_min": np.round(R["rec"][0], 3)}).to_csv(DATA / "first_order_records_run1.csv", index=False)
    out["settings"] = {"first_min": FIRST, "ratio": RATIO, "noise_sd": NOISE, "first_order": N1, "second_order": N2,
                       "keep_share_after_4weeks": KEEP, "last_k_for_flat": LAST_K, "day_min": DAY_MIN,
                       "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED}

    # 図1：2回目の1個ごとの時間
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(j, R["true2"], color=INK, lw=2, label="本当（4週で半分戻る＝51〜150個目と同じ）")
    ax.plot(j, R["p_cont"].mean(axis=0), color=ORANGE, lw=2, ls="--", label="①戻りを入れない（101〜200個目として）")
    ax.plot(j, np.full(N2, R["flat"].mean()), color=BLUE, lw=1.5, ls=":", label="②前の最後の10個の平均のまま")
    ax.set_ylim(0, 20)
    ax.set_xlabel("2回目の注文の何個目か"); ax.set_ylabel("1個の時間（分、1万回の平均）")
    ax.set_title("2回目の初めほど、戻りを入れない見込みとの差が大きい")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "a1585_second_order_units.png", SRC)

    # 図2：日数
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["本当", "①戻りを\n入れない", "②前の終わりの\n速さのまま", "③戻りを\n入れる"]
    vals = [dt, R["d_cont"].mean(), R["d_flat"].mean(), R["d_ret"].mean()]
    lo = [0, *(np.mean(R[k]) - np.percentile(R[k], 5) for k in ["d_cont", "d_flat", "d_ret"])]
    hi = [0, *(np.percentile(R[k], 95) - np.mean(R[k]) for k in ["d_cont", "d_flat", "d_ret"])]
    cols = [INK, ORANGE, BLUE, GREEN]
    ax.bar(range(4), vals, color=cols, yerr=[lo, hi], capsize=4, ecolor=GRAY)
    for i, v in enumerate(vals):
        ax.text(i, v + hi[i] + 0.08, f"{v:.3f}日", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("2回目の100個にかかる日数（1日6時間）")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("2回目の100個の日数の見込み（1万回の平均と5〜95%の幅）")
    save(fig, "a1585_days.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    gg = grid[grid.first_order == 100]
    keeps = [1.0, 0.75, 0.5, 0.25]
    w = 0.26
    for i, (ratio, col) in enumerate([(0.8, ORANGE), (0.85, BLUE), (0.9, GREEN)]):
        v = [float(gg[(gg.ratio == ratio) & (gg.keep_share == k)].continue_diff_pct.iloc[0]) for k in keeps]
        xs = np.arange(4) + (i - 1) * w
        ax.bar(xs, v, w, color=col, label=f"2倍ごとに{ratio}")
        for xx, vv in zip(xs, v):
            ax.text(xx, vv - 0.4, f"{vv:.2f}", ha="center", va="top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["戻らない\n（100個のまま）", "75個に戻る", "50個に戻る\n（基本）", "25個に戻る"], fontsize=9)
    ax.set_ylabel("①の日数÷本当−1（%、平均）")
    ax.set_ylim(gg.continue_diff_pct.min() * 1.25, 2)
    ax.set_title("戻る量が大きいほど、①は短く出る（1回目100個、各1,000回）")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "a1585_grid.png", SRC)

    with open(RES / "a1585_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
