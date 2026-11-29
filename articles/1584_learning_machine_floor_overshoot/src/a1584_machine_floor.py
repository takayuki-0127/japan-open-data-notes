"""A1584 機械にかかる時間が減らない分としてまざっていると、「2倍ごとに8割」の式はどこから合わなくなり、
合わないまま伸ばすと何個目でどれだけ短く見込むのか

共通の場（企画66）：架空の工房の1つの持ち場で、名前を付けない木の小物をくり返し作る記録。
本当の1個の時間：この場面だけ、60分のうち15分は機械にかかる時間で減らず、残りの45分だけが
作った数の累計が2倍になるごとに8割になる（n個目＝15＋45×n^(log2 0.8) 分）。
記録の振れ：1個ごとに 本当の時間×exp(平均0・標準偏差0.15 の正規の乱数)。注文は1回100個、1日の作業は6時間。
見込みの式：最初の100個の記録に、両方の目盛りを対数にした図の直線を当てはめて決める（ずれの2乗の合計が最小の直線）。
比べ：減らない分のない共通の場の基本（n個目＝60×n^(log2 0.8)）。くり返し各1万回。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1584
FIRST = 60.0
MACHINE = 15.0
RATIO = 0.8
NOISE = 0.15
N_ORDER = 100
DAY_MIN = 360.0
REPS = 10000
GRID_REPS = 1000
SRC = "出典：架空の工房の作業の記録（作成者が置いた1個の時間と乱数、seed 1584）"
UNITS = [1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 400, 600, 800, 1000]
FAR = 1000


def true_time(n, machine=MACHINE, ratio=RATIO):
    return machine + (FIRST - machine) * np.power(n, np.log2(ratio))


def fit_lines(rec, n):
    """各行の記録に log(時間)＝a＋b log(n) を当てはめる。a, b, 曲がりの項の t 値を返す"""
    x = np.log(n)
    X = np.c_[np.ones_like(x), x]
    coef = np.linalg.lstsq(X, np.log(rec).T, rcond=None)[0]
    X2 = np.c_[np.ones_like(x), x, (x - x.mean()) ** 2]
    c2, res, _, _ = np.linalg.lstsq(X2, np.log(rec).T, rcond=None)
    dof = len(n) - 3
    s2 = res / dof
    cov = np.linalg.inv(X2.T @ X2)
    t_curve = c2[2] / np.sqrt(s2 * cov[2, 2])
    return coef[0], coef[1], t_curve


def run(rng, reps, machine, ratio, noise, fit_to):
    n = np.arange(1, fit_to + 1, dtype=float)
    rec = true_time(n, machine, ratio) * np.exp(noise * rng.standard_normal((reps, fit_to)))
    a, b, t_curve = fit_lines(rec, n)
    return rec, a, b, t_curve


def pred(a, b, m):
    m = np.asarray(m, dtype=float)
    return np.exp(a)[:, None] * np.power(m[None, :], b[:, None])


def r(x, k=2):
    return float(round(float(x), k))


def summarize(a, b, machine, ratio):
    far = np.arange(1, FAR + 1, dtype=float)
    P = pred(a, b, far)
    Tt = true_time(far, machine, ratio)
    short = (P / Tt - 1) * 100
    nxt = np.arange(N_ORDER + 1, 2 * N_ORDER + 1)
    days_true = true_time(nxt.astype(float), machine, ratio).sum() / DAY_MIN
    days_pred = P[:, nxt - 1].sum(axis=1) / DAY_MIN
    nxt3 = np.arange(N_ORDER + 1, 4 * N_ORDER + 1)
    days_true3 = true_time(nxt3.astype(float), machine, ratio).sum() / DAY_MIN
    days_pred3 = P[:, nxt3 - 1].sum(axis=1) / DAY_MIN
    return far, P, Tt, short, days_true, days_pred, days_true3, days_pred3


def first_below(short_row_mean, far, th):
    idx = np.where((far > N_ORDER) & (short_row_mean <= -th))[0]
    return int(far[idx[0]]) if len(idx) else None


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}
    cases = {}
    for name, machine in [("floor", MACHINE), ("control", 0.0)]:
        rec, a, b, tc = run(rng, REPS, machine, RATIO, NOISE, N_ORDER)
        far, P, Tt, short, dt, dp, dt3, dp3 = summarize(a, b, machine, RATIO)
        cases[name] = dict(rec=rec, a=a, b=b, tc=tc, far=far, P=P, Tt=Tt, short=short)
        ms = short.mean(axis=0)
        # 1回ごとに、101個目より先で10%短く見込む最初の個数
        per = np.where(short[:, N_ORDER:] <= -10, 1, 0)
        has = per.any(axis=1)
        first10 = np.where(has, per.argmax(axis=1) + N_ORDER + 1, -1)
        out[name] = {
            "machine_min": machine,
            "fitted_ratio_mean": r(np.mean(2 ** b), 4),
            "fitted_ratio_p5": r(np.percentile(2 ** b, 5), 4),
            "fitted_ratio_p95": r(np.percentile(2 ** b, 95), 4),
            "fitted_first_unit_min_mean": r(np.mean(np.exp(a)), 2),
            "curve_detected_pct": r(np.mean(tc > 2) * 100, 2),
            "first_unit_mean_short_5pct": first_below(ms, far, 5),
            "first_unit_mean_short_10pct": first_below(ms, far, 10),
            "first_unit_mean_short_20pct": first_below(ms, far, 20),
            "reps_reach_10pct_by_1000_pct": r(np.mean(has) * 100, 2),
            "first10_median_among_reached": (int(np.median(first10[has])) if has.any() else None),
            "first10_p5": (int(np.percentile(first10[has], 5)) if has.any() else None),
            "first10_p95": (int(np.percentile(first10[has], 95)) if has.any() else None),
            "next_order_days_true": r(dt, 3),
            "next_order_days_pred_mean": r(np.mean(dp), 3),
            "next_order_days_diff_mean": r(np.mean(dp) - dt, 3),
            "next_order_days_diff_p5": r(np.percentile(dp - dt, 5), 3),
            "next_order_days_diff_p95": r(np.percentile(dp - dt, 95), 3),
            "next_order_days_diff_pct": r((np.mean(dp) / dt - 1) * 100, 2),
            "next3_orders_days_true": r(dt3, 3),
            "next3_orders_days_pred_mean": r(np.mean(dp3), 3),
            "next3_orders_days_diff_mean": r(np.mean(dp3) - dt3, 3),
            "next3_orders_days_diff_pct": r((np.mean(dp3) / dt3 - 1) * 100, 2),
        }
    # 個数ごとの表
    rows = []
    for m in UNITS:
        row = {"unit": m}
        for name in ["floor", "control"]:
            c = cases[name]
            s = c["short"][:, m - 1]
            row[f"{name}_true_min"] = r(c["Tt"][m - 1], 3)
            row[f"{name}_pred_median_min"] = r(np.median(c["P"][:, m - 1]), 3)
            row[f"{name}_short_mean_pct"] = r(s.mean(), 2)
            row[f"{name}_short_p5_pct"] = r(np.percentile(s, 5), 2)
            row[f"{name}_short_p95_pct"] = r(np.percentile(s, 95), 2)
        rows.append(row)
    by_unit = pd.DataFrame(rows)
    by_unit.to_csv(RES / "by_unit.csv", index=False)
    # 2倍ごとの割合（式どおり）
    lr = []
    k = 1
    while k <= 512:
        lr.append({"from_unit": k, "to_unit": 2 * k,
                   "floor_ratio": r(true_time(2.0 * k) / true_time(float(k)), 4),
                   "control_ratio": r(true_time(2.0 * k, 0.0) / true_time(float(k), 0.0), 4),
                   "floor_machine_share_pct": r(MACHINE / true_time(float(k)) * 100, 2)})
        k *= 2
    pd.DataFrame(lr).to_csv(RES / "local_ratio.csv", index=False)
    # 確かめ：減らない分・割合・当てはめる個数・振れ
    grid = []
    for noise in [0.15, 0.3]:
        for fit_to in [30, 100]:
            for ratio in [0.8, 0.85, 0.9]:
                for machine in [0.0, 7.5, 15.0, 22.5, 30.0]:
                    _, a, b, tc = run(rng, GRID_REPS, machine, ratio, noise, fit_to)
                    far, P, Tt, short, dt, dp, _, _ = summarize(a, b, machine, ratio)
                    grid.append({"noise_sd": noise, "fit_to": fit_to, "ratio": ratio, "machine_min": machine,
                                 "fitted_ratio_mean": r(np.mean(2 ** b), 4),
                                 "short_400_mean_pct": r(short[:, 399].mean(), 2),
                                 "short_1000_mean_pct": r(short[:, 999].mean(), 2),
                                 "next_order_days_diff_mean": r(np.mean(dp) - dt, 3),
                                 "curve_detected_pct": r(np.mean(tc > 2) * 100, 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g = grid[grid.machine_min > 0]
    out["grid_summary"] = {
        "cases_all": int(len(grid)), "cases_with_machine": int(len(g)), "cases_control": int((grid.machine_min == 0).sum()),
        "short_400_min_pct": r(g.short_400_mean_pct.min(), 2), "short_400_max_pct": r(g.short_400_mean_pct.max(), 2),
        "short_1000_min_pct": r(g.short_1000_mean_pct.min(), 2), "short_1000_max_pct": r(g.short_1000_mean_pct.max(), 2),
        "cases_short_400_negative": int((g.short_400_mean_pct < 0).sum()),
        "fitted_ratio_min": r(g.fitted_ratio_mean.min(), 4), "fitted_ratio_max": r(g.fitted_ratio_mean.max(), 4),
        "control_short_400_abs_max_pct": r(grid[grid.machine_min == 0].short_400_mean_pct.abs().max(), 2),
        "curve_detected_min_pct": r(g.curve_detected_pct.min(), 2), "curve_detected_max_pct": r(g.curve_detected_pct.max(), 2),
    }
    # データ：1回目の記録
    c = cases["floor"]
    n = np.arange(1, N_ORDER + 1)
    pd.DataFrame({"unit": n, "true_min": np.round(true_time(n.astype(float)), 3),
                  "record_min": np.round(c["rec"][0], 3)}).to_csv(DATA / "first_run_records.csv", index=False)
    out["first_run"] = {"fitted_ratio": r(2 ** c["b"][0], 4), "fitted_first_unit_min": r(np.exp(c["a"][0]), 2),
                        "pred_400_min": r(c["P"][0, 399], 2), "true_400_min": r(c["Tt"][399], 2)}
    out["settings"] = {"first_min": FIRST, "machine_min": MACHINE, "reducible_min": FIRST - MACHINE, "ratio": RATIO, "noise_sd": NOISE,
                       "order": N_ORDER, "day_min": DAY_MIN, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED}

    # 図1：1回目の記録と、当てた直線・本当の時間
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    far = np.arange(1, FAR + 1)
    ax.scatter(n, c["rec"][0], s=10, color=GRAY, label="記録（1〜100個目、1回目）", zorder=2)
    ax.plot(far, c["Tt"], color=INK, lw=2, label="本当の時間（15分は減らない）")
    ax.plot(far, c["P"][0], color=ORANGE, lw=2, ls="--", label=f"記録に当てた直線（2倍ごとに{2 ** c['b'][0]:.4f}）")
    ax.plot(far, true_time(far.astype(float), 0.0), color=BLUE, lw=1, ls=":", label="減らない分がない共通の場の基本")
    ax.axvline(N_ORDER, color=GRAY, lw=0.8)
    ax.text(N_ORDER * 1.05, 50, "ここまでが記録", fontsize=9, color=GRAY)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_yticks([5, 10, 15, 20, 30, 40, 60]); ax.set_yticklabels(["5", "10", "15", "20", "30", "40", "60"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(4, 90)
    ax.set_title("記録の範囲では直線とほぼ重なるが、伸ばすと本当の時間より短い")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "a1584_records_line.png", SRC)

    # 図2：何個目で何%短く見込むか
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name, col, lab in [("floor", ORANGE, "15分は減らない"), ("control", BLUE, "減らない分なし（比べ）")]:
        s = cases[name]["short"]
        ax.fill_between(far, np.percentile(s, 5, axis=0), np.percentile(s, 95, axis=0), color=col, alpha=0.18, lw=0)
        ax.plot(far, s.mean(axis=0), color=col, lw=2, label=f"{lab}：平均と5〜95%の幅")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(-10, color=GRAY, lw=0.8, ls=":")
    ax.axvline(N_ORDER, color=GRAY, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("見込み÷本当の時間−1（%）")
    ax.set_title("最初の100個で当てた直線の外れ（1万回）")
    ax.legend(fontsize=9, loc="lower left", frameon=False)
    save(fig, "a1584_short_by_unit.png", SRC)

    # 図3：確かめ（400個目の外れ、振れ0.15・100個で当てる）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    gg = grid[(grid.noise_sd == 0.15) & (grid.fit_to == 100)]
    ms = [0.0, 7.5, 15.0, 22.5, 30.0]
    w = 0.26
    for i, (ratio, col) in enumerate([(0.8, ORANGE), (0.85, BLUE), (0.9, GREEN)]):
        v = [float(gg[(gg.ratio == ratio) & (gg.machine_min == m)].short_400_mean_pct.iloc[0]) for m in ms]
        ax.bar(np.arange(5) + (i - 1) * w, v, w, color=col, label=f"減る分が2倍ごとに{ratio}")
        for xx, vv in zip(np.arange(5) + (i - 1) * w, v):
            ax.text(xx, vv - 0.4, f"{vv:.2f}", ha="center", va="top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"{m:g}分" for m in ms])
    ax.set_xlabel("60分のうち減らない機械の時間")
    ax.set_ylabel("400個目の見込み÷本当−1（%、平均）")
    ax.set_ylim(min(gg.short_400_mean_pct.min() * 1.25, -1), 2)
    ax.set_title("減らない分があると、400個目を短く見込む（各1,000回）")
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, "a1584_grid_400.png", SRC)

    out["run_sec"] = r(time.time() - t0, 1)
    rs = out.pop("run_sec")
    with open(RES / "a1584_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("sec", rs)


if __name__ == "__main__":
    main()
