"""1355 注文がなくて止めた時間を稼働の損失に数えると、設備の調子が毎月同じでも、注文の量だけで月ごとの効率は何ポイント動くのか？（架空のデータ）

作成者が置いた架空の工場の成形機（1か月20日×480分＝9,600分の計画の時間、本来の速さ1分10個）。
設備の調子は毎月同じ：止まるまでに動く時間の平均120分・1回の停止の長さの平均10分（どちらも指数分布の乱数）、
  速さの率0.92、良品の率0.98（不良の個数は二項の乱数）。停止は日をまたいで続く（1か月を1本の時間として動かす）。
注文：月ごとの注文の個数＝その調子で1か月動かしたときの良品の見込み×負荷 L×（対数で平均0・標準偏差 s の正規乱数）。基本 L＝0.75、s＝0.2。
  月のはじめから動かし、その月の注文の個数の良品ができたら残りは止める（注文がなくて止めた時間）。作りきれない分は次の月に回さない。
2つの効率：
  ①注文がなくて止めた時間も稼働の損失に数える：良品÷（10個×9,600分）
  ②注文がなくて止めた時間を計画の時間から外す：良品÷（10個×（9,600分−注文がなくて止めた時間））
12か月×500年で、1年の中のいちばん高い月と低い月の差（ポイント）を数える。
調子が悪くなった月：止まるまでに動く時間の平均を60分にした月を、同じ注文・同じ乱数の流れで作り、①②がどれだけ下がるかを負荷ごとに比べる（6,000か月）。
確かめ：L 0.6・0.75・0.9 × s 0.1・0.2・0.3 の9通り（各300年）。seed 1355
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1355
SRC = "架空の工場の成形機（作成者が置いた停止・速さ・不良の率と注文の量からの乱数、seed 1355）"
T_MONTH, RATE, P0, Q0 = 9600.0, 10.0, 0.92, 0.98
U0, U_BAD, LEN = 120.0, 60.0, 10.0
K = 260
N_YEARS, N_GRID_YEARS = 500, 300
CAP = T_MONTH * U0 / (U0 + LEN) * RATE * P0 * Q0  # 1か月の良品の見込み（式）


def r(x, d=4):
    return round(float(x), d)


def draw_streams(rng, n):
    """調子によらない乱数の流れ（指数分布の基の値・速さの振れ・良品の一様乱数）"""
    e_run = rng.exponential(1.0, (n, K))
    e_stp = rng.exponential(LEN, (n, K))
    p = np.minimum(1.0, P0 * np.exp(rng.normal(0, 0.02, (n, K))))
    return e_run, e_stp, p


def sim_months(rng, D, u, streams):
    e_run, e_stp, p = streams
    n = len(D)
    run = e_run * u
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(run + e_stp, axis=1)[:, :-1]], axis=1)
    assert (S[:, -1] > T_MONTH).all()
    runw = np.clip(np.minimum(T_MONTH - S, run), 0, None)  # 計画の時間の中で動ける長さ
    made = np.round(RATE * runw * p).astype(np.int64)
    good = rng.binomial(made, Q0)
    cg = np.cumsum(good, axis=1)
    total = cg[:, -1]
    reach = cg >= D[:, None]
    done = reach.any(axis=1)
    k = np.where(done, reach.argmax(axis=1), K - 1)
    prev = np.where(k > 0, cg[np.arange(n), np.maximum(k - 1, 0)], 0)
    rate_k = np.maximum(good[np.arange(n), k], 1) / np.maximum(runw[np.arange(n), k], 1e-9)
    t_fin = np.where(done, S[np.arange(n), k] + (D - prev) / rate_k, T_MONTH)
    t_fin = np.minimum(t_fin, T_MONTH)
    g = np.where(done, D, total)
    idle = T_MONTH - t_fin
    e1 = g / (RATE * T_MONTH) * 100
    e2 = g / (RATE * np.maximum(t_fin, 1e-9)) * 100
    return g, idle, e1, e2


def year_ranges(e, years):
    m = e.reshape(years, 12)
    return m.max(axis=1) - m.min(axis=1)


def run_years(rng, years, L, s):
    n = years * 12
    D = np.round(CAP * L * np.exp(rng.normal(0, s, n))).astype(np.int64)
    st = draw_streams(rng, n)
    g, idle, e1, e2 = sim_months(rng, D, U0, st)
    return D, g, idle, e1, e2, st


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    D, g, idle, e1, e2, st = run_years(rng, N_YEARS, 0.75, 0.2)
    r1, r2 = year_ranges(e1, N_YEARS), year_ranges(e2, N_YEARS)
    load = D / CAP
    jump1 = np.abs(np.diff(e1.reshape(N_YEARS, 12), axis=1)).ravel()
    jump2 = np.abs(np.diff(e2.reshape(N_YEARS, 12), axis=1)).ravel()
    base = {"cap_good_formula": r(CAP, 1), "e1_mean": r(e1.mean(), 2), "e2_mean": r(e2.mean(), 2),
            "e1_month_p10": r(np.percentile(e1, 10), 2), "e1_month_p90": r(np.percentile(e1, 90), 2),
            "e2_month_p10": r(np.percentile(e2, 10), 2), "e2_month_p90": r(np.percentile(e2, 90), 2),
            "range1_median": r(np.median(r1), 2), "range1_p10": r(np.percentile(r1, 10), 2), "range1_p90": r(np.percentile(r1, 90), 2),
            "range2_median": r(np.median(r2), 2), "range2_p10": r(np.percentile(r2, 10), 2), "range2_p90": r(np.percentile(r2, 90), 2),
            "jump1_ge5_pct": r((jump1 >= 5).mean() * 100, 2), "jump2_ge5_pct": r((jump2 >= 5).mean() * 100, 2),
            "corr_e1_orders": r(np.corrcoef(e1, D)[0, 1], 4), "corr_e2_orders": r(np.corrcoef(e2, D)[0, 1], 4),
            "idle_share_mean_pct": r(idle.mean() / T_MONTH * 100, 2),
            "months_short_pct": r((g < D).mean() * 100, 2),
            "load_p10": r(np.percentile(load, 10), 4), "load_p90": r(np.percentile(load, 90), 4)}

    # 調子が悪くなった月（同じ注文・同じ乱数の流れ）
    rng_b = np.random.default_rng(SEED + 1)
    gb, idleb, e1b, e2b = sim_months(rng_b, D, U_BAD, st)
    rng_a = np.random.default_rng(SEED + 1)
    ga, idlea, e1a, e2a = sim_months(rng_a, D, U0, st)
    d1, d2 = e1b - e1a, e2b - e2a
    bins = [(0, 0.7), (0.7, 0.85), (0.85, 1.0), (1.0, 9.9)]
    bad = []
    for lo, hi in bins:
        mk = (load >= lo) & (load < hi)
        bad.append(dict(load_from=lo, load_to=hi, months=int(mk.sum()), d1_mean=r(d1[mk].mean(), 3), d2_mean=r(d2[mk].mean(), 3),
                        d1_zero_pct=r((np.abs(d1[mk]) < 0.5).mean() * 100, 2)))
    a_bad = U_BAD / (U_BAD + LEN) * 100
    a_ok = U0 / (U0 + LEN) * 100
    base_bad = {"avail_formula_ok_pct": r(a_ok, 2), "avail_formula_bad_pct": r(a_bad, 2), "avail_drop_formula_pt": r(a_ok - a_bad, 2),
                "e2_drop_formula_pt": r((a_ok - a_bad) * P0 * Q0, 2),
                "d1_mean_all": r(d1.mean(), 3), "d2_mean_all": r(d2.mean(), 3), "by_load": bad,
                "d1_lt05_share_pct": r((np.abs(d1) < 0.5).mean() * 100, 2)}
    pd.DataFrame(bad).to_csv(RES / "bad_month_by_load.csv", index=False)

    # 確かめ
    grid = []
    for L in (0.6, 0.75, 0.9):
        for s in (0.1, 0.2, 0.3):
            Dg, gg, ig, a1, a2, sg = run_years(rng, N_GRID_YEARS, L, s)
            q1, q2 = year_ranges(a1, N_GRID_YEARS), year_ranges(a2, N_GRID_YEARS)
            rb = np.random.default_rng(SEED + 2)
            _, _, b1, b2 = sim_months(rb, Dg, U_BAD, sg)
            ra = np.random.default_rng(SEED + 2)
            _, _, c1, c2 = sim_months(ra, Dg, U0, sg)
            grid.append(dict(L=L, s=s, range1_median=r(np.median(q1), 2), range2_median=r(np.median(q2), 2),
                             range1_p90=r(np.percentile(q1, 90), 2), range2_p90=r(np.percentile(q2, 90), 2),
                             ratio_median=r(np.median(q1) / np.median(q2), 3),
                             bad_d1_mean=r((b1 - c1).mean(), 3), bad_d2_mean=r((b2 - c2).mean(), 3)))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    gs = {"range1_median_min": r(gdf.range1_median.min(), 2), "range1_median_max": r(gdf.range1_median.max(), 2),
          "range2_median_min": r(gdf.range2_median.min(), 2), "range2_median_max": r(gdf.range2_median.max(), 2),
          "ratio_min": r(gdf.ratio_median.min(), 3), "ratio_max": r(gdf.ratio_median.max(), 3),
          "bad_d1_min": r(gdf.bad_d1_mean.min(), 3), "bad_d1_max": r(gdf.bad_d1_mean.max(), 3),
          "bad_d2_min": r(gdf.bad_d2_mean.min(), 3), "bad_d2_max": r(gdf.bad_d2_mean.max(), 3)}

    # data：最初の1年（12か月）
    ex = pd.DataFrame({"month": np.arange(1, 13), "orders": D[:12], "good": g[:12], "idle_min": np.round(idle[:12], 2),
                       "eff_idle_as_loss_pct": np.round(e1[:12], 3), "eff_idle_excluded_pct": np.round(e2[:12], 3)})
    ex.to_csv(DATA / "first_year_months.csv", index=False)
    pd.DataFrame({"orders": D, "good": g, "idle_min": np.round(idle, 3), "eff1_pct": np.round(e1, 4), "eff2_pct": np.round(e2, 4),
                  "bad_eff1_pct": np.round(e1b, 4), "bad_eff2_pct": np.round(e2b, 4)}).iloc[:1200].to_csv(DATA / "months_first100years.csv", index=False)
    yr = {"orders_min": int(D[:12].min()), "orders_max": int(D[:12].max()), "e1_min": r(e1[:12].min(), 2), "e1_max": r(e1[:12].max(), 2),
          "e2_min": r(e2[:12].min(), 2), "e2_max": r(e2[:12].max(), 2)}

    res = {"base": base, "first_year": yr, "bad_month": base_bad, "grid_summary": gs}
    with open(RES / "a1355_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：最初の1年
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ex.month, ex.eff_idle_as_loss_pct, "o-", color=ORANGE, label="① 注文がなくて止めた時間も損失に数える")
    ax.plot(ex.month, ex.eff_idle_excluded_pct, "o-", color=BLUE, label="② 注文がなくて止めた時間を外す")
    ax.set_ylim(0, 100)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("月（設備の調子は毎月同じ）")
    ax.set_ylabel("月の効率（%）")
    ax.set_title("最初の1年：①は注文の量で上下し、②はほぼ動かない")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1355_first_year.png", "出典：" + SRC)

    # 図2：注文の量と月の効率（最初の100年）
    fig, ax = plt.subplots(figsize=(8, 4))
    sel = slice(0, 1200)
    ax.scatter(load[sel] * 100, e1[sel], s=5, color=ORANGE, alpha=0.4, label="① 注文がなくて止めた時間も損失に数える")
    ax.scatter(load[sel] * 100, e2[sel], s=5, color=BLUE, alpha=0.4, label="② 注文がなくて止めた時間を外す")
    ax.set_xlim(0, load[sel].max() * 105)
    ax.set_ylim(0, 100)
    ax.set_xlabel("その月の注文÷1か月の良品の見込み（%）")
    ax.set_ylabel("月の効率（%）")
    ax.set_title("①は注文の量に沿って動き、見込みを超える月で頭打ちになる")
    ax.legend(frameon=False, markerscale=3, fontsize=9, loc="lower right")
    save(fig, "a1355_orders_scatter.png", "出典：" + SRC)

    # 図3：調子が悪くなった月の下がり方
    fig, ax = plt.subplots(figsize=(8, 4))
    labs = [(f"{int(b['load_from']*100)}〜{int(b['load_to']*100)}%未満" if b['load_to'] < 9 else f"{int(b['load_from']*100)}%以上") + f"\n({b['months']:,}か月)" for b in bad]
    x = np.arange(len(bad))
    v1 = [-b["d1_mean"] for b in bad]
    v2 = [-b["d2_mean"] for b in bad]
    ax.bar(x - 0.2, v1, 0.4, color=ORANGE, label="① 注文がなくて止めた時間も損失に数える")
    ax.bar(x + 0.2, v2, 0.4, color=BLUE, label="② 注文がなくて止めた時間を外す")
    for i in range(len(bad)):
        ax.text(x[i] - 0.2, v1[i] + 0.1, f"{abs(v1[i]):.2f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, v2[i] + 0.1, f"{abs(v2[i]):.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylim(0, max(v1 + v2) * 1.25)
    ax.set_xlabel("その月の注文÷1か月の良品の見込み")
    ax.set_ylabel("月の効率の下がり（ポイント）")
    ax.set_title("止まる間隔が半分になった月：注文の少ない月は①に出ない")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1355_bad_month.png", "出典：" + SRC, y=-0.06)

    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(gdf.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
