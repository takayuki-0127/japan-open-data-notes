"""1560 12個入りのケースの単位に切り上げて頼むと、店から卸への注文の振れはどれだけ増え、10軒の注文を合わせるとどこまで打ち消されるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。店が卸に頼む数だけを、ケースの入り数の倍数に切り上げる。seed 1560
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1560
RUNS, DAYS, WARM = 200, 365, 60
MU, SD, N_STORES, L, W, SAFETY = 20.0, 5.0, 10, 2, 7, 1
MULT = L + 1 + SAFETY
CASES = [1, 6, 12, 24, 48]
STORES_GRID = [1, 10, 50]
CVS = [1 / 8, 1 / 4, 1 / 2]
SRC = "出典：架空の日用品の店と卸（作成者が置いた売れ方と注文の決まりからの乱数、seed 1560）"


def roundup(q, case):
    """0未満は0にし、入り数の倍数に切り上げる（入り数1は1個単位への切り上げ）"""
    return np.ceil(np.maximum(q, 0.0) / case - 1e-9) * case


def simulate(rng, runs, n_stores, case=1, cv=SD / MU, days=DAYS):
    """店と卸の注文を1日ずつ進める。注文は「見込み×(届くまでの日数+1)+安全分（見込みの1日分）」から
    手元の在庫と頼んだがまだ届いていない分（在庫の位置）を引いた数。在庫の位置は「前の位置＋頼んだ数−出た数」で動く。
    足りない分はあとで届けるので、在庫の位置は届く日によらない。店の注文だけをケースに切り上げ、卸の注文は1個単位"""
    D = np.rint(np.maximum(rng.normal(MU, MU * cv, (runs, days, n_stores)), 0.0))
    hist = np.full((runs, W, n_stores), MU)
    P = np.full((runs, n_stores), MU * MULT)
    so = np.zeros((runs, days, n_stores))
    w_hist = np.full((runs, W), MU * n_stores)
    w_P = np.full(runs, MU * n_stores * MULT)
    wo = np.zeros((runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        P -= d
        q = roundup(hist.mean(1) * MULT - P, case)
        P += q
        so[:, t] = q
        inc = q.sum(1)
        w_hist[:, t % W] = inc
        w_P -= inc
        qw = roundup(w_hist.mean(1) * MULT - w_P, 1)
        w_P += qw
        wo[:, t] = qw
    return D, so, wo


def var_ratio(x, base):
    """1回ごとの分散の比（温まる期間を除く）。x・base は (回, 日) または (回, 日, 店)"""
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def summarize(D, so, wo, case, cv):
    sales_t, orders_t = D.sum(2), so.sum(2)
    per_store = var_ratio(so, D)                       # (回, 店)
    tot = var_ratio(orders_t, sales_t)
    whs = var_ratio(wo, sales_t)
    s_store_var = D[:, WARM:].var(1).mean()
    o_store = so[:, WARM:]
    return {
        "case": case, "cv": r(cv, 4), "stores": D.shape[2],
        "store_ratio_mean": r(per_store.mean()), "store_ratio_p10": r(np.percentile(per_store, 10)),
        "store_ratio_p90": r(np.percentile(per_store, 90)),
        "total_ratio_mean": r(tot.mean()), "total_ratio_p10": r(np.percentile(tot, 10)), "total_ratio_p90": r(np.percentile(tot, 90)),
        "wholesaler_ratio_mean": r(whs.mean()),
        "store_sd_ratio_mean": r(np.sqrt(per_store).mean()), "total_sd_ratio_mean": r(np.sqrt(tot).mean()),
        "store_sales_var": r(s_store_var, 2),
        "guide_extra_case2_over6": r(case ** 2 / 6 / s_store_var),
        "store_order_cv_pct": r((o_store.std(1) / o_store.mean(1)).mean() * 100, 2),
        "total_order_cv_pct": r((orders_t[:, WARM:].std(1) / orders_t[:, WARM:].mean(1)).mean() * 100, 2),
        "store_sales_cv_pct": r((D[:, WARM:].std(1) / D[:, WARM:].mean(1)).mean() * 100, 2),
        "total_sales_cv_pct": r((sales_t[:, WARM:].std(1) / sales_t[:, WARM:].mean(1)).mean() * 100, 2),
        "store_zero_order_day_pct": r((o_store == 0).mean() * 100, 2),
        "store_order_mean": r(o_store.mean(), 2), "store_sales_mean": r(D[:, WARM:].mean(), 2),
    }


def main():
    t0 = time.time()
    rows, keep = [], {}
    # 基本：店10軒、売れ方の標準偏差÷平均＝1/4、入り数を変える（乱数の流れは入り数ごとに同じ＝同じ売れ方で比べる）
    for case in CASES:
        rng = np.random.default_rng(SEED)
        D, so, wo = simulate(rng, RUNS, N_STORES, case=case)
        rows.append(summarize(D, so, wo, case, SD / MU))
        keep[case] = (D, so, wo)
    base = pd.DataFrame(rows)
    base["store_extra"] = (base.store_ratio_mean - base.store_ratio_mean.iloc[0]).round(3)
    base["total_extra"] = (base.total_ratio_mean - base.total_ratio_mean.iloc[0]).round(3)
    base["total_extra_share_of_store_extra_pct"] = np.where(base.case > 1, (base.total_extra / base.store_extra * 100).round(1), np.nan)
    base.to_csv(RES / "by_case.csv", index=False)

    # 店どうしの注文の切り上げの余りが打ち消し合うか：店ごとの「注文−切り上げなしの注文」の相関
    D1, so1, _ = keep[1]
    D12, so12, _ = keep[12]
    diff = (so12 - so1)[:, WARM:]                       # 切り上げで足された分（同じ売れ方）
    cors = []
    for i in range(RUNS):
        c = np.corrcoef(diff[i].T)
        cors.append(c[np.triu_indices(N_STORES, 1)].mean())
    diff_var_store = diff.var(1).mean()
    diff_var_total = diff.sum(2).var(1).mean()

    # 確かめ：店の数（1・10・50軒）×入り数（1・12）、売れ方の振れ（1/8・1/4・1/2）×入り数（1・12・24）
    grid = []
    for ns in STORES_GRID:
        for case in [1, 12]:
            if ns == N_STORES:
                D, so, wo = keep[case]
            else:
                D, so, wo = simulate(np.random.default_rng(SEED + ns), RUNS, ns, case=case)
            g = summarize(D, so, wo, case, SD / MU); g["check"] = "stores"; grid.append(g)
    for cv in CVS:
        for case in [1, 12, 24]:
            if cv == SD / MU:
                D, so, wo = keep[case]
            else:
                D, so, wo = simulate(np.random.default_rng(SEED + int(cv * 1000)), RUNS, N_STORES, case=case, cv=cv)
            g = summarize(D, so, wo, case, cv); g["check"] = "cv"; grid.append(g)
    gdf = pd.DataFrame(grid)
    key = gdf.check + "_" + gdf.stores.astype(str) + "_" + gdf.cv.astype(str)
    b1map = gdf[gdf.case == 1].assign(k=key[gdf.case == 1]).set_index("k").total_ratio_mean
    gdf["total_extra_vs_case1"] = (gdf.total_ratio_mean - key.map(b1map)).round(3)
    gdf.to_csv(RES / "checks.csv", index=False)

    b12 = base[base.case == 12].iloc[0]
    b1 = base[base.case == 1].iloc[0]
    main_res = {
        "runs": RUNS, "days_counted": DAYS - WARM,
        "case1": {k: b1[k] for k in ["store_ratio_mean", "total_ratio_mean", "wholesaler_ratio_mean", "store_order_cv_pct", "total_order_cv_pct"]},
        "case12": {k: (None if pd.isna(b12[k]) else (float(b12[k]) if not isinstance(b12[k], (int, np.integer)) else int(b12[k])))
                   for k in ["store_ratio_mean", "store_ratio_p10", "store_ratio_p90", "total_ratio_mean", "total_ratio_p10",
                             "total_ratio_p90", "wholesaler_ratio_mean", "store_extra", "total_extra", "total_extra_share_of_store_extra_pct",
                             "guide_extra_case2_over6", "store_order_cv_pct", "total_order_cv_pct", "store_zero_order_day_pct"]},
        "case12_added_part": {"store_var": r(diff_var_store, 2), "total_var": r(diff_var_total, 2),
                              "total_over_10x_store_pct": r(diff_var_total / (N_STORES * diff_var_store) * 100, 1),
                              "mean_corr_between_stores": r(np.mean(cors), 4)},
    }
    main_res["case12_vs_case1"] = {"wholesaler_ratio_extra": r(b12.wholesaler_ratio_mean - b1.wholesaler_ratio_mean),
                                   "store_order_cv_extra_pt": r(b12.store_order_cv_pct - b1.store_order_cv_pct, 2),
                                   "total_order_cv_extra_pt": r(b12.total_order_cv_pct - b1.total_order_cv_pct, 2),
                                   "all_store_orders_multiple_of_12": bool((np.mod(so12, 12) == 0).all()),
                                   "store_order_mean": float(b12.store_order_mean), "store_sales_mean": float(b12.store_sales_mean)}
    main_res["checks_case12_total_extra"] = {f"{row.check}_stores{row.stores}_cv{row.cv}": row.total_extra_vs_case1
                                             for row in gdf[gdf.case == 12].itertuples()}
    main_res = json.loads(json.dumps(main_res, default=float))

    # データ：入り数12の1回目の1年分（店1と10軒の合計）
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": D12[0].sum(1).astype(int),
                  "orders_total_case12": so12[0].sum(1).astype(int), "orders_total_case1": so1[0].sum(1).astype(int),
                  "store1_sales": D12[0, :, 0].astype(int), "store1_orders_case12": so12[0, :, 0].astype(int),
                  "store1_orders_case1": so1[0, :, 0].astype(int)}).to_csv(DATA / "run1_daily_case12.csv", index=False)

    # 図1：入り数ごとの倍率（店1軒ずつと10軒の合計）
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = np.arange(len(CASES)); wdt = 0.36
    ax.bar(xs - wdt / 2, base.store_ratio_mean, wdt, color=LIGHT, label="店1軒ずつ（注文の分散÷その店の売れた数の分散）")
    ax.bar(xs + wdt / 2, base.total_ratio_mean, wdt, color=BLUE, label="10軒の合計（合計の注文の分散÷合計の売れた数の分散）")
    for xi, a, b in zip(xs, base.store_ratio_mean, base.total_ratio_mean):
        ax.text(xi - wdt / 2, a + 0.2, f"{a:.3f}", ha="center", fontsize=8.5)
        ax.text(xi + wdt / 2, b + 0.2, f"{b:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs, ["1個単位", "6個入り", "12個入り", "24個入り", "48個入り"])
    ax.set_ylim(0, base.store_ratio_mean.max() * 1.15)
    ax.set_ylabel("振れの倍率（分散の比）")
    ax.set_title("ケースに切り上げると倍率が上がり、10軒を合わせてもほとんど戻らない（200回の平均）", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "a1560_by_case.png", SRC)

    # 図2：1回目の店1軒と10軒の合計（61〜120日目）
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.2), sharex=True)
    x = np.arange(61, 121)
    ax = axes[0]
    ax.step(x, so12[0, 60:120, 0], where="mid", color=ORANGE, lw=1.4, label="店1の注文（12個入り）")
    ax.plot(x, D12[0, 60:120, 0], color=BLUE, lw=1.4, label="店1の売れた数")
    ax.set_ylim(0, 48); ax.set_ylabel("個／日")
    ax.set_title("店1軒の注文は12個おきの段になる", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    ax = axes[1]
    ax.plot(x, so12[0, 60:120].sum(1), color=ORANGE, lw=1.4, label="10軒の注文の合計（12個入り）")
    ax.plot(x, so1[0, 60:120].sum(1), color=GRAY, lw=1.2, ls="--", label="同（1個単位）")
    ax.plot(x, D12[0, 60:120].sum(1), color=BLUE, lw=1.4, label="10軒の売れた数の合計")
    ax.set_ylim(0, None); ax.set_ylabel("個／日"); ax.set_xlabel("日（温まる期間の60日のあと、1回目）")
    ax.set_title("10軒の合計では12個おきの段は目立たなくなる", fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=3)
    save(fig, "a1560_daily_store_total.png", SRC)

    # 図3：店の数と売れ方の振れを変えた確かめ（入り数12で増えた倍率）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    st = gdf[gdf.check == "stores"]
    ext_s = [st[(st.stores == n) & (st.case == 12)].total_ratio_mean.iloc[0] - st[(st.stores == n) & (st.case == 1)].total_ratio_mean.iloc[0] for n in STORES_GRID]
    ax = axes[0]
    ax.bar(range(3), ext_s, color=BLUE, width=0.55)
    for i, v in enumerate(ext_s):
        ax.text(i, v + 0.02, f"+{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), ["1軒", "10軒", "50軒"]); ax.set_ylim(0, max(ext_s) * 1.3)
    ax.set_ylabel("12個入りで増えた倍率（合計の分散の比）")
    ax.set_title("店の数を増やしても、増えた分は残る", fontsize=11)
    cvd = gdf[gdf.check == "cv"]
    ax = axes[1]
    for j, (case, col) in enumerate([(12, BLUE), (24, ORANGE)]):
        ext = [cvd[(cvd.cv == r(cv, 4)) & (cvd.case == case)].total_ratio_mean.iloc[0] - cvd[(cvd.cv == r(cv, 4)) & (cvd.case == 1)].total_ratio_mean.iloc[0] for cv in CVS]
        ax.bar(np.arange(3) + (j - 0.5) * 0.36, ext, 0.36, color=col, label=f"{case}個入り")
        for i, v in enumerate(ext):
            ax.text(i + (j - 0.5) * 0.36, v + 0.3, f"+{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ["1/8", "1/4（基本）", "1/2"])
    ax.set_xlabel("1軒の売れ方の標準偏差÷平均")
    ax.set_ylim(0, None)
    ax.set_title("売れ方の振れが小さいほど、増える倍率は大きい", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "a1560_checks.png", SRC)

    with open(RES / "a1560_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(base.to_string()); print(gdf.to_string()); print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
