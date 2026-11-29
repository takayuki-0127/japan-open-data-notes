"""1557 店の売れ方の振れが小さい（1日の標準偏差が平均の4分の1）ときでも、店から卸への注文の振れは、売れ方の振れの何倍になるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。seed 1557
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1557
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES, L, W, SAFETY = 20.0, 10, 2, 7, 1
CVS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4]
STORES_GRID = [1, 10, 50]
SRC = "出典：架空の日用品の店と卸（作成者が置いた売れ方と注文の決まりからの乱数、seed 1557）"


def simulate(rng, runs, n_stores, n_upper, cv=0.25, clip=True, days=DAYS):
    """店の注文と、上の段（卸など）の注文を1日ずつ進める。注文は「見込み×(届くまでの日数+1)+安全分（見込みの1日分）」から
    手元の在庫と頼んだがまだ届いていない分（在庫の位置）を引いた数。在庫の位置は、届く日によらず「前の位置＋頼んだ数−出た数」で動く"""
    D = np.maximum(rng.normal(MU, MU * cv, (runs, days, n_stores)), 0.0)
    mult = L + 1 + SAFETY
    hist = np.full((runs, W, n_stores), MU)
    P = np.full((runs, n_stores), MU * mult)
    so = np.zeros((runs, days, n_stores))
    up_hist = [np.full((runs, W), MU * n_stores) for _ in range(n_upper)]
    up_P = [np.full(runs, MU * n_stores * mult) for _ in range(n_upper)]
    uo = np.zeros((n_upper, runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        F = hist.mean(1)
        P -= d
        q = F * mult - P
        if clip:
            q = np.maximum(q, 0.0)
        P += q
        so[:, t] = q
        inc = q.sum(1)
        for k in range(n_upper):
            up_hist[k][:, t % W] = inc
            Fk = up_hist[k].mean(1)
            up_P[k] -= inc
            qk = Fk * mult - up_P[k]
            if clip:
                qk = np.maximum(qk, 0.0)
            up_P[k] += qk
            uo[k, :, t] = qk
            inc = qk
    return D, so, uo


def vr(x, base):
    """1回ごとの分散の比（温まる期間を除く）"""
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    D, so, uo = simulate(rng, RUNS, N_STORES, 1)
    sales = D.sum(2)
    orders = so.sum(2)
    ratio = vr(orders, sales)
    sd_ratio = np.sqrt(ratio)
    per_store = np.stack([vr(so[:, :, i], D[:, :, i]) for i in range(N_STORES)], 1)
    zero_store_days = float((so[:, WARM:] == 0).mean() * 100)
    s_flat, o_flat = sales[:, WARM:].ravel(), orders[:, WARM:].ravel()
    k = 4 / 7
    formula = (1 + k) ** 2 + k ** 2
    # 注文を0で止めない（負の注文を許す）ときの確かめ
    rng2 = np.random.default_rng(SEED + 1)
    D2, so2, _ = simulate(rng2, RUNS, N_STORES, 0, clip=False)
    ratio_noclip = vr(so2.sum(2), D2.sum(2))
    # 注文＝売れた数＋見込みの動き×4 の分け方（負の注文を許すとき、式どおり）
    s2, o2 = D2.sum(2), so2.sum(2)
    part = (o2 - s2)
    part_ratio = part[:, WARM:].var(1) / s2[:, WARM:].var(1)
    cov_ratio = 2 * np.array([np.cov(s2[i, WARM:], part[i, WARM:], ddof=0)[0, 1] for i in range(RUNS)]) / s2[:, WARM:].var(1)

    grid = []
    for cv in CVS:
        for ns in STORES_GRID:
            if cv == 0.25 and ns == N_STORES:
                Dg, sog = D, so          # 基本の置き方は上の200回をそのまま使う
            else:
                g = np.random.default_rng(SEED + int(cv * 1000) + ns)
                Dg, sog, _ = simulate(g, RUNS, ns, 0, cv=cv)
            rg = vr(sog.sum(2), Dg.sum(2))
            grid.append({"cv": r(cv, 4), "stores": ns, "ratio_mean": r(rg.mean()), "ratio_p10": r(np.percentile(rg, 10)),
                         "ratio_p90": r(np.percentile(rg, 90)), "sd_ratio_mean": r(np.sqrt(rg).mean()),
                         "store_zero_order_day_pct": r((sog[:, WARM:] == 0).mean() * 100, 2),
                         "sales_zero_day_pct": r((Dg[:, WARM:] == 0).mean() * 100, 2)})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    main_res = {
        "runs": RUNS, "days_counted": DAYS - WARM,
        "ratio_var_mean": r(ratio.mean()), "ratio_var_p10": r(np.percentile(ratio, 10)), "ratio_var_p90": r(np.percentile(ratio, 90)),
        "ratio_var_min": r(ratio.min()), "ratio_var_max": r(ratio.max()),
        "ratio_sd_mean": r(sd_ratio.mean()),
        "per_store_ratio_var_mean": r(per_store.mean()),
        "formula_ratio_var": r(formula), "formula_ratio_sd": r(np.sqrt(formula)),
        "noclip_ratio_var_mean": r(ratio_noclip.mean()),
        "noclip_parts": {"sales_part": 1.0, "forecast_move_part_var": r(part_ratio.mean()), "twice_cov_part": r(cov_ratio.mean()),
                         "formula_forecast_move_part": r(2 * k ** 2), "formula_cov_part": r(2 * k)},
        "store_zero_order_day_pct": r(zero_store_days, 2),
        "sales_total_mean": r(s_flat.mean(), 2), "orders_total_mean": r(o_flat.mean(), 2),
        "sales_total_sd": r(s_flat.std(), 2), "orders_total_sd": r(o_flat.std(), 2),
        "sales_total_p10_p90": [r(np.percentile(s_flat, 10), 1), r(np.percentile(s_flat, 90), 1)],
        "orders_total_p10_p90": [r(np.percentile(o_flat, 10), 1), r(np.percentile(o_flat, 90), 1)],
        "orders_total_min_max": [r(o_flat.min(), 1), r(o_flat.max(), 1)],
        "sales_total_min_max": [r(s_flat.min(), 1), r(s_flat.max(), 1)],
        "grid_ratio_range_cv_to_half": [r(gdf[gdf.cv <= 0.5].ratio_mean.min()), r(gdf[gdf.cv <= 0.5].ratio_mean.max())],
        "grid_ratio_cv_075": [r(gdf[gdf.cv == 0.75].ratio_mean.min()), r(gdf[gdf.cv == 0.75].ratio_mean.max())],
    }

    # データ：1回目の1年分
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": sales[0].round(2), "store_orders_total": orders[0].round(2),
                  "store1_sales": D[0, :, 0].round(2), "store1_orders": so[0, :, 0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：1回目の100日（61〜160日目）
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(61, 161)
    ax.plot(x, orders[0, 60:160], color=ORANGE, lw=1.6, label="店10軒から卸への注文の合計")
    ax.plot(x, sales[0, 60:160], color=BLUE, lw=1.6, label="店10軒の売れた数の合計")
    ax.axhline(200, color=GRAY, lw=0.8, ls=":")
    ax.set_ylim(0, None)
    ax.set_xlabel("日（温まる期間の60日のあと）")
    ax.set_ylabel("個／日")
    ax.set_title("売れた数が200個前後で動くあいだに、注文はその上下に大きく振れる（1回目の100日）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "a1557_daily_lines.png", SRC)

    # 図2：売れ方の振れ（平均に対する標準偏差）ごとの倍率（店10軒）
    sub = gdf[gdf.stores == 10]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labels = ["1/16", "1/8", "1/4\n（基本）", "1/2", "3/4"]
    xs = np.arange(len(sub))
    cols = [LIGHT if c != 0.25 else BLUE for c in sub.cv]
    ax.bar(xs, sub.ratio_mean, color=cols, width=0.6)
    for xi, v in zip(xs, sub.ratio_mean):
        ax.text(xi, v + 0.05, f"{v:.3f}倍", ha="center", fontsize=9.5)
    ax.axhline(formula, color=ORANGE, lw=1.2, ls="--", label=f"負の注文も許すときの式の値 {formula:.3f}倍")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 3.4)
    ax.set_xlabel("1軒の1日の売れ方の標準偏差÷平均")
    ax.set_ylabel("注文の分散÷売れた数の分散")
    ax.set_title("振れが平均の1/16でも1/4でも、倍率はほぼ同じ（店10軒、200回の平均）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "a1557_cv_ratio.png", SRC, y=-0.1)

    # 図3：200回の倍率の散らばり
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.hist(ratio, bins=np.arange(2.2, 3.5, 0.05), color=BLUE, edgecolor="white")
    ax.axvline(ratio.mean(), color=INK, lw=1.2, label=f"200回の平均 {ratio.mean():.3f}倍")
    ax.axvline(1.0, color=GRAY, lw=1.0, ls=":")
    ax.set_xlim(0.8, 3.5)
    ax.text(1.02, ax.get_ylim()[1] * 0.9, "1倍（売れ方と同じ振れ）", fontsize=9, color=GRAY)
    ax.set_xlabel("注文の分散÷売れた数の分散（1年＝1回）")
    ax.set_ylabel("回数")
    ax.set_title("200回のどの年も、注文の分散は売れた数の分散の2.5倍を超えた")
    ax.legend(loc="upper left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, 0.8))
    save(fig, "a1557_run_hist.png", SRC)

    main_res["run_sec"] = r(time.time() - t0, 1)
    rs = main_res.pop("run_sec")
    with open(RES / "a1557_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", rs)


if __name__ == "__main__":
    main()
