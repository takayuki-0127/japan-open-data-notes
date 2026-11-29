"""1559 店が卸に頼むのを毎日から週1回（7日分まとめて）にすると、売れ方は同じでも、卸が受ける1日あたりの注文の振れはどう動くのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。卸の注文の決まりは企画64の共通の場のまま（毎日）。
店だけ、頼む日を7日に1回にし、頼む量を「見込み×(届くまでの日数+頼む間隔の日数)+安全分（見込みの1日分）−在庫の位置」にする
（間隔1日のときは共通の場の決まりと同じ）。seed 1559
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1559
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES, L, W, SAFETY = 20.0, 10, 2, 7, 1
CVS = [1 / 8, 1 / 4, 1 / 2]
INTERVALS = [1, 2, 3, 7]
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1559）"
PATTERNS = {"daily": "毎日（共通の場）", "weekly_same": "週1回・10軒が同じ曜日", "weekly_spread": "週1回・10軒が曜日をずらす"}


def phases_for(interval, spread, n_stores=N_STORES):
    if not spread:
        return np.zeros(n_stores, dtype=int)
    return np.arange(n_stores) % interval


def simulate(rng, runs, interval=1, spread=False, cv=0.25, days=DAYS):
    """店は頼む日だけ「見込み×(届くまでの日数+頼む間隔+安全分の1日)−在庫の位置」を頼む（負なら0）。見込みは毎日、直近7日の売れた数の平均。
    卸とメーカーは毎日、共通の場の決まり（直近7日の受けた注文の平均×(2+1+1)−在庫の位置）。
    在庫の位置は、届く日によらず「前の位置＋頼んだ数−出た数（受けた注文）」で動く。戻り値：売れた数、店の注文、卸の注文"""
    D = np.maximum(rng.normal(MU, MU * cv, (runs, days, N_STORES)), 0.0)
    ph = phases_for(interval, spread)
    mult_s = L + interval + SAFETY
    mult_u = L + 1 + SAFETY
    hist = np.full((runs, W, N_STORES), MU)
    P = np.full((runs, N_STORES), MU * mult_s)
    so = np.zeros((runs, days, N_STORES))
    uh = np.full((runs, W), MU * N_STORES)
    uP = np.full(runs, MU * N_STORES * mult_u)
    wo = np.zeros((runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        F = hist.mean(1)
        P -= d
        is_day = ((t - ph) % interval == 0)
        q = np.maximum(F * mult_s - P, 0.0) * is_day
        P += q
        so[:, t] = q
        inc = q.sum(1)
        uh[:, t % W] = inc
        Fu = uh.mean(1)
        uP -= inc
        qu = np.maximum(Fu * mult_u - uP, 0.0)
        uP += qu
        wo[:, t] = qu
    return D, so, wo


def vr(x, base):
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def weekday_part(x, base, period=7):
    """頼む周期（週1回なら曜日、7日）ごとの平均で表せる分と、それを引いた残りの分散を、売れた数の分散で割る"""
    xs = x[:, WARM:]
    dow = (np.arange(WARM, x.shape[1])) % period
    means = np.stack([xs[:, dow == k].mean(1) for k in range(period)], 1)
    fitted = means[:, dow]
    bv = base[:, WARM:].var(1)
    return (fitted.var(1) / bv), ((xs - fitted).var(1) / bv)


def r(v, k=3):
    return round(float(v), k)


def summarize(D, so, wo, period=7):
    sales = D.sum(2)
    rec = so.sum(2)
    a, b = vr(rec, sales), vr(wo, sales)
    pa, ra = weekday_part(rec, sales, period)
    pb, rb = weekday_part(wo, sales, period)
    fr = rec[:, WARM:].ravel()
    return {"wholesale_receive_ratio_var": r(a.mean()), "wholesale_receive_ratio_p10": r(np.percentile(a, 10)),
            "wholesale_receive_ratio_p90": r(np.percentile(a, 90)), "wholesale_receive_ratio_sd": r(np.sqrt(a).mean()),
            "wholesale_receive_weekday_part": r(pa.mean()), "wholesale_receive_rest_part": r(ra.mean()),
            "maker_receive_ratio_var": r(b.mean()), "maker_receive_ratio_sd": r(np.sqrt(b).mean()),
            "maker_receive_weekday_part": r(pb.mean()), "maker_receive_rest_part": r(rb.mean()),
            "wholesale_receive_mean": r(fr.mean(), 2), "wholesale_receive_sd": r(fr.std(), 2),
            "wholesale_receive_max": r(fr.max(), 1), "wholesale_receive_zero_day_pct": r((fr == 0).mean() * 100, 2),
            "sales_total_mean": r(sales[:, WARM:].mean(), 2), "sales_total_sd": r(sales[:, WARM:].std(), 2),
            "maker_receive_zero_day_pct": r((wo[:, WARM:] == 0).mean() * 100, 2)}


def main():
    t0 = time.time()
    res, runs1 = {}, {}
    for i, (key, interval, spread) in enumerate([("daily", 1, False), ("weekly_same", 7, False), ("weekly_spread", 7, True)]):
        rng = np.random.default_rng(SEED)        # 3つの頼み方で、同じ売れた数を使う
        D, so, wo = simulate(rng, RUNS, interval, spread)
        res[key] = summarize(D, so, wo)
        runs1[key] = (D[0].sum(1), so[0].sum(1), wo[0])
    same_sales = bool(np.allclose(runs1["daily"][0], runs1["weekly_same"][0]))
    pd.DataFrame([{"pattern": k, "label": PATTERNS[k], **v} for k, v in res.items()]).to_csv(RES / "by_pattern.csv", index=False)

    grid = []
    for cv in CVS:
        for iv in INTERVALS:
            for spread in ([False] if iv == 1 else [False, True]):
                if cv == 0.25 and iv in (1, 7):
                    key = "daily" if iv == 1 else ("weekly_spread" if spread else "weekly_same")
                    s = res[key]
                else:
                    g = np.random.default_rng(SEED + int(cv * 1000) + iv * 10 + int(spread))
                    s = summarize(*simulate(g, RUNS, iv, spread, cv=cv), period=(iv if iv > 1 else 7))
                grid.append({"cv": r(cv, 4), "interval_days": iv, "spread": int(spread),
                             "wholesale_receive_ratio_var": s["wholesale_receive_ratio_var"],
                             "wholesale_receive_cycle_part": s["wholesale_receive_weekday_part"],
                             "wholesale_receive_rest_part": s["wholesale_receive_rest_part"],
                             "maker_receive_ratio_var": s["maker_receive_ratio_var"],
                             "wholesale_receive_zero_day_pct": s["wholesale_receive_zero_day_pct"]})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    # 式の値（負の注文を0で止めないとき）：週1回・同じ曜日の、曜日の決まった形の分と残りの分
    order_days = int(((np.arange(WARM, DAYS)) % 7 == 0).sum())
    p_day = order_days / (DAYS - WARM)
    var_sales = N_STORES * (MU * 0.25) ** 2
    k7 = (L + 7 + SAFETY) / 7
    formula = {"order_days_counted": order_days, "weekday_part_same": r((7 * MU * N_STORES) ** 2 * p_day * (1 - p_day) / var_sales, 1),
               "rest_part": r((1 + k7) ** 2 + k7 ** 2)}
    main_res = {"runs": RUNS, "formula_noclip": formula,
                "weekly_rest_over_daily": r(res["weekly_same"]["wholesale_receive_rest_part"] / res["daily"]["wholesale_receive_ratio_var"], 2), "days_counted": DAYS - WARM, "same_sales_in_three_patterns": same_sales, "patterns": res,
                "weekly_same_over_daily": r(res["weekly_same"]["wholesale_receive_ratio_var"] / res["daily"]["wholesale_receive_ratio_var"], 1),
                "weekly_spread_over_daily": r(res["weekly_spread"]["wholesale_receive_ratio_var"] / res["daily"]["wholesale_receive_ratio_var"], 1),
                "weekly_same_over_spread": r(res["weekly_same"]["wholesale_receive_ratio_var"] / res["weekly_spread"]["wholesale_receive_ratio_var"], 2),
                "weekly_same_weekday_share_pct": r(100 * res["weekly_same"]["wholesale_receive_weekday_part"] / res["weekly_same"]["wholesale_receive_ratio_var"], 2),
                "weekly_spread_weekday_share_pct": r(100 * res["weekly_spread"]["wholesale_receive_weekday_part"] / res["weekly_spread"]["wholesale_receive_ratio_var"], 2),
                "grid_weekly_same_range": [r(gdf[(gdf.interval_days == 7) & (gdf.spread == 0)].wholesale_receive_ratio_var.min()),
                                           r(gdf[(gdf.interval_days == 7) & (gdf.spread == 0)].wholesale_receive_ratio_var.max())],
                "grid_weekly_spread_range": [r(gdf[(gdf.interval_days == 7) & (gdf.spread == 1)].wholesale_receive_ratio_var.min()),
                                             r(gdf[(gdf.interval_days == 7) & (gdf.spread == 1)].wholesale_receive_ratio_var.max())],
                "grid_daily_range": [r(gdf[gdf.interval_days == 1].wholesale_receive_ratio_var.min()),
                                     r(gdf[gdf.interval_days == 1].wholesale_receive_ratio_var.max())]}

    d0 = pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": runs1["daily"][0].round(2)})
    for k in PATTERNS:
        d0[f"wholesale_receive_{k}"] = runs1[k][1].round(2)
        d0[f"maker_receive_{k}"] = runs1[k][2].round(2)
    d0.to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：1回目の28日（卸が受ける注文）
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.8), sharex=True, sharey=True)
    x = np.arange(61, 89)
    ymax = max(runs1[k][1][60:88].max() for k in PATTERNS) * 1.12
    for ax, k, c in zip(axes, PATTERNS, [BLUE, ORANGE, GREEN]):
        ax.bar(x, runs1[k][1][60:88], color=c, width=0.75)
        ax.plot(x, runs1["daily"][0][60:88], color=INK, lw=1.0, marker=".", ms=3)
        ax.set_ylim(0, ymax)
        ax.text(0.01, 0.92, PATTERNS[k], transform=ax.transAxes, fontsize=10, va="top")
        ax.set_ylabel("個／日", fontsize=9)
    axes[0].text(0.99, 0.92, "黒の線：店10軒の売れた数の合計", transform=axes[0].transAxes, fontsize=8.5, ha="right", va="top")
    axes[-1].set_xlabel("日（温まる期間の60日のあと、1回目の28日）")
    fig.suptitle("同じ売れた数でも、週1回にすると卸が受ける注文は頼む日に集まる", fontsize=13, y=0.99)
    fig.tight_layout()
    save(fig, "a1559_daily_bars.png", SRC)

    # 図2：卸・メーカーが受ける注文の分散÷売れた数の分散
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    keys = list(PATTERNS)
    xs = np.arange(3)
    w = 0.36
    v1 = [res[k]["wholesale_receive_ratio_var"] for k in keys]
    v2 = [res[k]["maker_receive_ratio_var"] for k in keys]
    ax.bar(xs - w / 2, v1, width=w, color=BLUE, label="卸が受ける注文（店10軒の注文の合計）")
    ax.bar(xs + w / 2, v2, width=w, color=ORANGE, label="メーカーが受ける注文（卸の注文）")
    top = max(v1 + v2)
    for xi, a, b in zip(xs, v1, v2):
        ax.text(xi - w / 2, a + top * 0.015, f"{a:.3f}倍", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + top * 0.015, f"{b:.3f}倍", ha="center", fontsize=8.5)
    ax.set_xticks(xs, [PATTERNS[k] for k in keys], fontsize=9.5)
    ax.set_ylim(0, top * 1.15)
    ax.set_ylabel("1日の注文の分散÷店の売れた数の分散")
    ax.set_title("1日あたりの注文の振れ：週1回・同じ曜日でけたが変わる（200回の平均）")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "a1559_ratio_bars.png", SRC)

    # 図3：卸が受ける注文の分散を、曜日の決まった形の分と残りの分に分ける（週1回の2つ）
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ks = ["weekly_same", "weekly_spread"]
    pa = [res[k]["wholesale_receive_weekday_part"] for k in ks]
    ra = [res[k]["wholesale_receive_rest_part"] for k in ks]
    xs = np.arange(2)
    ax.bar(xs, pa, color=LIGHT, width=0.5, label="曜日ごとの平均で表せる分")
    ax.bar(xs, ra, bottom=pa, color=BLUE, width=0.5, label="残りの分（日ごとの振れ）")
    for xi, a, b in zip(xs, pa, ra):
        ax.text(xi + 0.28, a + b + (pa[0] + ra[0]) * 0.06, f"曜日の形の分 {a:.3f}倍\n残りの分 {b:.3f}倍", va="center", fontsize=9)
    ax.set_xticks(xs, [PATTERNS[k] for k in ks])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(0, (pa[0] + ra[0]) * 1.15)
    ax.set_ylabel("卸が受ける注文の分散÷売れた数の分散")
    ax.set_title("週1回の振れの大半は曜日の決まった形の分（200回の平均）")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "a1559_weekday_split.png", SRC)

    with open(RES / "a1559_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(gdf.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
