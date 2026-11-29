"""1438 返品を売れた月に戻して数えるか、返ってきた月で数えるかで、月ごとの返品率はどれだけ違い、売り出しの翌月はどう見えるのか？（架空のデータ）

作成者が置いた架空の通販の1日ごとの注文と返品。
  - 1日の注文の数は平均300件（まれに起きることの回数の散らばり方の乱数）。年の中で ±10% の波（12か月周期）
  - 売り出し：毎年6月と11月に7日間、その間は注文が基本 3倍。置く日は月の後半（22〜28日）が基本
  - 1件の注文が返品になる確率は基本 10%（売り出しの注文も同じ）。売り出しの注文だけ 15%（1.5倍）の作りも数える
  - 返るまでの日数：形2・平均12日の連続の分布（基本）から引き、切り上げて1日以上。90日を超えたら90日
  - 記録は36か月＋その後4か月。36か月分の注文の返品はすべて返り終わってから数える
返品率の2つの数え方（月 m）：
  ① 売れた月に戻す：m に売れた注文のうち、あとで返品になった件数 ÷ m の注文の数
  ② 返ってきた月で数える：m に返ってきた返品の件数 ÷ m の注文の数
基本は36か月の記録を200回作り直す。確かめ：返るまでの平均（5・12・25日）× 売り出しの倍率（2・3・5倍）× 置く日（前半1〜7日・中ごろ12〜18日・後半22〜28日）の27通り、各40回。
seed 1438
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1438
SRC = "架空の通販の注文と返品（作成者が置いた注文の数・売り出し・返品の確率・返るまでの日数からの乱数、seed 1438）"
MONTHS, EXTRA = 36, 4
START = pd.Timestamp("2023-01-01")
END = START + pd.DateOffset(months=MONTHS + EXTRA)
DATES = pd.date_range(START, END - pd.Timedelta(days=1), freq="D")
ND = len(DATES)
MIDX = ((DATES.year - START.year) * 12 + DATES.month - 1).to_numpy()
DOM = DATES.day.to_numpy()
MON = DATES.month.to_numpy()
SALE_MONTHS = (6, 11)
REPS, GRID_REPS = 200, 40
TIMING = {"early": (1, 7), "mid": (12, 18), "late": (22, 28)}
TJP = {"early": "前半（1〜7日）", "mid": "中ごろ（12〜18日）", "late": "後半（22〜28日）"}


def r(x, d=4):
    return round(float(x), d) + 0.0


def sale_mask(timing):
    a, b = TIMING[timing]
    return np.isin(MON, SALE_MONTHS) & (DOM >= a) & (DOM <= b)


def one_run(rng, delay_mean=12.0, mult=3.0, timing="late", p=0.10, p_sale=None, keep=False):
    sale = sale_mask(timing)
    season = 1 + 0.10 * np.sin(2 * np.pi * (MIDX % 12) / 12)
    lam = 300 * season * np.where(sale, mult, 1.0)
    n = rng.poisson(lam)
    ps = np.where(sale, p if p_sale is None else p_sale, p)
    k = rng.binomial(n, ps)
    # 返品1件ごとの売れた日と返るまでの日数
    day_of = np.repeat(np.arange(ND), k)
    delay = np.minimum(np.ceil(rng.gamma(2.0, delay_mean / 2.0, len(day_of))).astype(int), 90)
    delay = np.maximum(delay, 1)
    back = day_of + delay
    ok = back < ND
    in36 = MIDX[day_of] < MONTHS
    sales_m = np.bincount(MIDX, weights=n, minlength=MONTHS + EXTRA)[:MONTHS]
    sold_m = np.bincount(MIDX[day_of], minlength=MONTHS + EXTRA)[:MONTHS]
    ret_m = np.bincount(MIDX[back[ok]], minlength=MONTHS + EXTRA)[:MONTHS]
    assert ok[MIDX[day_of] < MONTHS].all()  # 36か月分の返品はすべて記録の中で返り終わっている
    out = {"sales": sales_m, "rate_sold": sold_m / sales_m, "rate_back": ret_m / sales_m,
           "next_month_share": float((MIDX[back[in36]] > MIDX[day_of[in36]]).mean())}
    if keep:
        out["daily"] = pd.DataFrame({"date": DATES.strftime("%Y-%m-%d"), "orders": n, "returned_later": k, "sale_day": sale.astype(int)})
        rb = np.bincount(back[ok], minlength=ND)
        out["daily"]["returns_arrived"] = rb
    return out


def summarize(runs):
    sold = np.array([x["rate_sold"] for x in runs])
    back = np.array([x["rate_back"] for x in runs])
    months = np.arange(MONTHS)
    mo = (months % 12) + 1
    sale_m = np.isin(mo, SALE_MONTHS)
    next_m = np.isin(mo, [m + 1 for m in SALE_MONTHS])
    other = ~sale_m & ~next_m & (months > 0)
    diff = back - sold
    # その年で返品率がいちばん高い月が、売り出しの翌月か（年ごと）
    top_next, top_sale_sold = [], []
    for y in range(MONTHS // 12):
        sl = slice(12 * y, 12 * y + 12)
        top_next.append(np.isin((np.argmax(back[:, sl], 1) % 12) + 1, [m + 1 for m in SALE_MONTHS]))
        top_sale_sold.append(np.isin((np.argmax(sold[:, sl], 1) % 12) + 1, SALE_MONTHS))
    jump_back = back[:, next_m].mean(1) / back[:, other].mean(1)
    jump_sold = sold[:, next_m].mean(1) / sold[:, other].mean(1)
    return {"sold_sale_pct": 100 * sold[:, sale_m].mean(), "sold_next_pct": 100 * sold[:, next_m].mean(),
            "sold_other_pct": 100 * sold[:, other].mean(),
            "back_sale_pct": 100 * back[:, sale_m].mean(), "back_next_pct": 100 * back[:, next_m].mean(),
            "back_other_pct": 100 * back[:, other].mean(),
            "mean_abs_diff_pt": 100 * np.abs(diff[:, 1:]).mean(),
            "max_diff_pt": 100 * diff[:, 1:].max(1).mean(), "min_diff_pt": 100 * diff[:, 1:].min(1).mean(),
            "next_over_other_back": float(jump_back.mean()), "next_over_other_sold": float(jump_sold.mean()),
            "top_month_is_next_back_pct": 100 * np.mean(top_next), "top_month_is_sale_sold_pct": 100 * np.mean(top_sale_sold),
            "total36_back_over_sold": float(np.mean([x["rate_back"] @ x["sales"] / (x["rate_sold"] @ x["sales"]) for x in runs])),
            "next_month_share_pct": 100 * float(np.mean([x["next_month_share"] for x in runs]))}, sold, back


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    first = one_run(rng, keep=True)
    first["daily"].to_csv(DATA / "daily_one_run.csv", index=False)
    runs = [first] + [one_run(rng) for _ in range(REPS - 1)]
    base, sold, back = summarize(runs)
    runs15 = [one_run(rng, p_sale=0.15) for _ in range(REPS)]
    s15, sold15, back15 = summarize(runs15)
    runs_nosale = [one_run(rng, mult=1.0) for _ in range(REPS)]
    s1, _, _ = summarize(runs_nosale)

    mlab = [f"{2023 + m // 12}-{m % 12 + 1:02d}" for m in range(MONTHS)]
    mt = pd.DataFrame({"month": mlab, "orders_one_run": first["sales"].astype(int),
                       "sold_month_rate_one_run_pct": (100 * first["rate_sold"]).round(3),
                       "returned_month_rate_one_run_pct": (100 * first["rate_back"]).round(3),
                       "sold_month_rate_mean200_pct": (100 * sold.mean(0)).round(3),
                       "returned_month_rate_mean200_pct": (100 * back.mean(0)).round(3),
                       "sale15_sold_month_rate_mean200_pct": (100 * sold15.mean(0)).round(3),
                       "sale15_returned_month_rate_mean200_pct": (100 * back15.mean(0)).round(3)})
    mt.to_csv(RES / "monthly_two_ways.csv", index=False)

    def rr(d):
        return {k: r(v, 4) for k, v in d.items()}
    main = {"months": MONTHS, "reps": REPS, "base": rr(base), "sale_buyers_15pct": rr(s15), "no_sale": rr(s1),
            "one_run_max_back_month": mlab[int(np.argmax(first["rate_back"]))],
            "one_run_max_back_pct": r(100 * first["rate_back"].max(), 3),
            "one_run_min_back_month": mlab[int(np.argmin(first["rate_back"]))],
            "one_run_min_back_pct": r(100 * first["rate_back"].min(), 3),
            "one_run_sold_range_pct": [r(100 * first["rate_sold"].min(), 3), r(100 * first["rate_sold"].max(), 3)],
            "one_run_back_range_pct": [r(100 * first["rate_back"][1:].min(), 3), r(100 * first["rate_back"][1:].max(), 3)]}

    grid = []
    for dm in [5.0, 12.0, 25.0]:
        for mult in [2.0, 3.0, 5.0]:
            for tm in ["early", "mid", "late"]:
                g, _, _ = summarize([one_run(rng, dm, mult, tm) for _ in range(GRID_REPS)])
                grid.append({"delay_mean_days": dm, "sale_mult": mult, "timing": tm, **{k: r(v) for k, v in g.items()}})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)
    main["grid27_range"] = {k: [r(grid[k].min()), r(grid[k].max())] for k in
                            ["back_sale_pct", "back_next_pct", "sold_sale_pct", "next_over_other_back", "next_over_other_sold", "mean_abs_diff_pt",
                             "top_month_is_next_back_pct", "next_month_share_pct"]}
    main["grid_late_range_next_over_other"] = [r(grid[grid.timing == "late"].next_over_other_back.min()),
                                               r(grid[grid.timing == "late"].next_over_other_back.max())]
    main["grid_early_range_next_over_other"] = [r(grid[grid.timing == "early"].next_over_other_back.min()),
                                                r(grid[grid.timing == "early"].next_over_other_back.max())]
    main["grid_mid_range_next_over_other"] = [r(grid[grid.timing == "mid"].next_over_other_back.min()),
                                              r(grid[grid.timing == "mid"].next_over_other_back.max())]
    run_sec = round(time.time() - t0, 1)  # 結果のファイルには入れない（流し直しで変わるため）
    with open(RES / "a1438_main.json", "w", encoding="utf-8") as f:
        json.dump(main, f, ensure_ascii=False, indent=1)

    # 図1：1回目の36か月
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(MONTHS)
    ax.plot(x, 100 * first["rate_sold"], color=BLUE, marker="o", ms=3, label="① 売れた月に戻す")
    ax.plot(x, 100 * first["rate_back"], color=ORANGE, marker="o", ms=3, label="② 返ってきた月で数える")
    for m in x[np.isin((x % 12) + 1, SALE_MONTHS)]:
        ax.axvspan(m - 0.4, m + 0.4, color=LIGHT, alpha=0.5, lw=0)
    ax.axhline(10, color=GRAY, ls="--", lw=1)
    ax.text(1, 2.0, "灰色の破線：置いた返品の確率 10%", ha="left", fontsize=8, color=GRAY)
    ax.set_xticks(x[::3], [mlab[i] for i in x[::3]], fontsize=8)
    ax.set_ylim(0, max(100 * first["rate_back"].max(), 12) * 1.12)
    ax.set_ylabel("月ごとの返品率（%）")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("同じ記録の月ごとの返品率（1回目の36か月。薄い青の帯は売り出しの月、2023-01 の②は前の月の分がない）")
    save(fig, "a1438_monthly.png", SRC)

    # 図2：売り出しの月・翌月・ほかの月（200回の平均）
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, s, ttl in [(axs[0], base, "売り出しの注文も返品の確率10%"), (axs[1], s15, "売り出しの注文だけ返品の確率15%")]:
        cats = ["売り出しの月", "その翌月", "ほかの月"]
        a = [s["sold_sale_pct"], s["sold_next_pct"], s["sold_other_pct"]]
        b = [s["back_sale_pct"], s["back_next_pct"], s["back_other_pct"]]
        xx = np.arange(3)
        ax.bar(xx - 0.2, a, 0.38, color=BLUE, label="① 売れた月に戻す")
        ax.bar(xx + 0.2, b, 0.38, color=ORANGE, label="② 返ってきた月で数える")
        for i in range(3):
            ax.text(i - 0.2, a[i] + 0.2, f"{a[i]:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, b[i] + 0.2, f"{b[i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(xx, cats)
        ax.set_title(ttl, fontsize=11)
        ax.set_ylim(0, 25)
    axs[0].set_ylabel("返品率（%、200回の平均）")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("売り出しを月の後半に置いたとき、月ごとの返品率はどう見えるか（売り出しは注文3倍・7日間）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1438_sale_next.png", SRC)

    # 図3：27通り（②の翌月÷ほかの月）
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.7), sharey=True)
    for ax, tm in zip(axs, ["early", "mid", "late"]):
        for mult, c in [(2.0, LIGHT), (3.0, BLUE), (5.0, ORANGE)]:
            q = grid[(grid.timing == tm) & (grid.sale_mult == mult)]
            ax.plot(q.delay_mean_days, q.next_over_other_back, marker="o", color=c, label=f"注文{mult:.0f}倍")
        ax.axhline(1, color=GRAY, ls="--", lw=1)
        ax.set_xticks([5, 12, 25])
        ax.set_xlabel("返るまでの平均（日）")
        ax.set_title(f"売り出しを{TJP[tm]}")
    axs[0].set_ylabel("② 翌月の返品率÷ほかの月の返品率")
    axs[0].set_ylim(0, grid.next_over_other_back.max() * 1.1)
    axs[0].legend(fontsize=8)
    fig.suptitle("確かめ：返るまでの日数・売り出しの大きさ・置く日を変えた27通り（各40回の平均。①ではどれもほぼ1倍）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1438_grid.png", SRC)
    print(json.dumps(main, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
