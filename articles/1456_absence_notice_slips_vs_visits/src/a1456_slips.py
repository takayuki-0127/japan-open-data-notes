"""1456 不在の数を、入れた不在の知らせの紙の枚数で数えるか、訪問の記録で数えるかで、何件ずれるのか？（架空のデータ）

作成者が置いた架空の配送の拠点の、60日分（月曜始まりの8週と4日）の訪問の記録。
置いたもの（基本）：
  - 1日の訪問（届け先を1回訪ねること）：平均1,000件×曜日の倍率（月1.25・火1.0・水0.95・木0.95・金1.05・土1.1・日0.9）、
    まれに起きることの回数の散らばり方の乱数
  - 1回の訪問で届ける伝票（送り主ごとの荷物）の数：1＋（平均 λ の回数の乱数）、λ は曜日で月0.45・土0.3・ほか0.2（基本の倍率1）
  - 家にいない割合：日ごとに 18%＋（左右対称の山の形の乱数、散らばり2ポイント）
  - 届け先の種類：置き場所を指定した届け先15%（家にいなければ置き場所に届け、紙は入れない）、
    知らせを紙でなく通知で受ける届け先10%（持ち帰るが紙は入れない）、ほか75%（持ち帰り、伝票ごとに1枚の紙を入れる）
数え方：
  ① 訪問の記録で、家にいなかった訪問の数
  ② 訪問の記録で、持ち帰りになった訪問の数（置き場所に届けた分を除く）
  ③ 入れた不在の知らせの紙の枚数
  ④ 持ち帰った伝票の数
確かめ：置き場所の割合（0・15・30%）× 通知の割合（0・10・20%）× 伝票の多さの倍率（0・1・2）の27通り、各60日を20回。seed 1456
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1456
SRC = "出典：架空の配送の拠点（作成者が置いた訪問の数・家にいない割合・届け先の種類・伝票の数からの乱数、seed 1456）"
DAYS = 60
WD = ["月", "火", "水", "木", "金", "土", "日"]
VOL = np.array([1.25, 1.0, 0.95, 0.95, 1.05, 1.1, 0.9])
LAM = np.array([0.45, 0.2, 0.2, 0.2, 0.2, 0.3, 0.2])
COUNTS = ["not_home_visits", "taken_back_visits", "paper_slips", "taken_back_invoices"]
JP = {"not_home_visits": "①家にいなかった訪問", "taken_back_visits": "②持ち帰りの訪問",
      "paper_slips": "③知らせの紙の枚数", "taken_back_invoices": "④持ち帰った伝票"}


def r(x, d=4):
    return round(float(x), d) + 0.0


def rank_corr(a, b):
    ra = pd.Series(a).rank().values; rb = pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def run(rng, spot=0.15, app=0.10, lam_mult=1.0, keep_visits=False):
    rows, vis = [], []
    for d in range(DAYS):
        w = d % 7
        n = rng.poisson(1000 * VOL[w])
        p = 0.18 + rng.normal(0, 0.02)
        k = 1 + rng.poisson(LAM[w] * lam_mult, n)
        u = rng.random(n)
        typ = np.where(u < spot, 1, np.where(u < spot + app, 2, 0))  # 1 置き場所 2 通知 0 ほか
        nh = rng.random(n) < p
        back = nh & (typ != 1)
        slips = np.where(nh & (typ == 0), k, 0)
        rows.append(dict(day=d + 1, weekday=WD[w], visits=n, invoices=int(k.sum()), not_home_share_set=r(p, 4),
                         not_home_visits=int(nh.sum()), taken_back_visits=int(back.sum()),
                         paper_slips=int(slips.sum()), taken_back_invoices=int((k * back).sum()),
                         spot_not_home=int((nh & (typ == 1)).sum()), app_not_home=int((nh & (typ == 2)).sum()),
                         extra_slips_multi=int(np.where(nh & (typ == 0), k - 1, 0).sum())))
        if keep_visits and d == 0:
            vis = pd.DataFrame(dict(visit_id=np.arange(1, n + 1), recipient_type=typ, invoices=k,
                                    not_home=nh.astype(int), taken_back=back.astype(int), paper_slips=slips))
    return pd.DataFrame(rows), vis


def compare(df):
    a, c = df.not_home_visits.values, df.paper_slips.values
    b = df.taken_back_visits.values
    da = np.sign(np.diff(a)); dc = np.sign(np.diff(c)); db = np.sign(np.diff(b))
    return dict(
        diff_slips_minus_nothome_mean=r((c - a).mean(), 2),
        diff_slips_minus_takenback_mean=r((c - b).mean(), 2),
        rank_corr_slips_vs_nothome=r(rank_corr(a, c), 4),
        rank_corr_slips_vs_takenback=r(rank_corr(b, c), 4),
        direction_differs_slips_vs_nothome_pct=r(100 * np.mean(da != dc), 2),
        direction_differs_slips_vs_takenback_pct=r(100 * np.mean(db != dc), 2),
        top_day_same_slips_vs_nothome=int(np.argmax(a) == np.argmax(c)),
    )


def main():
    rng = np.random.default_rng(SEED)
    df, vis = run(rng, keep_visits=True)
    df.to_csv(DATA / "daily_counts.csv", index=False)
    vis.to_csv(DATA / "visits_day1.csv", index=False)
    df["rate_not_home_pct"] = (100 * df.not_home_visits / df.visits).round(3)
    df["rate_slips_per_visit_pct"] = (100 * df.paper_slips / df.visits).round(3)
    m = {c: r(df[c].mean(), 2) for c in COUNTS + ["visits", "invoices", "spot_not_home", "app_not_home", "extra_slips_multi"]}
    # 式どおりの見込み（基本の置き方、曜日の平均で）
    vol = 1000 * VOL.mean()
    exp_nh = 1000 * 0.18 * VOL.mean()
    exp_slip = 1000 * 0.18 * 0.75 * (VOL * (1 + LAM)).mean()
    main_ = dict(days=DAYS, mean_per_day=m,
                 formula_not_home_per_day=r(exp_nh, 2), formula_slips_per_day=r(exp_slip, 2),
                 diff_decomp_mean=dict(minus_spot=r(-df.spot_not_home.mean(), 2), minus_app=r(-df.app_not_home.mean(), 2),
                                       plus_multi_invoice=r(df.extra_slips_multi.mean(), 2)),
                 slips_over_nothome_ratio_mean=r((df.paper_slips / df.not_home_visits).mean(), 4),
                 slips_over_nothome_ratio_min=r((df.paper_slips / df.not_home_visits).min(), 4),
                 slips_over_nothome_ratio_max=r((df.paper_slips / df.not_home_visits).max(), 4),
                 diff_slips_minus_nothome_min=int((df.paper_slips - df.not_home_visits).min()),
                 diff_slips_minus_nothome_max=int((df.paper_slips - df.not_home_visits).max()),
                 diff_slips_minus_takenback_min=int((df.paper_slips - df.taken_back_visits).min()),
                 diff_slips_minus_takenback_max=int((df.paper_slips - df.taken_back_visits).max()),
                 rate_not_home_pct_mean=r(df.rate_not_home_pct.mean(), 2),
                 rate_slips_per_visit_pct_mean=r(df.rate_slips_per_visit_pct.mean(), 2),
                 **compare(df))
    # 曜日ごと
    wd = df.groupby("weekday", sort=False)[COUNTS + ["visits"]].mean().round(2)
    wd["diff_slips_minus_nothome"] = (wd.paper_slips - wd.not_home_visits).round(2)
    wd["slips_over_nothome"] = (wd.paper_slips / wd.not_home_visits).round(4)
    wd = wd.reindex(WD)
    wd.to_csv(RES / "by_weekday.csv")
    main_["mon_over_thu_not_home"] = r(wd.loc["月", "not_home_visits"] / wd.loc["木", "not_home_visits"], 3)
    main_["mon_over_thu_slips"] = r(wd.loc["月", "paper_slips"] / wd.loc["木", "paper_slips"], 3)
    main_["weekday_most_not_home"] = wd.not_home_visits.idxmax()
    main_["weekday_most_slips"] = wd.paper_slips.idxmax()
    main_["weekday_diff_min"] = dict(weekday=wd.diff_slips_minus_nothome.idxmin(), value=float(wd.diff_slips_minus_nothome.min()))
    main_["weekday_diff_max"] = dict(weekday=wd.diff_slips_minus_nothome.idxmax(), value=float(wd.diff_slips_minus_nothome.max()))
    # 20回作り直し（基本）
    reps = [compare(run(np.random.default_rng(SEED * 100 + i))[0]) for i in range(20)]
    rp = pd.DataFrame(reps)
    main_["reps20_base"] = {c: r(rp[c].mean(), 4) for c in rp.columns}
    # 確かめ 27通り
    grid = []
    for sp in [0.0, 0.15, 0.30]:
        for ap in [0.0, 0.10, 0.20]:
            for lm in [0.0, 1.0, 2.0]:
                res = []
                for i in range(20):
                    g = np.random.default_rng(SEED * 1000 + len(grid) * 20 + i)
                    dd = run(g, spot=sp, app=ap, lam_mult=lm)[0]
                    c = compare(dd)
                    c["ratio"] = (dd.paper_slips / dd.not_home_visits).mean()
                    res.append(c)
                rr = pd.DataFrame(res)
                grid.append(dict(spot_share=sp, app_share=ap, invoice_mult=lm,
                                 diff_slips_minus_nothome=r(rr.diff_slips_minus_nothome_mean.mean(), 2),
                                 slips_over_nothome=r(rr.ratio.mean(), 4),
                                 rank_corr=r(rr.rank_corr_slips_vs_nothome.mean(), 4),
                                 direction_differs_pct=r(rr.direction_differs_slips_vs_nothome_pct.mean(), 2)))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    main_["grid"] = dict(diff_min=r(gdf.diff_slips_minus_nothome.min(), 2), diff_max=r(gdf.diff_slips_minus_nothome.max(), 2),
                         ratio_min=r(gdf.slips_over_nothome.min(), 4), ratio_max=r(gdf.slips_over_nothome.max(), 4),
                         direction_min_pct=r(gdf.direction_differs_pct.min(), 2), direction_max_pct=r(gdf.direction_differs_pct.max(), 2),
                         rank_corr_min=r(gdf.rank_corr.min(), 4), rank_corr_max=r(gdf.rank_corr.max(), 4),
                         all_zero_setting=gdf[(gdf.spot_share == 0) & (gdf.app_share == 0) & (gdf.invoice_mult == 0)].iloc[0].to_dict(),
                         near_zero_diff=gdf[(gdf.spot_share + gdf.app_share + gdf.invoice_mult) > 0].loc[lambda x: x.diff_slips_minus_nothome.abs().idxmin()].to_dict())
    with open(RES / "a1456_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1, default=float)
    df.to_csv(RES / "daily_counts_with_rates.csv", index=False)

    # 図1：日ごとの4つの数
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c, col, ls in [("not_home_visits", BLUE, "-"), ("taken_back_visits", GREEN, "-"),
                       ("paper_slips", ORANGE, "-"), ("taken_back_invoices", GRAY, "--")]:
        ax.plot(df.day, df[c], ls, color=col, lw=1.4, label=JP[c])
    ax.set_ylim(0, df[COUNTS].max().max() * 1.15)
    ax.set_xlabel("日（1日目は月曜）"); ax.set_ylabel("1日の件数")
    ax.set_title("同じ日の不在も、数え方で件数が違い、日ごとの上下も合わない日がある")
    ax.legend(fontsize=8.5, ncol=4, frameon=False, loc="upper left")
    save(fig, "a1456_daily.png", SRC + "　60日")
    # 図2：ずれの内訳（曜日ごと）
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dec = df.groupby("weekday", sort=False)[["spot_not_home", "app_not_home", "extra_slips_multi"]].mean().reindex(WD)
    x = np.arange(7)
    ax.bar(x - 0.27, -dec.spot_not_home, 0.27, color=GREEN, label="置き場所に届けた訪問（紙なし）")
    ax.bar(x, -dec.app_not_home, 0.27, color=GRAY, label="通知で知らせた訪問（紙なし）")
    ax.bar(x + 0.27, dec.extra_slips_multi, 0.27, color=ORANGE, label="伝票が2つ以上で増えた紙")
    ax.plot(x, wd.diff_slips_minus_nothome.values, "D", color=INK, label="差し引き（③−①）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([w + "曜" for w in WD])
    ax.set_ylabel("③紙の枚数−①家にいなかった訪問（件/日）")
    ax.set_title("紙の枚数のずれは、減る分と増える分の差し引き（曜日ごとの平均）")
    ax.set_ylim(-45, 95)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1456_breakdown.png", SRC + "　60日の曜日ごとの平均")
    # 図3：27通りで前の日との上下が合わない割合
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(gdf))
    colors = [BLUE if lm == 0 else (ORANGE if lm == 1 else INK) for lm in gdf.invoice_mult]
    ax.bar(xx, gdf.direction_differs_pct, color=colors)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{int(s*100)}%/{int(a*100)}%/×{m:g}" for s, a, m in zip(gdf.spot_share, gdf.app_share, gdf.invoice_mult)],
                       rotation=90, fontsize=7)
    ax.set_ylim(0, max(gdf.direction_differs_pct.max() * 1.15, 1))
    ax.set_ylabel("前の日との上下が①と③で合わない日（%）")
    ax.set_xlabel("置き場所の割合 / 通知の割合 / 伝票の多さの倍率")
    ax.set_title("27通りの置き方で、①と③の日ごとの上下が食い違う割合")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="伝票はいつも1つ（×0）"), Patch(color=ORANGE, label="×1（基本）"), Patch(color=INK, label="×2")],
              fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1456_grid.png", SRC + "　27通り、各60日を20回", y=-0.2)
    print(json.dumps(main_, ensure_ascii=False, indent=1, default=float))
    print(wd.to_string()); print(gdf.to_string())


if __name__ == "__main__":
    main()
