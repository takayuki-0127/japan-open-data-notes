"""1333 注文がいちばん多く振れた月に備えて立てた計画は、ふだんの月の使い残しを、平均の注文で立てた計画よりどれだけ増やしているのか？（架空のデータ）

作成者が置いた架空の工場。品A〜Fの6品を、材料X・Yを使って1か月分まとめて作る（作った品は翌月に持ち越さない）。
  1個あたりの材料：X＝2,3,1,4,2,3　Y＝3,1,2,2,4,1（品A〜F）
  平均の注文の数：150,120,100,80,60,40個（合計550個）
  材料の上限：平均の注文をちょうど作るのに要る量の1.25倍（基本）
毎月の注文＝平均×（全部の品にかかる月の振れ）×（品ごとの振れ）。振れはどちらも対数が正規分布で、平均は1。
  基本は、月の振れの大きさ0.10・品ごとの振れの大きさ0.15（対数の標準偏差）。注文は整数に丸める。
計画は、過去36か月の注文の記録から立てる。どれも「材料の上限の中で、見込んだ注文に対して足りない個数がいちばん少なくなる作る量」を計算で選ぶ（作る量は見込んだ注文まで、個数は小数のまま）。
  ①平均の計画：過去36か月の注文の平均を見込みにする
  ②いちばん多い月の計画：過去36か月で注文の合計がいちばん多かった月の注文を見込みにする
  ③品ごとにいちばん多い計画（参考）：品ごとに、過去36か月でいちばん多かった注文を見込みにする
これからの200か月の注文で、使い残し（作ったのに注文が来なかった個数）と足りない個数を数える。
「ふだんの月」＝200か月のうち、注文の合計が25〜75%点の間の月。「多い月」＝注文の合計が上位5%の月。
記録の取り直しを300回。確かめ：月の振れ0.05・0.10・0.20×品ごとの振れ0.05・0.15・0.30×記録の長さ12・36か月（各100回）、材料の上限1.1・1.25・1.5・3.0倍。seed 1333
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1333
SRC = "架空の工場の1か月の作る量の計画（作成者が置いた注文の平均と振れからの乱数、seed 1333）"
PRODUCTS = ["品A", "品B", "品C", "品D", "品E", "品F"]
USE = np.array([[2, 3, 1, 4, 2, 3], [3, 1, 2, 2, 4, 1]], dtype=float)
MEAN = np.array([150, 120, 100, 80, 60, 40], dtype=float)
BASE = {"sc": 0.10, "so": 0.15, "hist": 36, "cap": 1.25}
N_BASE, N_GRID, N_FUT = 300, 100, 200
PLANS = {"mean": "①平均の計画", "peak": "②いちばん多い月の計画", "each": "③品ごとにいちばん多い計画"}


def r(x, d=2):
    return round(float(x), d) + 0.0


def orders(rng, T, sc, so):
    f = np.exp(rng.normal(-sc ** 2 / 2, sc, (T, 1)))
    e = np.exp(rng.normal(-so ** 2 / 2, so, (T, len(MEAN))))
    return np.round(MEAN * f * e)


def plan(dhat, limit):
    res = linprog(-np.ones(len(MEAN)), A_ub=USE, b_ub=limit, bounds=list(zip(np.zeros(len(MEAN)), dhat)),
                  method="highs")
    return np.clip(res.x, 0, dhat)


def one(rng, sc, so, hist, cap):
    limit = USE @ MEAN * cap
    H = orders(rng, hist, sc, so)
    F = orders(rng, N_FUT, sc, so)
    dh = {"mean": H.mean(axis=0), "peak": H[H.sum(axis=1).argmax()], "each": H.max(axis=0)}
    X = {k: plan(v, limit) for k, v in dh.items()}
    tot = F.sum(axis=1)
    q25, q75, q95 = np.quantile(tot, [0.25, 0.75, 0.95])
    groups = {"ordinary": (tot >= q25) & (tot <= q75), "big": tot >= q95, "all": np.ones(len(tot), bool)}
    out = {}
    for k, x in X.items():
        left = np.clip(x - F, 0, None).sum(axis=1)
        short = np.clip(F - x, 0, None).sum(axis=1)
        out[k] = {"make": x.sum(), **{f"left_{g}": left[m].mean() for g, m in groups.items()},
                  **{f"short_{g}": short[m].mean() for g, m in groups.items()}}
    return out, X, F, H


def summarize(lst):
    df = {k: pd.DataFrame([o[k] for o in lst]) for k in PLANS}
    return {k: d.mean() for k, d in df.items()}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base, ex = [], None
    for i in range(N_BASE):
        out, X, F, H = one(rng, BASE["sc"], BASE["so"], BASE["hist"], BASE["cap"])
        base.append(out)
        if i == 0:
            ex = (X, F, H)
    s = summarize(base)
    rows = []
    for k, lab in PLANS.items():
        v = s[k]
        rows.append({"plan": lab, "make_total": r(v["make"], 1),
                     "leftover_ordinary": r(v["left_ordinary"], 1), "shortage_ordinary": r(v["short_ordinary"], 1),
                     "leftover_big": r(v["left_big"], 1), "shortage_big": r(v["short_big"], 1),
                     "leftover_all": r(v["left_all"], 1), "shortage_all": r(v["short_all"], 1)})
    bdf = pd.DataFrame(rows)
    bdf.to_csv(RES / "base_plans.csv", index=False)
    inc = np.array([o["peak"]["left_ordinary"] - o["mean"]["left_ordinary"] for o in base])
    dec = np.array([o["mean"]["short_ordinary"] - o["peak"]["short_ordinary"] for o in base])
    pd.DataFrame({"rep": np.arange(1, N_BASE + 1),
                  "make_mean": [r(o["mean"]["make"], 1) for o in base],
                  "make_peak": [r(o["peak"]["make"], 1) for o in base],
                  "leftover_ordinary_mean": [r(o["mean"]["left_ordinary"], 2) for o in base],
                  "leftover_ordinary_peak": [r(o["peak"]["left_ordinary"], 2) for o in base],
                  "shortage_ordinary_mean": [r(o["mean"]["short_ordinary"], 2) for o in base],
                  "shortage_ordinary_peak": [r(o["peak"]["short_ordinary"], 2) for o in base]}
                 ).to_csv(DATA / "base_reps.csv", index=False)

    # 1回目の例：計画の中身と、注文の合計で分けた月ごとの使い残し・足りない個数
    X, F, H = ex
    pd.DataFrame({"product": PRODUCTS, "mean_order": MEAN, "hist_mean": np.round(H.mean(axis=0), 2),
                  "hist_peak_month": H[H.sum(axis=1).argmax()], "make_mean": np.round(X["mean"], 2),
                  "make_peak": np.round(X["peak"], 2), "make_each": np.round(X["each"], 2)}
                 ).to_csv(DATA / "rep1_plans.csv", index=False)
    tot = F.sum(axis=1)
    order = np.argsort(tot)
    bins = np.array_split(order, 10)
    brow = []
    for j, idx in enumerate(bins):
        rr = {"decile": j + 1, "orders_total_mean": r(tot[idx].mean(), 1)}
        for k in ("mean", "peak"):
            rr[f"leftover_{k}"] = r(np.clip(X[k] - F[idx], 0, None).sum(axis=1).mean(), 1)
            rr[f"shortage_{k}"] = r(np.clip(F[idx] - X[k], 0, None).sum(axis=1).mean(), 1)
        brow.append(rr)
    bins_df = pd.DataFrame(brow)
    bins_df.to_csv(RES / "rep1_by_total.csv", index=False)

    # 確かめ
    rng2 = np.random.default_rng(SEED + 1)
    grid = []
    for sc in (0.05, 0.10, 0.20):
        for so in (0.05, 0.15, 0.30):
            for hist in (12, 36):
                lst = [one(rng2, sc, so, hist, BASE["cap"])[0] for _ in range(N_GRID)]
                g = summarize(lst)
                grid.append({"month_swing": sc, "product_swing": so, "history_months": hist, "cap": BASE["cap"],
                             "make_mean": r(g["mean"]["make"], 1), "make_peak": r(g["peak"]["make"], 1),
                             "leftover_ordinary_mean": r(g["mean"]["left_ordinary"], 1),
                             "leftover_ordinary_peak": r(g["peak"]["left_ordinary"], 1),
                             "leftover_increase": r(g["peak"]["left_ordinary"] - g["mean"]["left_ordinary"], 1),
                             "shortage_ordinary_mean": r(g["mean"]["short_ordinary"], 1),
                             "shortage_ordinary_peak": r(g["peak"]["short_ordinary"], 1),
                             "shortage_big_mean": r(g["mean"]["short_big"], 1),
                             "shortage_big_peak": r(g["peak"]["short_big"], 1)})
    for cap in (1.1, 1.5, 3.0):
        lst = [one(rng2, BASE["sc"], BASE["so"], BASE["hist"], cap)[0] for _ in range(N_GRID)]
        g = summarize(lst)
        grid.append({"month_swing": BASE["sc"], "product_swing": BASE["so"], "history_months": BASE["hist"], "cap": cap,
                     "make_mean": r(g["mean"]["make"], 1), "make_peak": r(g["peak"]["make"], 1),
                     "leftover_ordinary_mean": r(g["mean"]["left_ordinary"], 1),
                     "leftover_ordinary_peak": r(g["peak"]["left_ordinary"], 1),
                     "leftover_increase": r(g["peak"]["left_ordinary"] - g["mean"]["left_ordinary"], 1),
                     "shortage_ordinary_mean": r(g["mean"]["short_ordinary"], 1),
                     "shortage_ordinary_peak": r(g["peak"]["short_ordinary"], 1),
                     "shortage_big_mean": r(g["mean"]["short_big"], 1),
                     "shortage_big_peak": r(g["peak"]["short_big"], 1)})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    g18 = gdf.iloc[:18]

    sm, sp = s["mean"], s["peak"]
    main_res = {"base": {"reps": N_BASE, "future_months": N_FUT, "mean_orders_total": r(MEAN.sum(), 0),
                         "make_mean": r(sm["make"], 1), "make_peak": r(sp["make"], 1), "make_each": r(s["each"]["make"], 1),
                         "leftover_ordinary_mean": r(sm["left_ordinary"], 1), "leftover_ordinary_peak": r(sp["left_ordinary"], 1),
                         "leftover_ordinary_increase": r(sp["left_ordinary"] - sm["left_ordinary"], 1),
                         "leftover_ordinary_ratio": r(sp["left_ordinary"] / sm["left_ordinary"], 2),
                         "leftover_ordinary_increase_pct_of_mean_orders": r((sp["left_ordinary"] - sm["left_ordinary"]) / MEAN.sum() * 100, 2),
                         "shortage_ordinary_mean": r(sm["short_ordinary"], 1), "shortage_ordinary_peak": r(sp["short_ordinary"], 1),
                         "shortage_big_mean": r(sm["short_big"], 1), "shortage_big_peak": r(sp["short_big"], 1),
                         "leftover_big_mean": r(sm["left_big"], 1), "leftover_big_peak": r(sp["left_big"], 1),
                         "increase_p10": r(np.quantile(inc, 0.1), 1), "increase_p90": r(np.quantile(inc, 0.9), 1),
                         "shortage_decrease_ordinary": r(dec.mean(), 1),
                         "leftover_ordinary_each": r(s["each"]["left_ordinary"], 1),
                         "shortage_ordinary_each": r(s["each"]["short_ordinary"], 1)},
                "example_rep1": {"make_mean": r(X["mean"].sum(), 1), "make_peak": r(X["peak"].sum(), 1),
                                 "hist_peak_total": r(H.sum(axis=1).max(), 0), "hist_mean_total": r(H.sum(axis=1).mean(), 1)},
                "grid_summary": {"leftover_increase_min": r(g18.leftover_increase.min(), 1),
                                 "leftover_increase_max": r(g18.leftover_increase.max(), 1),
                                 "rows_peak_more_shortage_ordinary": int((g18.shortage_ordinary_peak > g18.shortage_ordinary_mean).sum()),
                                 "rows_peak_less_shortage_big": int((g18.shortage_big_peak < g18.shortage_big_mean).sum()),
                                 "cap_rows": gdf.iloc[18:][["cap", "leftover_increase", "make_peak"]].to_dict("records")}}

    # 図1：ふだんの月と多い月
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, g, ttl in zip(axes, ("ordinary", "big"), ("ふだんの月（注文の合計が25〜75%点）", "多い月（注文の合計が上位5%）")):
        xx = np.arange(2); w = 0.36
        lv = [s["mean"][f"left_{g}"], s["peak"][f"left_{g}"]]
        sv = [s["mean"][f"short_{g}"], s["peak"][f"short_{g}"]]
        b1 = ax.bar(xx - w / 2, lv, w, color=BLUE, label="使い残し（作ったのに注文が来なかった個数）")
        b2 = ax.bar(xx + w / 2, sv, w, color=ORANGE, label="足りない個数")
        for bb, v in list(zip(b1, lv)) + list(zip(b2, sv)):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_xticks(xx); ax.set_xticklabels(["①平均の計画", "②いちばん多い月の計画"])
        ax.set_title(ttl, fontsize=11)
    axes[0].set_ylabel("1か月あたりの個数（300回の平均）")
    axes[0].set_ylim(0, max(bdf[["leftover_ordinary", "shortage_ordinary", "leftover_big", "shortage_big"]].max()) * 1.2)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("ふだんの月と多い月の使い残しと足りない個数（記録36か月、300回）", fontsize=13, y=1.04)
    save(fig, "a1333_ordinary_big.png", "出典：" + SRC)

    # 図2：1回目の例、注文の合計で10に分けた月
    fig, ax = plt.subplots(figsize=(8, 4))
    xx = bins_df.decile
    ax.plot(xx, bins_df.leftover_mean, "-o", color=BLUE, label="使い残し：①平均の計画")
    ax.plot(xx, bins_df.leftover_peak, "--o", color=BLUE, mfc="white", label="使い残し：②いちばん多い月の計画")
    ax.plot(xx, bins_df.shortage_mean, "-s", color=ORANGE, label="足りない個数：①平均の計画")
    ax.plot(xx, bins_df.shortage_peak, "--s", color=ORANGE, mfc="white", label="足りない個数：②いちばん多い月の計画")
    ax.axvspan(3.5, 7.5, color=LIGHT, alpha=0.3, lw=0)
    ax.text(5.5, ax.get_ylim()[1] * 0.95, "ふだんの月のあたり", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xx); ax.set_xticklabels([f"{j}" for j in xx])
    ax.set_xlabel("注文の合計の少ない順に10組に分けた月（1＝少ない、10＝多い）")
    ax.set_ylabel("1か月あたりの個数（各20か月の平均）")
    ax.set_ylim(0, None)
    ax.set_title("1回目の例：注文の多さで分けた月ごとの使い残しと足りない個数")
    ax.legend(fontsize=8, frameon=False, loc="center left")
    save(fig, "a1333_rep1_by_total.png", "出典：" + SRC)

    # 図3：確かめ（記録36か月）
    fig, ax = plt.subplots(figsize=(8, 4))
    g36 = g18[g18.history_months == 36]
    xx = np.arange(3); w = 0.27
    for j, (so, c) in enumerate(zip((0.05, 0.15, 0.30), (LIGHT, BLUE, INK))):
        v = [g36[(g36.month_swing == sc) & (g36.product_swing == so)].leftover_increase.iloc[0] for sc in (0.05, 0.10, 0.20)]
        bs = ax.bar(xx + (j - 1) * w, v, w, color=c, label=f"品ごとの振れ {so:.2f}")
        for bb, vv in zip(bs, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 1, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(["月の振れ 0.05", "月の振れ 0.10", "月の振れ 0.20"])
    ax.set_ylim(0, g36.leftover_increase.max() * 1.2)
    ax.set_ylabel("ふだんの月の使い残しの増え（個／月）")
    ax.set_title("②が①より増やした、ふだんの月の使い残し（記録36か月、各100回）")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1333_grid.png", "出典：" + SRC)

    json.dump(main_res, open(RES / "a1333_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(main_res, ensure_ascii=False, default=float))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
