"""1439 大きさ違いへの交換を「返品1件と売上1件」と数えるか、交換1件と数えるかで、返品率と売れた数はどれだけ動くのか？（架空のデータ）

作成者が置いた架空の通販の服と靴の12商品（1注文1品）。商品ごとに置いたもの：
  - 届いた品の大きさが合わない確率 f（基本 5〜35%、一様の乱数）と、不良の確率 0.02（どの商品も同じ）
  - 合わなかった人が大きさ違いへの交換を選ぶ割合 x（基本 0.3〜0.8）。選ばなければ返品して返金
  - 交換で届いた品もまた合わない確率 g（基本 0.25）。そのときも x の割合で交換、残りは返品して返金（交換は3回まで、4回目は返品）
  - 不良は返品して返金
  - 3か月の注文の数 800〜3,000（対数で一様）
記録の数え方：
  A 交換を「返品1件と売上1件」：返品＝返金の返品＋交換、売れた数＝注文＋交換で送った品、返品率＝返品÷売れた数
  B 交換1件（返品・売上に数えない）：返品＝返金の返品、売れた数＝注文、返品率＝返金の返品÷注文。交換は別に数える
  C 交換を返品にだけ数える（売上には足さない）：返品率＝（返金の返品＋交換）÷注文
  参考：合わなかったか不良だった注文の割合（作成者だけが知る「合わなかった注文」の割合）
基本は同じ12商品の記録を200回作り直す。確かめ：x（0.1〜0.4・0.3〜0.8・0.6〜0.95）× g（0.1・0.25・0.4）× f の散らばり（10〜20%・5〜35%・2〜50%）の27通り、
それぞれ商品の置き方を50回作り直す。seed 1439
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1439
SRC = "架空の通販の注文・返品・交換（作成者が置いた商品ごとの合わない確率・交換を選ぶ割合・交換後も合わない確率からの乱数、seed 1439）"
NAMES = ["シャツ", "ズボン", "スカート", "上着", "コート", "靴", "運動靴", "長靴", "手袋", "帽子", "肌着", "水着"]
P = len(NAMES)
DEFECT, MAXEX = 0.02, 3
REPS, STORES = 200, 50
DJP = {"A": "A 返品1件と売上1件", "B": "B 交換1件", "C": "C 返品にだけ数える"}


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_store(rng, x_rng=(0.3, 0.8), g=0.25, f_rng=(0.05, 0.35)):
    return dict(f=rng.uniform(*f_rng, P), x=rng.uniform(*x_rng, P), g=np.full(P, g),
                n=np.exp(rng.uniform(np.log(800), np.log(3000), P)).astype(int))


def simulate(rng, st, keep=False):
    rows = []
    res = {k: np.zeros(P) for k in ["orders", "refunds", "exchanges", "ex_orders", "bad_orders"]}
    for i in range(P):
        n = st["n"][i]
        defect = rng.random(n) < DEFECT
        nofit = (~defect) & (rng.random(n) < st["f"][i])
        exch = np.zeros(n, int)
        refund = defect.copy()
        active = nofit.copy()
        for step in range(MAXEX + 1):
            choose = active & (rng.random(n) < st["x"][i]) & (step < MAXEX)
            refund |= active & ~choose
            exch += choose
            active = choose & (rng.random(n) < st["g"][i])
        res["orders"][i] = n
        res["refunds"][i] = refund.sum()
        res["exchanges"][i] = exch.sum()
        res["ex_orders"][i] = (exch > 0).sum()
        res["bad_orders"][i] = (defect | nofit).sum()
        if keep:
            rows.append(pd.DataFrame({"product": NAMES[i], "defect": defect.astype(int), "did_not_fit": nofit.astype(int),
                                      "exchanges": exch, "refunded": refund.astype(int)}))
    o = res
    rates = {"A": (o["refunds"] + o["exchanges"]) / (o["orders"] + o["exchanges"]),
             "B": o["refunds"] / o["orders"],
             "C": (o["refunds"] + o["exchanges"]) / o["orders"],
             "bad": o["bad_orders"] / o["orders"],
             "exch_per_order": o["exchanges"] / o["orders"]}
    tot = {k: o[k].sum() for k in o}
    store = {"A": (tot["refunds"] + tot["exchanges"]) / (tot["orders"] + tot["exchanges"]),
             "B": tot["refunds"] / tot["orders"], "C": (tot["refunds"] + tot["exchanges"]) / tot["orders"],
             "bad": tot["bad_orders"] / tot["orders"],
             "sold_A_over_orders": (tot["orders"] + tot["exchanges"]) / tot["orders"],
             "net_A_minus_net_B": (tot["orders"] + tot["exchanges"] - tot["refunds"] - tot["exchanges"]) - (tot["orders"] - tot["refunds"]),
             "exchanges_per_ex_order": tot["exchanges"] / max(tot["ex_orders"], 1)}
    return rates, store, o, (pd.concat(rows, ignore_index=True) if keep else None)


def ranks(v):
    o = np.argsort(-v, kind="stable")
    rk = np.empty(len(v), int)
    rk[o] = np.arange(1, len(v) + 1)
    return rk


def rank_corr(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def compare(rates):
    out = {}
    for k in ["A", "B", "C"]:
        out[f"corr_{k}_bad"] = rank_corr(rates[k], rates["bad"])
        out[f"top3_{k}_bad"] = len(set(np.argsort(-rates[k])[:3]) & set(np.argsort(-rates["bad"])[:3]))
    out["corr_A_B"] = rank_corr(rates["A"], rates["B"])
    out["top3_A_B"] = len(set(np.argsort(-rates["A"])[:3]) & set(np.argsort(-rates["B"])[:3]))
    out["top1_same_A_B"] = float(np.argmax(rates["A"]) == np.argmax(rates["B"]))
    out["corr_A_C"] = rank_corr(rates["A"], rates["C"])
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    st = make_store(rng)
    rates1, store1, o1, rows = simulate(rng, st, keep=True)
    rows.to_csv(DATA / "orders_one_run.csv", index=False)
    pd.DataFrame({"product": NAMES, "orders": st["n"], "did_not_fit_prob": st["f"].round(4),
                  "exchange_choice": st["x"].round(4), "refit_fail_prob": st["g"]}).to_csv(DATA / "products.csv", index=False)

    recs, stores, allr = [], [], {k: [] for k in ["A", "B", "C", "bad", "exch_per_order"]}
    for _ in range(REPS):
        rt, sto, o, _ = simulate(rng, st)
        recs.append(compare(rt))
        stores.append(sto)
        for k in allr:
            allr[k].append(rt[k])
    R, S = pd.DataFrame(recs), pd.DataFrame(stores)
    mr = {k: np.mean(v, 0) for k, v in allr.items()}
    tab = pd.DataFrame({"product": NAMES, "orders": st["n"], "did_not_fit_prob_pct": (100 * st["f"]).round(2),
                        "exchange_choice": st["x"].round(3)})
    for k in ["bad", "A", "B", "C"]:
        tab[f"rate_{k}_pct"] = (100 * mr[k]).round(2)
    tab["exchanges_per_100_orders"] = (100 * mr["exch_per_order"]).round(2)
    for k in ["bad", "A", "B", "C"]:
        tab[f"rank_{k}"] = ranks(mr[k])
    tab = tab.sort_values("rank_bad")
    tab.to_csv(RES / "products_by_count.csv", index=False)

    main = {"products": P, "reps": REPS, "orders_total": int(st["n"].sum()),
            "store_mean_pct": {k: r(100 * S[k].mean(), 3) for k in ["A", "B", "C", "bad"]},
            "store_sold_A_over_orders": r(S["sold_A_over_orders"].mean()),
            "store_net_A_minus_net_B_max_abs": r(S["net_A_minus_net_B"].abs().max()),
            "store_exchanges_per_ex_order": r(S["exchanges_per_ex_order"].mean()),
            "store_one_run": {k: r(v) for k, v in store1.items()},
            "one_run_counts": {"orders": int(o1["orders"].sum()), "refunds": int(o1["refunds"].sum()),
                               "exchanges": int(o1["exchanges"].sum()), "exchange_orders": int(o1["ex_orders"].sum()),
                               "sold_A": int(o1["orders"].sum() + o1["exchanges"].sum()),
                               "net_A": int(o1["orders"].sum() + o1["exchanges"].sum() - o1["refunds"].sum() - o1["exchanges"].sum()),
                               "net_B": int(o1["orders"].sum() - o1["refunds"].sum())},
            "reps200_mean": {k: r(R[k].mean()) for k in R.columns},
            "reps200_min": {k: r(R[k].min()) for k in R.columns},
            "reps200_max": {k: r(R[k].max()) for k in R.columns},
            "product_rate_pct_range": {k: [r(100 * mr[k].min(), 2), r(100 * mr[k].max(), 2)] for k in ["A", "B", "C", "bad"]},
            "top3_names": {k: [NAMES[i] for i in np.argsort(-mr[k], kind="stable")[:3]] for k in ["A", "B", "C", "bad"]},
            "rank_corr_B_vs_exchange_choice_mean_rates": r(rank_corr(mr["B"] / mr["bad"], -st["x"]))}

    grid = []
    for xn, xr in [("0.1-0.4", (0.1, 0.4)), ("0.3-0.8", (0.3, 0.8)), ("0.6-0.95", (0.6, 0.95))]:
        for g in [0.1, 0.25, 0.4]:
            for fn, fr in [("10-20%", (0.10, 0.20)), ("5-35%", (0.05, 0.35)), ("2-50%", (0.02, 0.50))]:
                rr, ss = [], []
                for _ in range(STORES):
                    s2 = make_store(rng, xr, g, fr)
                    rt, sto, _, _ = simulate(rng, s2)
                    rr.append(compare(rt))
                    ss.append(sto)
                G, H = pd.DataFrame(rr), pd.DataFrame(ss)
                grid.append({"exchange_choice": xn, "refit_fail": g, "did_not_fit_range": fn,
                             "store_A_pct": r(100 * H["A"].mean(), 3), "store_B_pct": r(100 * H["B"].mean(), 3),
                             "store_C_pct": r(100 * H["C"].mean(), 3), "store_bad_pct": r(100 * H["bad"].mean(), 3),
                             "sold_A_over_orders": r(H["sold_A_over_orders"].mean()),
                             "corr_A_bad": r(G["corr_A_bad"].mean()), "corr_B_bad": r(G["corr_B_bad"].mean()),
                             "corr_C_bad": r(G["corr_C_bad"].mean()), "corr_A_B": r(G["corr_A_B"].mean()),
                             "top3_A_B": r(G["top3_A_B"].mean()), "top3_B_bad": r(G["top3_B_bad"].mean()),
                             "top3_A_bad": r(G["top3_A_bad"].mean())})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)
    main["grid27_range"] = {k: [r(grid[k].min()), r(grid[k].max())] for k in grid.columns[3:]}
    main["grid_A_over_B_store_range"] = [r((grid.store_A_pct / grid.store_B_pct).min()), r((grid.store_A_pct / grid.store_B_pct).max())]
    run_sec = round(time.time() - t0, 1)  # 結果のファイルには入れない（流し直しで変わるため）
    with open(RES / "a1439_main.json", "w", encoding="utf-8") as f:
        json.dump(main, f, ensure_ascii=False, indent=1)

    # 図1：店全体の返品率と売れた数
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ks = ["A", "B", "C"]
    v = [100 * S[k].mean() for k in ks]
    axs[0].bar([DJP[k] for k in ks], v, color=[ORANGE, BLUE, GREEN])
    for i, t in enumerate(v):
        axs[0].text(i, t + 0.3, f"{t:.2f}%", ha="center", fontsize=9)
    bad = 100 * S["bad"].mean()
    axs[0].axhline(bad, color=GRAY, ls="--", lw=1)
    axs[0].text(-0.45, max(v) * 1.18, f"灰色の破線：合わなかったか不良だった注文 {bad:.2f}%", ha="left", fontsize=8, color=GRAY)
    axs[0].set_ylim(0, max(v) * 1.25)
    axs[0].set_ylabel("12商品まとめた返品率（%、200回の平均）")
    axs[0].set_title("返品率")
    axs[0].tick_params(axis="x", labelsize=8)
    tot_o = o1["orders"].sum()
    vals = [int(tot_o + o1["exchanges"].sum()), int(tot_o)]
    nets = [int(tot_o + o1["exchanges"].sum() - o1["refunds"].sum() - o1["exchanges"].sum()), int(tot_o - o1["refunds"].sum())]
    xx = np.arange(2)
    axs[1].bar(xx - 0.2, vals, 0.38, color=LIGHT, label="売れた数")
    axs[1].bar(xx + 0.2, nets, 0.38, color=BLUE, label="売れた数−返品")
    for i in range(2):
        axs[1].text(i - 0.2, vals[i] * 1.01, f"{vals[i]:,}", ha="center", fontsize=8)
        axs[1].text(i + 0.2, nets[i] * 1.01, f"{nets[i]:,}", ha="center", fontsize=8)
    axs[1].set_xticks(xx, [DJP["A"], DJP["B"]], fontsize=8)
    axs[1].set_ylim(0, max(vals) * 1.15)
    axs[1].set_ylabel("品の数（1回目の記録）")
    axs[1].legend(fontsize=8, loc="lower right")
    axs[1].set_title("売れた数と、返品を引いた数")
    fig.suptitle("同じ注文・返品・交換の記録を、交換の数え方を変えて数えた", fontsize=11)
    fig.tight_layout()
    save(fig, "a1439_store.png", SRC)

    # 図2：商品ごとの順位（A と B と 合わなかった注文）
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    rk = {k: ranks(mr[k]) for k in ["bad", "A", "B"]}
    for i in range(P):
        y = [rk["bad"][i], rk["A"][i], rk["B"][i]]
        c = ORANGE if st["x"][i] >= np.median(st["x"]) else BLUE
        ax.plot([0, 1, 2], y, color=c, marker="o", ms=4, lw=1.6)
        ax.text(-0.06, y[0], f"{NAMES[i]}（交換を選ぶ {st['x'][i]:.2f}）", ha="right", va="center", fontsize=8)
        ax.text(2.06, y[2], NAMES[i], ha="left", va="center", fontsize=8)
    ax.set_xticks([0, 1, 2], ["合わなかったか\n不良だった注文の割合", DJP["A"], DJP["B"]])
    ax.set_ylim(P + 0.7, 0.3)
    ax.set_yticks([1, 4, 8, 12])
    ax.set_ylabel("高い順の順位（200回の平均の率で）")
    ax.set_xlim(-1.3, 2.6)
    ax.set_title("交換を選ぶ人の多い商品（橙）は、B では返品率が低く見える")
    save(fig, "a1439_rank_slope.png", SRC)

    # 図3：27通り
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.9))
    for xn, c in [("0.1-0.4", LIGHT), ("0.3-0.8", BLUE), ("0.6-0.95", ORANGE)]:
        q = grid[(grid.exchange_choice == xn) & (grid.did_not_fit_range == "5-35%")]
        axs[0].plot(q.refit_fail, q.sold_A_over_orders, marker="o", color=c, label=f"交換を選ぶ割合 {xn}")
        q2 = grid[(grid.exchange_choice == xn) & (grid.refit_fail == 0.25)]
        axs[1].plot(np.arange(3), q2.corr_B_bad, marker="o", color=c, label=f"B（交換を選ぶ {xn}）")
        axs[1].plot(np.arange(3), q2.corr_A_bad, marker="s", ls="--", color=c, label=f"A（交換を選ぶ {xn}）")
    axs[0].axhline(1, color=GRAY, ls="--", lw=1)
    axs[0].set_xticks([0.1, 0.25, 0.4])
    axs[0].set_xlabel("交換で届いた品もまた合わない確率")
    axs[0].set_ylabel("A の売れた数÷注文の数")
    axs[0].set_ylim(0.95, grid.sold_A_over_orders.max() * 1.03)
    axs[0].legend(fontsize=7.5)
    axs[0].set_title("A で売れた数はどれだけ膨らむか\n（合わない確率 5〜35%）")
    axs[1].set_xticks([0, 1, 2], ["10〜20%", "5〜35%", "2〜50%"])
    axs[1].set_xlabel("商品ごとの合わない確率の範囲")
    axs[1].set_ylabel("合わなかった注文の割合との順位の相関")
    axs[1].set_ylim(0, 1.05)
    axs[1].legend(fontsize=6.5, ncol=2, loc="lower right")
    axs[1].set_title("商品の順位が「合わなかった注文」と合うか\n（交換後も合わない確率 0.25）")
    fig.suptitle("確かめ：置き方を変えた27通り（それぞれ商品の置き方を50回作り直した平均）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1439_grid.png", SRC)
    print(json.dumps(main, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
