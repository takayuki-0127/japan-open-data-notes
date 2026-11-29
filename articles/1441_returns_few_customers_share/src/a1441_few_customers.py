"""1441 返品の多い少しの人が返品の何割を占め、その人たちが多く買った商品の返品率をどれだけ押し上げるのか？（架空のデータ）

作成者が置いた架空の通販の半年分の買い物と返品。客は返品のしやすさと商品の選び方だけが違い、年齢・性別などの属性は置かない。
置いたもの：
  - 客 2万人。半年の買う品の数＝1＋（平均 λ−1 の数の乱数）、λ は基本 5。買う品の数は返品のしやすさと関係させない
  - 客ごとの返品のしやすさの倍率 m＝exp(σz−σ²/2)（z は平均0・散らばり1の乱数、m の平均は1）。σ は基本 0.8
  - 商品 30 品。商品そのものの返品の起きやすさ p は 5%〜25% を等間隔に置く（品01 が 5%、品30 が 25%）
  - 商品群A（品03・08・13・18・23・28 の6品）は、返品しやすい客ほど多く選ぶ：
    1回の買い物で群Aを選ぶ重みを exp(τz) 倍する（τ は基本 0.5）。群の中・群の外の品はそれぞれ等しく選ぶ
  - 1つの品が返る確率＝min(p×m, 0.95)
数えるもの：
  - 返品の数の多い順に並べた上位1%・5%・10%の客が、返品・買った品のそれぞれ何割を占めるか（同じ数はくじで並べる）
  - 商品ごとの見かけの返品率（返った品÷売れた品）と、商品そのものの率（全部の買い物の客の混ざり方で買われたとしたときの率。
    置いた p と客の m からの式どおりの値）の比
  - 返品の数の上位5%の客を除いて数えた率
基本は客と買い物を100回作り直す。確かめ：σ（0.4・0.8・1.2）× τ（0・0.5・1.0）× λ（2・5・12）の27通りを各10回。seed 1441
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1441
SRC = "架空の通販の買い物と返品（作成者が置いた客ごとの返品のしやすさ・商品の返品の起きやすさ・選び方からの乱数、seed 1441）"
NC, REPS, GREPS = 20000, 100, 10
J = 30
P = np.round(np.linspace(0.05, 0.25, J), 4)
A = np.array([2, 7, 12, 17, 22, 27])
IS_A = np.zeros(J, bool)
IS_A[A] = True
NAMES = [f"品{j + 1:02d}" for j in range(J)]
TOPS = [0.01, 0.05, 0.10]


def r(x, d=4):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), d) + 0.0


def simulate(rng, sigma=0.8, tau=0.5, lam=5.0, nc=NC):
    z = rng.standard_normal(nc)
    m = np.exp(sigma * z - sigma ** 2 / 2)
    n = 1 + rng.poisson(lam - 1, nc)
    cust = np.repeat(np.arange(nc), n)
    zz = z[cust]
    wa = len(A) * np.exp(tau * zz)
    wb = J - len(A)
    pick_a = rng.random(len(cust)) < wa / (wa + wb)
    nonA = np.where(~IS_A)[0]
    prod = np.where(pick_a, A[rng.integers(0, len(A), len(cust))], nonA[rng.integers(0, len(nonA), len(cust))])
    pr = np.minimum(P[prod] * m[cust], 0.95)
    ret = rng.random(len(cust)) < pr
    return dict(z=z, m=m, n=n, cust=cust, prod=prod, ret=ret)


def analyze(s, rng):
    nc = len(s["m"])
    rc = np.bincount(s["cust"], weights=s["ret"], minlength=nc)
    order = np.lexsort((rng.random(nc), -rc))           # 返品の多い順、同じ数はくじ
    tot_r, tot_n = rc.sum(), s["n"].sum()
    out = {}
    for t in TOPS:
        k = int(round(nc * t))
        top = order[:k]
        out[f"top{int(t * 100)}_return_share"] = rc[top].sum() / tot_r
        out[f"top{int(t * 100)}_purchase_share"] = s["n"][top].sum() / tot_n
        out[f"top{int(t * 100)}_mean_m"] = s["m"][top].mean()
    out["zero_return_customers"] = (rc == 0).mean()
    # 本当のしやすさで並べた上位5%
    top_true = np.argsort(-s["m"])[:int(nc * 0.05)]
    out["true_top5_return_share"] = rc[top_true].sum() / tot_r
    out["top5_in_true_top5"] = np.isin(order[:int(nc * 0.05)], top_true).mean()
    # 商品ごとの率
    sold = np.bincount(s["prod"], minlength=J)
    back = np.bincount(s["prod"], weights=s["ret"], minlength=J)
    obs = back / sold
    w = s["n"] / s["n"].sum()
    own = np.array([(w * np.minimum(P[j] * s["m"], 0.95)).sum() for j in range(J)])
    heavy = np.zeros(nc, bool)
    heavy[order[:int(nc * 0.05)]] = True
    keep = ~heavy[s["cust"]]
    sold_x = np.bincount(s["prod"][keep], minlength=J)
    back_x = np.bincount(s["prod"][keep], weights=s["ret"][keep], minlength=J)
    obs_x = back_x / sold_x
    ratio, ratio_x = obs / own, obs_x / own
    out["ratio_A"] = ratio[IS_A].mean()
    out["ratio_notA"] = ratio[~IS_A].mean()
    out["ratio_A_over_notA"] = out["ratio_A"] / out["ratio_notA"]
    out["excl_ratio_A"] = ratio_x[IS_A].mean()
    out["excl_ratio_notA"] = ratio_x[~IS_A].mean()
    out["excl_ratio_A_over_notA"] = out["excl_ratio_A"] / out["excl_ratio_notA"]
    out["heavy_share_of_A_returns"] = (back[IS_A].sum() - back_x[IS_A].sum()) / back[IS_A].sum()
    out["heavy_share_of_notA_returns"] = (back[~IS_A].sum() - back_x[~IS_A].sum()) / back[~IS_A].sum()
    out["A_sales_share"] = sold[IS_A].sum() / sold.sum()
    out["A_sales_share_heavy"] = (sold[IS_A].sum() - sold_x[IS_A].sum()) / (sold.sum() - sold_x.sum())
    top_own = set(np.argsort(-own, kind="stable")[:5])
    top_obs = set(np.lexsort((rng.random(J), -obs))[:5])
    top_x = set(np.lexsort((rng.random(J), -obs_x))[:5])
    out["top5_overlap_obs"] = len(top_own & top_obs)
    out["top5_overlap_excl"] = len(top_own & top_x)
    out["top5_A_count_obs"] = int(IS_A[list(top_obs)].sum())
    out["top5_A_count_own"] = int(IS_A[list(top_own)].sum())
    out["top5_A_count_excl"] = int(IS_A[list(top_x)].sum())
    # 品23（群A、p＝20.17%）の見かけの率が品30（群Aでない、p＝25%）を上回ったか
    out["p23_obs_above_p30"] = float(obs[22] > obs[29])
    out["overall_rate"] = s["ret"].mean()
    return out, dict(obs=obs, own=own, obs_x=obs_x, sold=sold, back=back, rc=rc, order=order)


def formula_ratio(sigma, tau):
    """頭打ちを無視したときの、群Aと群Aでない品を買った客の倍率 m の平均の比（z について数値で積分する）"""
    z = np.linspace(-8, 8, 16001)
    phi = np.exp(-z ** 2 / 2)
    m = np.exp(sigma * z - sigma ** 2 / 2)
    wa = len(A) * np.exp(tau * z)
    pa = wa / (wa + J - len(A))
    ea = (phi * pa * m).sum() / (phi * pa).sum()
    eb = (phi * (1 - pa) * m).sum() / (phi * (1 - pa)).sum()
    return ea / eb


def concentration_curve(rc, rng):
    nc = len(rc)
    order = np.lexsort((rng.random(nc), -rc))
    cs = np.cumsum(rc[order]) / rc.sum()
    xs = np.arange(1, nc + 1) / nc
    pts = np.array([0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    return pts, np.interp(pts, np.concatenate([[0], xs]), np.concatenate([[0], cs]))


def main():
    rng = np.random.default_rng(SEED)
    res = {"base": dict(customers=NC, reps=REPS, sigma=0.8, tau=0.5, mean_items=5, products=J,
                        group_A=[NAMES[j] for j in A], product_p_min=float(P[0]), product_p_max=float(P[-1]))}
    rows, keep_one, curves = [], None, {}
    sold_sum = np.zeros(J); obs_sum = np.zeros(J); own_sum = np.zeros(J); obsx_sum = np.zeros(J)
    for i in range(REPS):
        s = simulate(rng)
        o, d = analyze(s, rng)
        rows.append(o)
        obs_sum += d["obs"]; own_sum += d["own"]; obsx_sum += d["obs_x"]; sold_sum += d["sold"]
        if i == 0:
            keep_one = (s, d)
            curves["base"] = concentration_curve(d["rc"], rng)
    D = pd.DataFrame(rows)
    res["reps100"] = {c: r(D[c].mean()) for c in D.columns}
    for c in ["top5_return_share", "ratio_A_over_notA", "excl_ratio_A_over_notA"]:
        res["reps100"][c + "_p5"] = r(D[c].quantile(0.05))
        res["reps100"][c + "_p95"] = r(D[c].quantile(0.95))
    res["reps100"]["formula_ratio_A_over_notA_no_cap"] = r(formula_ratio(0.8, 0.5))
    res["reps100"]["share_runs_top5_overlap_5"] = r((D.top5_overlap_obs == 5).mean())
    res["reps100"]["share_runs_top5_has_A_beyond_own"] = r((D.top5_A_count_obs > D.top5_A_count_own).mean())

    # 返品のしやすさが全員同じ（σ=0）でも、たまたまで上位に集まる
    rows0 = []
    for i in range(REPS):
        s0 = simulate(rng, sigma=0.0)
        o0, d0 = analyze(s0, rng)
        rows0.append(o0)
        if i == 0:
            curves["sigma0"] = concentration_curve(d0["rc"], rng)
    D0 = pd.DataFrame(rows0)
    res["sigma0"] = {c: r(D0[c].mean()) for c in ["top1_return_share", "top5_return_share", "top10_return_share",
                                                   "top5_purchase_share", "zero_return_customers", "ratio_A_over_notA",
                                                   "excl_ratio_A_over_notA", "top5_overlap_obs"]}

    # 商品ごと（100回の平均）
    prod = pd.DataFrame({"product": NAMES, "group_A": IS_A.astype(int), "p_placed": P,
                         "sold_mean": np.round(sold_sum / REPS, 1), "own_rate": np.round(own_sum / REPS, 4),
                         "observed_rate": np.round(obs_sum / REPS, 4), "observed_excl_top5_customers": np.round(obsx_sum / REPS, 4)})
    prod["observed_over_own"] = np.round(prod.observed_rate / prod.own_rate, 4)
    prod["excl_over_own"] = np.round(prod.observed_excl_top5_customers / prod.own_rate, 4)
    prod.to_csv(RES / "products_100runs.csv", index=False)
    res["products_A_rows"] = prod[prod.group_A == 1][["product", "p_placed", "own_rate", "observed_rate",
                                                       "observed_over_own", "excl_over_own"]].to_dict("records")
    for k in ["品23", "品26", "品28", "品30"]:
        row = prod[prod["product"] == k].iloc[0]
        res.setdefault("products_pick", {})[k] = {c: (float(row[c]) if c != "product" else row[c]) for c in prod.columns}
    obs_rank = prod.observed_rate.rank(ascending=False, method="first").astype(int)
    own_rank = prod.own_rate.rank(ascending=False, method="first").astype(int)
    prod_rank = pd.DataFrame({"product": NAMES, "group_A": IS_A.astype(int), "own_rank": own_rank, "observed_rank": obs_rank})
    res["products_rank_100mean_A"] = prod_rank[prod_rank.group_A == 1][["product", "own_rank", "observed_rank"]].to_dict("records")

    # 1回分の記録
    s, d = keep_one
    pd.DataFrame({"customer_id": s["cust"] + 1, "product": np.array(NAMES)[s["prod"]], "returned": s["ret"].astype(int)}).to_csv(
        DATA / "purchases_one_run.csv", index=False)
    pd.DataFrame({"customer_id": np.arange(1, NC + 1), "return_multiplier": np.round(s["m"], 4), "items": s["n"],
                  "returns": d["rc"].astype(int)}).to_csv(DATA / "customers_one_run.csv", index=False)
    cur = pd.DataFrame({"top_share_of_customers": curves["base"][0], "returns_share_base": np.round(curves["base"][1], 4),
                        "returns_share_sigma0": np.round(curves["sigma0"][1], 4)})
    cur.to_csv(RES / "concentration_one_run.csv", index=False)

    # 確かめ：27通り
    grid = []
    for sg in [0.4, 0.8, 1.2]:
        for tau in [0.0, 0.5, 1.0]:
            for lam in [2, 5, 12]:
                rr = []
                for _ in range(GREPS):
                    o, _ = analyze(simulate(rng, sg, tau, lam), rng)
                    rr.append(o)
                g = pd.DataFrame(rr).mean()
                grid.append(dict(sigma=sg, tau=tau, mean_items=lam, top5_return_share=r(g.top5_return_share),
                                 top5_purchase_share=r(g.top5_purchase_share), ratio_A=r(g.ratio_A), ratio_notA=r(g.ratio_notA),
                                 ratio_A_over_notA=r(g.ratio_A_over_notA), formula_ratio_no_cap=r(formula_ratio(sg, tau)), excl_ratio_A_over_notA=r(g.excl_ratio_A_over_notA),
                                 top5_overlap_obs=r(g.top5_overlap_obs), top5_overlap_excl=r(g.top5_overlap_excl)))
    G = pd.DataFrame(grid)
    G.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = dict(top5_share_min=r(G.top5_return_share.min()), top5_share_max=r(G.top5_return_share.max()),
                         ratio_min=r(G.ratio_A_over_notA.min()), ratio_max=r(G.ratio_A_over_notA.max()),
                         excl_ratio_min=r(G.excl_ratio_A_over_notA.min()), excl_ratio_max=r(G.excl_ratio_A_over_notA.max()),
                         tau0_ratio_min=r(G[G.tau == 0].ratio_A_over_notA.min()), tau0_ratio_max=r(G[G.tau == 0].ratio_A_over_notA.max()),
                         tau_pos_excl_min=r(G[G.tau > 0].excl_ratio_A_over_notA.min()),
                         tau_pos_excl_max=r(G[G.tau > 0].excl_ratio_A_over_notA.max()),
                         n_excl_closer_to_1=int(((G.excl_ratio_A_over_notA - 1).abs() < (G.ratio_A_over_notA - 1).abs()).sum()))
    for lam in [2, 5, 12]:
        h = G[G.mean_items == lam]
        res["grid27"][f"items{lam}"] = dict(top5_share_min=r(h.top5_return_share.min()), top5_share_max=r(h.top5_return_share.max()))
    for sg in [0.4, 0.8, 1.2]:
        h = G[(G.sigma == sg) & (G.tau > 0)]
        res["grid27"][f"sigma{sg}_tau_pos"] = dict(ratio_min=r(h.ratio_A_over_notA.min()), ratio_max=r(h.ratio_A_over_notA.max()))

    with open(RES / "a1441_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    # 図1：集まり方
    fig, ax = plt.subplots(figsize=(7, 4.4))
    x, y = curves["base"]
    ax.plot(x * 100, y * 100, "-o", ms=3.5, color=ORANGE, label="客ごとに返品のしやすさが違う（σ＝0.8）")
    x0, y0 = curves["sigma0"]
    ax.plot(x0 * 100, y0 * 100, "-o", ms=3.5, color=GRAY, label="全員同じしやすさ（σ＝0、たまたまの分だけ）")
    ax.plot([0, 100], [0, 100], ":", color=INK, lw=0.8, label="全員が同じ数だけ返したとき")
    for t in [5]:
        yy = np.interp(t / 100, x, y) * 100
        ax.annotate(f"上位5%で{yy:.1f}%", (t, yy), (14, yy - 6), fontsize=9, arrowprops=dict(arrowstyle="-", color=ORANGE))
        yy0 = np.interp(t / 100, x0, y0) * 100
        ax.annotate(f"{yy0:.1f}%", (t, yy0), (12, yy0 - 10), fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.set_xlabel("返品の数の多い順に並べた客の上位（%）")
    ax.set_ylabel("返品全体のうちの割合（%）")
    ax.set_title("上位の客が返品の何割を占めるか（1回目の2万人）")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, "a1441_concentration.png", SRC)

    # 図2：商品ごとの見かけの率と商品そのものの率
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(prod.own_rate[~IS_A] * 100, prod.observed_rate[~IS_A] * 100, color=BLUE, s=28, label="商品群Aでない24品")
    ax.scatter(prod.own_rate[IS_A] * 100, prod.observed_rate[IS_A] * 100, color=ORANGE, s=40, marker="D",
               label="商品群A（返品しやすい客ほど多く選ぶ）6品")
    for j in A:
        ax.annotate(NAMES[j], (prod.own_rate[j] * 100, prod.observed_rate[j] * 100), (4, -10), textcoords="offset points", fontsize=8)
    mx = max(prod.observed_rate.max(), prod.own_rate.max()) * 100 * 1.1
    ax.plot([0, mx], [0, mx], ":", color=INK, lw=0.8, label="見かけ＝商品そのもの")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("商品そのものの返品率（%、置いた値からの式どおり）")
    ax.set_ylabel("見かけの返品率（%）")
    ax.set_title("商品ごとの返品率（100回の平均）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1441_products.png", SRC)

    # 図3：27通り
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    lab = [f"{t}\n{int(l)}" for t, l in zip(G.tau, G.mean_items)]
    cols = {0.4: LIGHT, 0.8: BLUE, 1.2: INK}
    for k, sg in enumerate([0.4, 0.8, 1.2]):
        h = G[G.sigma == sg].reset_index(drop=True)
        xx = np.arange(len(h)) + (k - 1) * 0.27
        axes[0].bar(xx, h.top5_return_share * 100, 0.27, color=cols[sg], label=f"σ＝{sg}")
        axes[1].bar(xx, h.ratio_A_over_notA, 0.27, color=cols[sg], label=f"σ＝{sg}")
    h0 = G[G.sigma == 0.4].reset_index(drop=True)
    for ax in axes:
        ax.set_xticks(np.arange(len(h0)), [f"{t}\n{int(l)}" for t, l in zip(h0.tau, h0.mean_items)], fontsize=8.5)
        ax.set_xlabel("上：選び方の傾き τ　下：半年に買う品の数の平均", fontsize=9)
        ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3)
    axes[0].set_ylabel("返品の数の上位5%の客が占める割合（%）")
    axes[0].set_ylim(0, 100)
    axes[1].axhline(1, color=INK, lw=0.8, ls=":")
    axes[1].set_ylabel("群Aの比÷群Aでない品の比")
    axes[1].set_ylim(0, G.ratio_A_over_notA.max() * 1.25)
    axes[0].set_title("上位5%の客の返品の割合", fontsize=11)
    axes[1].set_title("見かけ÷商品そのものの率の、群Aとそれ以外の比", fontsize=11)
    fig.suptitle("置き方を変えた27通り（各10回の平均）", fontsize=12, y=1.02)
    save(fig, "a1441_grid.png", SRC)
    print(json.dumps({k: res[k] for k in ["reps100", "sigma0", "grid27", "products_pick"]}, ensure_ascii=False, indent=0))
    print(prod.to_string())


if __name__ == "__main__":
    main()
