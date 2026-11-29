"""1447 返品した客のほうが次の月も買う割合が高く見えるのは、返品したからなのか、よく買う客ほど返品する機会も多いからなのか？（架空のデータ）

作成者が置いた架空の通販の客20,000人。
  - 客ごとの1か月の注文の多さ λ：平均0.6回、形の数 a の山の形の乱数（a が小さいほど客どうしの差が大きい。基本 a=0.8）
  - 前の6か月の注文の数：平均 6λ のまれに起きることの回数の乱数。1か月目・2か月目の注文の数：平均 λ の同じ乱数
  - 注文1件ごとに返品する確率 r＝0.15×(λ/0.6)^k（基本 k=0：よく買う客も注文1件あたりの返品のしやすさは同じ）
  - 1か月目に返品した客は、2か月目の注文の多さが (1＋e) 倍になる（e が返品の本当の効き目。基本 e=0）
比べ方（1か月目に1回以上買った客の中で）：
  ① そのまま：2か月目も買った割合の差（返品した客−しなかった客）
  ② 1か月目の注文の数でそろえる：注文の数ごとの差を、返品した客の人数で重みを付けて平均
  ③ 1か月目の注文の数と前の6か月の注文の数でそろえる
  本当の効き目：返品した客で、e があるときとないときの2か月目に買う確率の差（作成者だけが知る λ から計算）
置き方：S0 効き目なし、S1 返品すると次も買いやすい（e=+0.2）、S2 買いにくい（e=−0.2）、
        S3 効き目なし・よく買う客ほど注文1件あたりも返品しやすい（k=0.5）、S4 効き目なし・よく買う客ほど返品しにくい（k=−0.5）。各200回。
確かめ：客どうしの差 a（0.4・0.8・2.0）× 返品の確率の平均（0.05・0.15・0.3）× k（−0.5・0・0.5）の27通り、効き目なし、各30回。seed 1447
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1447
SRC = "出典：架空の通販の客の注文と返品（作成者が置いた客ごとの注文の多さ・返品の確率・返品の効き目からの乱数、seed 1447）"
N_CUST = 20000
MEAN_RATE = 0.6
REPS, GRID_REPS = 200, 30
SCEN = [("S0", "効き目なし", 0.0, 0.0), ("S1", "返品すると次も買いやすい（+20%）", 0.2, 0.0),
        ("S2", "返品すると次は買いにくい（−20%）", -0.2, 0.0),
        ("S3", "効き目なし・よく買う客ほど1件あたりも返品しやすい", 0.0, 0.5),
        ("S4", "効き目なし・よく買う客ほど1件あたりは返品しにくい", 0.0, -0.5)]


def r(v, d=4):
    return round(float(v), d) + 0.0


def simulate(rng, a=0.8, rmean=0.15, k=0.0, e=0.0, keep=False):
    lam = rng.gamma(a, MEAN_RATE / a, N_CUST)
    rr = np.clip(rmean * (lam / MEAN_RATE) ** k, 0, 0.95)
    n0 = rng.poisson(6 * lam)
    n1 = rng.poisson(lam)
    ret_cnt = rng.binomial(n1, rr)
    returned = ret_cnt > 0
    lam2 = lam * (1 + e * returned)
    n2 = rng.poisson(lam2)
    buy2 = n2 > 0
    m = n1 > 0
    d = pd.DataFrame(dict(lam=lam[m], n0=n0[m], n1=n1[m], ret=returned[m], ret_cnt=ret_cnt[m], buy2=buy2[m],
                          p_with=1 - np.exp(-lam2[m]), p_without=1 - np.exp(-lam[m])))
    return d


def n1_band(n1):
    return np.minimum(n1, 6)


def n0_band(n0):
    return np.digitize(n0, [1, 3, 6, 11])


def strat_diff(d, keys):
    g = d.groupby(keys + ["ret"])["buy2"].agg(["mean", "size"]).unstack("ret")
    g = g.dropna()
    w = g[("size", True)]
    diff = g[("mean", True)] - g[("mean", False)]
    return float((diff * w).sum() / w.sum())


def measures(d):
    d = d.assign(b1=n1_band(d.n1), b0=n0_band(d.n0))
    raw = d[d.ret].buy2.mean() - d[~d.ret].buy2.mean()
    s1 = strat_diff(d, ["b1"])
    s2 = strat_diff(d, ["b1", "b0"])
    true = (d[d.ret].p_with - d[d.ret].p_without).mean()
    return raw, s1, s2, true


def main():
    rng = np.random.default_rng(SEED)
    summ, by_n1_rows, overall = [], [], []
    first = None
    for code, name, e, k in SCEN:
        vals = []
        for i in range(REPS):
            d = simulate(rng, k=k, e=e)
            if code == "S0" and i == 0:
                first = d
            vals.append(measures(d))
            if code == "S0":
                overall.append((d[d.ret].buy2.mean(), d[~d.ret].buy2.mean(), d[d.ret].lam.mean(), d[~d.ret].lam.mean(),
                                d[d.ret].n1.mean(), d[~d.ret].n1.mean(), d[d.ret].n0.mean(), d[~d.ret].n0.mean(), d.ret.sum(), (~d.ret).sum()))
                dd = d.assign(b1=n1_band(d.n1))
                for b, gg in dd.groupby("b1"):
                    by_n1_rows.append((i, b, len(gg), gg.ret.mean(), gg[gg.ret].buy2.mean() if gg.ret.any() else np.nan,
                                       gg[~gg.ret].buy2.mean() if (~gg.ret).any() else np.nan, gg.lam.mean()))
        v = np.array(vals) * 100
        summ.append(dict(scenario=code, name=name, effect=e, k=k,
                         raw_pt=r(v[:, 0].mean(), 2), raw_p10=r(np.percentile(v[:, 0], 10), 2), raw_p90=r(np.percentile(v[:, 0], 90), 2),
                         strat_n1_pt=r(v[:, 1].mean(), 2), strat_n1_p10=r(np.percentile(v[:, 1], 10), 2), strat_n1_p90=r(np.percentile(v[:, 1], 90), 2),
                         strat_n1_n0_pt=r(v[:, 2].mean(), 2), strat_n1_n0_p10=r(np.percentile(v[:, 2], 10), 2), strat_n1_n0_p90=r(np.percentile(v[:, 2], 90), 2),
                         true_pt=r(v[:, 3].mean(), 2)))
    summ = pd.DataFrame(summ); summ.to_csv(RES / "scenario_summary.csv", index=False)

    bn = pd.DataFrame(by_n1_rows, columns=["rep", "n1", "customers", "share_returned", "buy2_returned", "buy2_not", "mean_rate"])
    bn = bn.groupby("n1").agg(customers=("customers", "mean"), share_returned=("share_returned", "mean"),
                              buy2_returned=("buy2_returned", "mean"), buy2_not=("buy2_not", "mean"), mean_rate=("mean_rate", "mean")).reset_index()
    bn["n1_label"] = [f"{int(b)}回" if b < 6 else "6回以上" for b in bn.n1]
    bn["diff_pt"] = (bn.buy2_returned - bn.buy2_not) * 100
    for c in ["customers"]:
        bn[c] = bn[c].round(1)
    for c in ["share_returned", "buy2_returned", "buy2_not", "mean_rate"]:
        bn[c] = bn[c].round(4)
    bn["diff_pt"] = bn["diff_pt"].round(2)
    bn.to_csv(RES / "s0_by_month1_orders.csv", index=False)

    # 返品した客としなかった客の違い（S0、200回の平均）
    o = np.array(overall, dtype=float).mean(0)
    prof = dict(returned=dict(customers=r(o[8], 1), mean_rate=r(o[2]), mean_orders_m1=r(o[4]), mean_orders_prev6m=r(o[6]), buy2=r(o[0])),
                not_returned=dict(customers=r(o[9], 1), mean_rate=r(o[3]), mean_orders_m1=r(o[5]), mean_orders_prev6m=r(o[7]), buy2=r(o[1])))

    # 確かめ 27通り
    grid = []
    for a in [0.4, 0.8, 2.0]:
        for rm in [0.05, 0.15, 0.3]:
            for k in [-0.5, 0.0, 0.5]:
                vals = np.array([measures(simulate(rng, a=a, rmean=rm, k=k)) for _ in range(GRID_REPS)]) * 100
                grid.append(dict(spread_shape=a, return_prob_mean=rm, k=k,
                                 raw_pt=r(vals[:, 0].mean(), 2), strat_n1_pt=r(vals[:, 1].mean(), 2), strat_n1_n0_pt=r(vals[:, 2].mean(), 2),
                                 strat_n1_n0_p10=r(np.percentile(vals[:, 2], 10), 2), strat_n1_n0_p90=r(np.percentile(vals[:, 2], 90), 2)))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid27.csv", index=False)
    first.head(3000).assign(lam=lambda x: x.lam.round(4), p_with=lambda x: x.p_with.round(4), p_without=lambda x: x.p_without.round(4)) \
        .rename(columns={"lam": "rate_true", "n0": "orders_prev6m", "n1": "orders_m1", "ret": "returned_m1", "ret_cnt": "returns_m1", "buy2": "bought_m2"}) \
        .drop(columns=["p_with", "p_without"]).to_csv(DATA / "customers_s0_first3000.csv", index=False)

    g0 = grid[grid.k == 0]
    main_json = dict(
        customers=N_CUST, s0_profile_reps200=prof,
        scenarios=summ.set_index("scenario")[["raw_pt", "strat_n1_pt", "strat_n1_n0_pt", "true_pt"]].to_dict(orient="index"),
        grid27=dict(raw_pt_range=[r(grid.raw_pt.min(), 2), r(grid.raw_pt.max(), 2)],
                    strat_n1_pt_range=[r(grid.strat_n1_pt.min(), 2), r(grid.strat_n1_pt.max(), 2)],
                    strat_n1_n0_pt_range=[r(grid.strat_n1_n0_pt.min(), 2), r(grid.strat_n1_n0_pt.max(), 2)],
                    k0_strat_n1_pt_range=[r(g0.strat_n1_pt.min(), 2), r(g0.strat_n1_pt.max(), 2)],
                    k0_raw_pt_range=[r(g0.raw_pt.min(), 2), r(g0.raw_pt.max(), 2)]),
    )
    ss = summ.set_index("scenario").loc[["S1", "S2"]]
    main_json["s1_s2_max_abs_diff_vs_true_pt"] = r(max((ss.strat_n1_pt - ss.true_pt).abs().max(), (ss.strat_n1_n0_pt - ss.true_pt).abs().max()), 2)
    main_json["grid27_by_k"] = {f"{k:+.1f}": dict(raw_pt_range=[r(d.raw_pt.min(), 2), r(d.raw_pt.max(), 2)],
                                                  strat_n1_pt_range=[r(d.strat_n1_pt.min(), 2), r(d.strat_n1_pt.max(), 2)],
                                                  strat_n1_n0_pt_range=[r(d.strat_n1_n0_pt.min(), 2), r(d.strat_n1_n0_pt.max(), 2)])
                                for k, d in grid.groupby("k")}
    main_json["grid27_k0_raw_by_spread_shape"] = {str(a): [r(d.raw_pt.min(), 2), r(d.raw_pt.max(), 2)] for a, d in g0.groupby("spread_shape")}
    (RES / "a1447_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1))

    # 図1：1か月目の注文の数ごと（S0）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xx = np.arange(len(bn)); w = 0.38
    b1 = ax.bar(xx - w / 2, bn.buy2_returned * 100, w, color=ORANGE, label="1か月目に返品した客")
    b2 = ax.bar(xx + w / 2, bn.buy2_not * 100, w, color=BLUE, label="返品しなかった客")
    for bb in (b1, b2):
        for rect in bb:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1, f"{rect.get_height():.2f}", ha="center", fontsize=6.8)
    ax.axhline(prof["returned"]["buy2"] * 100, color=ORANGE, ls=":", lw=1.2, label=f"返品した客全体 {prof['returned']['buy2']*100:.2f}")
    ax.axhline(prof["not_returned"]["buy2"] * 100, color=BLUE, ls=":", lw=1.2, label=f"返品しなかった客全体 {prof['not_returned']['buy2']*100:.2f}")
    ax.set_xticks(xx); ax.set_xticklabels(bn.n1_label); ax.set_ylim(0, 110)
    ax.set_xlabel("1か月目の注文の数"); ax.set_ylabel("2か月目も買った割合（%）")
    ax.set_title("効き目なしと置いた客：注文の数が同じなら差はほぼない（S0、200回の平均）", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1447_by_orders.png", SRC)

    # 図2：置き方ごとの3つの比べ方と本当の効き目
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    yy = np.arange(len(summ)); h = 0.2
    for j, (col, lab, c) in enumerate([("raw_pt", "① そのまま", GRAY), ("strat_n1_pt", "② 1か月目の注文の数でそろえる", BLUE),
                                        ("strat_n1_n0_pt", "③ ②＋前の6か月の注文の数でそろえる", GREEN), ("true_pt", "本当の効き目", INK)]):
        ax.barh(yy + (j - 1.5) * h, summ[col], h, color=c, label=lab)
        for y0, v in zip(yy + (j - 1.5) * h, summ[col]):
            ax.text(v + (0.4 if v >= 0 else -0.4), y0, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([f"{c} {n}" for c, n in zip(summ.scenario, summ.name)], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(-12, 32); ax.set_xlabel("2か月目も買った割合の差（返品した客−しなかった客、ポイント）")
    ax.set_title("置き方ごとの差（200回の平均）")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    save(fig, "a1447_scenarios.png", SRC)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    lab = [f"差{a}・返{b}・k{c:+.1f}" for a, b, c in zip(grid.spread_shape, grid.return_prob_mean, grid.k)]
    yy = np.arange(len(grid))
    ax.barh(yy - 0.2, grid.raw_pt, 0.4, color=GRAY, label="① そのまま")
    ax.barh(yy + 0.2, grid.strat_n1_n0_pt, 0.4, color=GREEN, label="③ 1か月目と前の6か月の注文の数でそろえる")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=6.5); ax.invert_yaxis()
    ax.set_xlabel("2か月目も買った割合の差（ポイント、本当の効き目は0、各30回の平均）")
    ax.set_title("27通り（差：客どうしの差の形の数、返：返品の確率の平均、k：よく買う客の返品しやすさ）", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "a1447_grid.png", SRC, y=-0.01)
    print("done")


if __name__ == "__main__":
    main()
