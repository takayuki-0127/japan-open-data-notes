"""1444 品を返さずにお金だけ返す分を返品に数えるか除くかで、返品率と売り直せる品の数の見込みはどれだけずれるのか？（架空のデータ）

架空の通販の60商品・1年分。商品ごとに値段・売れた数・返品の申し出の確率・申し出のうち不良の割合を置き、
申し出のうち「品を返さずにお金だけ返す（返金のみ）」になる確率を、値段（安いほど高い）と不良かどうか（不良ほど高い）で置く。
戻った品は、不良でなければ確率0.85、不良なら0.05で売り直せると置く。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1444
SRC = "出典：架空の通販の注文と返品（作成者が置いた値段・返品の申し出・返金のみになる確率・売り直せる確率からの乱数、seed 1444）"
N_PROD = 60
RESELL = {"ok": 0.85, "defect": 0.05}
BASE = {"base_share": 0.10, "price_slope": 1.2, "defect_odds": 4.0}


def make_products(rng):
    price = np.round(np.exp(rng.uniform(np.log(300), np.log(20000), N_PROD)), -1)
    sold = np.round(np.exp(rng.uniform(np.log(500), np.log(5000), N_PROD))).astype(int)
    req = rng.uniform(0.03, 0.15, N_PROD)          # 返品を申し出る確率（本当）
    dfs = rng.uniform(0.10, 0.40, N_PROD)          # 申し出のうち不良の割合
    return pd.DataFrame({"product": [f"商品{i+1:02d}" for i in range(N_PROD)], "price": price.astype(int),
                         "sold": sold, "request_prob": req, "defect_share": dfs})


def refund_only_prob(price, defect, base_share=0.10, price_slope=1.2, defect_odds=4.0):
    """返金のみになる確率：値段2,000の不良でない申し出で base_share、値段が e 倍安いと対数オッズ +price_slope、不良はオッズ defect_odds 倍"""
    lo = np.log(base_share / (1 - base_share)) - price_slope * (np.log(price) - np.log(2000)) + defect * np.log(defect_odds)
    return 1 / (1 + np.exp(-lo))


def simulate(rng, pr, **kw):
    n = len(pr)
    req = rng.binomial(pr.sold.values, pr.request_prob.values)
    dfc = rng.binomial(req, pr.defect_share.values)
    ok = req - dfc
    ro_d = rng.binomial(dfc, refund_only_prob(pr.price.values, 1, **kw))
    ro_o = rng.binomial(ok, refund_only_prob(pr.price.values, 0, **kw))
    back_d, back_o = dfc - ro_d, ok - ro_o
    resell = rng.binomial(back_o, RESELL["ok"]) + rng.binomial(back_d, RESELL["defect"])
    return pd.DataFrame({"product": pr["product"].values, "price": pr.price.values, "sold": pr.sold.values,
                         "request_prob": pr.request_prob.values,
                         "requests": req, "refund_only": ro_d + ro_o, "returned_items": back_d + back_o,
                         "returned_defect": back_d, "requests_defect": dfc, "resellable": resell})


def band(price):
    return np.where(price < 1500, "安い（1,500未満）", np.where(price < 6000, "中くらい（1,500〜6,000未満）", "高い（6,000以上）"))


def summarize(d):
    """① 申し出（返金のみも数える）÷売れた数、② 戻った品÷売れた数。売り直せる数の見込みは、
    返品の件数（①の分子）×戻った品のうち売り直せた割合（全商品をまとめた値）で出す"""
    s = d[["sold", "requests", "refund_only", "returned_items", "resellable", "requests_defect", "returned_defect"]].sum()
    out = {"rate_incl": s.requests / s.sold, "rate_excl": s.returned_items / s.sold,
           "refund_only_share": s.refund_only / s.requests,
           "resell_share_of_returned": s.resellable / s.returned_items,
           "resell_est_incl_over_true": (s.requests * s.resellable / s.returned_items) / s.resellable,
           "defect_share_requests": s.requests_defect / s.requests,
           "defect_share_returned": s.returned_defect / s.returned_items}
    # 商品ごと：売り直せた割合を商品ごとに出して掛けても、①の分子なら同じだけ多く出る
    d = d.assign(r1=d.requests / d.sold, r2=d.returned_items / d.sold)
    out["rankcorr"] = float(np.corrcoef(d.r1.rank(), d.r2.rank())[0, 1])
    t1 = set(d.nlargest(10, "r1")["product"]); t2 = set(d.nlargest(10, "r2")["product"])
    out["top10_overlap"] = len(t1 & t2) / 10
    cheap = d.price < 1500
    out["cheap_mean_rank_incl"] = float(d.r1.rank(ascending=False)[cheap].mean())
    out["cheap_mean_rank_excl"] = float(d.r2.rank(ascending=False)[cheap].mean())
    out["cheap_mean_rank_true"] = float(d.request_prob.rank(ascending=False)[cheap].mean())
    out["share_cheap_products"] = float(cheap.mean())
    for b in ["安い（1,500未満）", "中くらい（1,500〜6,000未満）", "高い（6,000以上）"]:
        g = d[band(d.price.values) == b][["sold", "requests", "refund_only", "returned_items", "resellable"]].sum()
        out[f"{b}|rate_incl"] = g.requests / g.sold
        out[f"{b}|rate_excl"] = g.returned_items / g.sold
        out[f"{b}|refund_only_share"] = g.refund_only / g.requests
        out[f"{b}|resell_est_incl_over_true"] = (g.requests * s.resellable / s.returned_items) / g.resellable
    return out


def main():
    pr = make_products(np.random.default_rng(SEED))
    pr.round(4).to_csv(DATA / "products.csv", index=False)
    one = simulate(np.random.default_rng(SEED + 1), pr)
    one.to_csv(DATA / "products_one_run.csv", index=False)

    reps = pd.DataFrame([summarize(simulate(np.random.default_rng(SEED * 1000 + r), pr)) for r in range(200)])
    reps.round(5).to_csv(RES / "reps200.csv", index=False)
    mean = reps.mean()

    # 式：返金のみの割合の見込み（売れた数×申し出の確率で重み）
    w = pr.sold * pr.request_prob
    p_ro = pr.defect_share * refund_only_prob(pr.price, 1) + (1 - pr.defect_share) * refund_only_prob(pr.price, 0)
    f_ro = float((w * p_ro).sum() / w.sum())
    f_rate_incl = float(w.sum() / pr.sold.sum())

    # 価格帯ごとの表
    bands = ["安い（1,500未満）", "中くらい（1,500〜6,000未満）", "高い（6,000以上）"]
    bt = pd.DataFrame([{"band": b, "n_products": int((band(pr.price.values) == b).sum()),
                        "rate_incl": round(mean[f"{b}|rate_incl"], 4), "rate_excl": round(mean[f"{b}|rate_excl"], 4),
                        "excl_over_incl": round(mean[f"{b}|rate_excl"] / mean[f"{b}|rate_incl"], 4),
                        "refund_only_share": round(mean[f"{b}|refund_only_share"], 4),
                        "resell_est_incl_over_true": round(mean[f"{b}|resell_est_incl_over_true"], 4)} for b in bands])
    bt.to_csv(RES / "by_price_band.csv", index=False)

    # 1回分の商品ごとの2つの率
    o = one.assign(rate_incl=one.requests / one.sold, rate_excl=one.returned_items / one.sold)
    o["rank_incl"] = o.rate_incl.rank(ascending=False, method="min").astype(int)
    o["rank_excl"] = o.rate_excl.rank(ascending=False, method="min").astype(int)
    o.round(4).to_csv(RES / "products_one_run_rates.csv", index=False)

    # 確かめ：27通り（商品は同じ、各40回）
    grid = []
    for bs in [0.05, 0.10, 0.20]:
        for sl in [0.0, 0.6, 1.2]:
            for od in [1.0, 4.0, 10.0]:
                kw = {"base_share": bs, "price_slope": sl, "defect_odds": od}
                m = pd.DataFrame([summarize(simulate(np.random.default_rng(SEED * 7 + r + int(bs * 1000) + int(sl * 10) * 10000 + int(od) * 100000), pr, **kw))
                                  for r in range(40)]).mean()
                grid.append({"base_share": bs, "price_slope": sl, "defect_odds": od,
                             "refund_only_share": round(m.refund_only_share, 4),
                             "excl_over_incl": round(m.rate_excl / m.rate_incl, 4),
                             "resell_est_incl_over_true": round(m.resell_est_incl_over_true, 4),
                             "defect_share_requests": round(m.defect_share_requests, 4),
                             "defect_share_returned": round(m.defect_share_returned, 4),
                             "rankcorr": round(m.rankcorr, 4), "top10_overlap": round(m.top10_overlap, 4),
                             "cheap_mean_rank_incl": round(m.cheap_mean_rank_incl, 4), "cheap_mean_rank_excl": round(m.cheap_mean_rank_excl, 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)

    q = lambda c, p: round(float(reps[c].quantile(p)), 4)
    keys = ["rate_incl", "rate_excl", "refund_only_share", "resell_share_of_returned", "resell_est_incl_over_true",
            "defect_share_requests", "defect_share_returned", "rankcorr", "top10_overlap", "cheap_mean_rank_incl",
            "cheap_mean_rank_excl", "cheap_mean_rank_true", "share_cheap_products"]
    out = {
        "settings": {"n_products": N_PROD, "price_range": [300, 20000], "sold_range": [500, 5000],
                     "request_prob_range": [0.03, 0.15], "defect_share_range": [0.10, 0.40],
                     "refund_only": BASE, "resell_prob": RESELL, "total_sold": int(pr.sold.sum()),
                     "n_products_by_band": {r.band: r.n_products for r in bt.itertuples()}},
        "formula": {"refund_only_share": round(f_ro, 4), "rate_incl": round(f_rate_incl, 4),
                    "rate_excl": round(f_rate_incl * (1 - f_ro), 4),
                    "resell_est_incl_over_true_approx": round(1 / (1 - f_ro), 4)},
        "reps200_mean": {k: round(float(mean[k]), 4) for k in keys},
        "reps200_p10_p90": {k: [q(k, .1), q(k, .9)] for k in ["rate_incl", "rate_excl", "resell_est_incl_over_true", "rankcorr", "top10_overlap"]},
        "excl_over_incl": round(float(mean.rate_excl / mean.rate_incl), 4),
        "cheap_rank_change_excl_minus_incl": round(float(mean.cheap_mean_rank_excl - mean.cheap_mean_rank_incl), 4),
        "share_reps_resell_est_over_1_1": round(float((reps.resell_est_incl_over_true > 1.1).mean()), 4),
        "by_price_band": bt.to_dict("records"),
        "grid27_range": {c: [float(grid[c].min()), float(grid[c].max())] for c in grid.columns[3:]},
        "grid27_no_price_no_defect": grid[(grid.price_slope == 0) & (grid.defect_odds == 1)].to_dict("records"),
        "grid27_count_defect_returned_below_requests": int((grid.defect_share_returned < grid.defect_share_requests - 1e-9).sum()),
        "grid18_price_slope_pos_count_cheap_rank_down_by_1": int(((grid.cheap_mean_rank_excl - grid.cheap_mean_rank_incl) > 1)[grid.price_slope > 0].sum()),
        "grid9_price_slope0_max_abs_cheap_rank_change": round(float((grid.cheap_mean_rank_excl - grid.cheap_mean_rank_incl)[grid.price_slope == 0].abs().max()), 4),
        "grid18_defect_odds_gt1_count_defect_returned_lower": int((grid.defect_share_returned < grid.defect_share_requests - 0.01)[grid.defect_odds > 1].sum()),
        "grid9_defect_odds1_max_abs_defect_diff": round(float((grid.defect_share_returned - grid.defect_share_requests)[grid.defect_odds == 1].abs().max()), 4),
        "grid27_count_cheap_rank_down": int((grid.cheap_mean_rank_excl > grid.cheap_mean_rank_incl).sum()),
    }
    json.dump(out, open(RES / "a1444_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：価格帯ごとの2つの返品率
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(3); w_ = 0.36
    v1 = bt.rate_incl.values * 100; v2 = bt.rate_excl.values * 100
    ax.bar(x - w_ / 2, v1, w_, color=ORANGE, label="① 返金のみも返品に数える")
    ax.bar(x + w_ / 2, v2, w_, color=BLUE, label="② 品が戻った分だけ数える")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - w_ / 2, a + 0.15, f"{a:.2f}", ha="center", fontsize=8.5)
        ax.text(xi + w_ / 2, b + 0.15, f"{b:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n{n}商品" for b, n in zip(bt.band, bt.n_products)])
    ax.set_ylabel("返品率（%、200回の平均）"); ax.set_ylim(0, max(v1) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("返金のみを除くと、値段の安い商品ほど返品率が低く出た")
    save(fig, "a1444_rate_by_band.png", SRC)

    # 図2：売り直せる数の見込み÷本当（価格帯ごと）
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    labs = ["全商品"] + list(bt.band)
    vals = [mean.resell_est_incl_over_true] + list(bt.resell_est_incl_over_true)
    ax.barh(labs[::-1], vals[::-1], color=[LIGHT, LIGHT, LIGHT, ORANGE])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.02, i, f"{v:.4f}倍", va="center", fontsize=9)
    ax.axvline(1, color=GRAY, lw=1, ls="--")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("（返金のみも含む返品の件数×戻った品のうち売り直せた割合）÷本当に売り直せた数（倍）")
    ax.set_title("返金のみの件まで数えて掛けると、売り直せる数は多く見込まれた")
    save(fig, "a1444_resell_estimate.png", SRC, y=-0.05)

    # 図3：27通り
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    gi = np.arange(len(grid))
    ax = axes[0]
    ax.scatter(grid.refund_only_share * 100, grid.resell_est_incl_over_true, color=ORANGE, s=22)
    ax.set_xlabel("申し出のうち返金のみの割合（%）"); ax.set_ylabel("売り直せる数の見込み÷本当（倍）")
    ax.set_xlim(0, grid.refund_only_share.max() * 115); ax.set_ylim(0, grid.resell_est_incl_over_true.max() * 1.15)
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_title("見込みのずれは返金のみの割合でほぼ決まる", fontsize=11)
    ax = axes[1]
    for sl, c in zip([0.0, 0.6, 1.2], [GRAY, LIGHT, BLUE]):
        g = grid[grid.price_slope == sl]
        ax.scatter(g.refund_only_share * 100, g.cheap_mean_rank_excl - g.cheap_mean_rank_incl, color=c, s=22,
                   label=f"値段の効き {sl}")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlabel("申し出のうち返金のみの割合（%）"); ax.set_ylabel("安い24商品の順位の平均の変化（②−①、位）")
    ax.set_xlim(0, grid.refund_only_share.max() * 115)
    ax.set_ylim(-1, (grid.cheap_mean_rank_excl - grid.cheap_mean_rank_incl).max() * 1.2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("安い商品の順位が下がるのは、値段の効きを置いたとき", fontsize=11)
    fig.tight_layout()
    save(fig, "a1444_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
