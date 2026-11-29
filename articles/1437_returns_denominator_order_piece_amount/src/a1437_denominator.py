"""1437 返品率を、注文の数・品の数・金額のどれを分母にして数えるかで、返品率の高い商品の順位はどれだけ入れかわるのか？（架空のデータ）

作成者が置いた架空の通販の20商品の、3か月分の注文の行（1つの注文に入ったその商品の1行）と返品の記録。
商品ごとに置いたもの：
  - 返品の起きやすさ e（1行に返品が1つ以上ある確率の平均、4〜20%）
  - 1行の品の数＝1＋（平均 λ の数の乱数）、λ は 0〜λmax（基本 2.5）
  - 返品のあった行で、行の品を全部返す割合 w（基本 0.2〜0.9）、残りは1品だけ返す
  - 大きさ・色の3つの型（値の倍率 0.75・1.0・1.35、売れる割合 0.3・0.4・0.3）。
    型ごとの返品の起きやすさは e×exp(γ×z)（z＝−1・0・1、平均が e になるよう割り直す）、γ は商品ごとに 平均0・散らばり γsd（基本 0.5）
  - 3か月の行の数 1,000〜4,000（対数で一様）
返品率の3つの数え方：
  ① 注文の数：返品のあった行÷行
  ② 品の数：返った品÷売れた品
  ③ 金額：返った金額÷売れた金額
基本は同じ20商品の記録を200回作り直す。確かめ：λmax（0・1.25・2.5）× w（全部返す・0.5〜1.0・0.2〜0.9）× γsd（0・0.5・1.0）の27通り、
それぞれ商品の置き方を50回作り直す。seed 1437
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1437
SRC = "架空の通販の注文と返品（作成者が置いた商品ごとの返品の起きやすさ・品の数・返し方・型の値からの乱数、seed 1437）"
NAMES = ["靴下", "肌着", "Tシャツ", "シャツ", "ズボン", "スカート", "上着", "コート", "靴", "運動靴",
         "帽子", "手袋", "かばん", "財布", "ベルト", "マフラー", "パジャマ", "水着", "エプロン", "タオル"]
P = len(NAMES)
PRICE_MULT = np.array([0.75, 1.0, 1.35])
VSHARE = np.array([0.3, 0.4, 0.3])
Z = np.array([-1.0, 0.0, 1.0])
REPS, STORES, TOP = 200, 50, 5
DEFS = ["order", "piece", "amount"]
JP = {"order": "①注文の数", "piece": "②品の数", "amount": "③金額"}


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_store(rng, lam_max=2.5, w_rng=(0.2, 0.9), g_sd=0.5):
    e = rng.uniform(0.04, 0.20, P)
    lam = rng.uniform(0, lam_max, P)
    w = rng.uniform(w_rng[0], w_rng[1], P)
    g = rng.normal(0, g_sd, P)
    price = np.exp(rng.uniform(np.log(800), np.log(15000), P)).round(-1)
    n = np.exp(rng.uniform(np.log(1000), np.log(4000), P)).astype(int)
    k = np.exp(g[:, None] * Z[None, :])
    k = k / (k * VSHARE).sum(1, keepdims=True)
    pv = np.minimum(e[:, None] * k, 0.95)
    return dict(e=e, lam=lam, w=w, g=g, price=price, n=n, pv=pv)


def expected(st):
    """置いた値からの式どおりの3つの率"""
    pv, lam, w, price = st["pv"], st["lam"], st["w"], st["price"]
    m = 1 + lam
    retp = w * m + (1 - w)  # 返品のあった行で返る品の数の平均
    order = (VSHARE * pv).sum(1)
    piece = order * retp / m
    vp = price[:, None] * PRICE_MULT[None, :]
    amount = (VSHARE * pv * vp).sum(1) * retp / ((VSHARE * vp).sum(1) * m)
    return dict(order=order, piece=piece, amount=amount)


def simulate(rng, st, keep_lines=False):
    out = {d: np.zeros(P) for d in DEFS}
    lines_all = []
    for i in range(P):
        n = st["n"][i]
        v = rng.choice(3, n, p=VSHARE)
        pcs = 1 + rng.poisson(st["lam"][i], n)
        ret = rng.random(n) < st["pv"][i][v]
        whole = rng.random(n) < st["w"][i]
        rp = np.where(ret, np.where(whole, pcs, 1), 0)
        unit = st["price"][i] * PRICE_MULT[v]
        out["order"][i] = ret.mean()
        out["piece"][i] = rp.sum() / pcs.sum()
        out["amount"][i] = (rp * unit).sum() / (pcs * unit).sum()
        if keep_lines:
            lines_all.append(pd.DataFrame({"product": NAMES[i], "variant": v + 1, "pieces": pcs,
                                           "unit_price": unit.round(0).astype(int), "returned_pieces": rp}))
    return out, (pd.concat(lines_all, ignore_index=True) if keep_lines else None)


def ranks(x):
    """高い順の順位（1＝最も高い）。同じ値はない前提（連続値）"""
    o = np.argsort(-x, kind="stable")
    rk = np.empty(len(x), int)
    rk[o] = np.arange(1, len(x) + 1)
    return rk


def rank_corr(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def topset(x, k=TOP):
    return set(np.argsort(-x, kind="stable")[:k].tolist())


def compare(o):
    res = {}
    for a, b in [("order", "piece"), ("order", "amount"), ("piece", "amount")]:
        key = f"{a}_{b}"
        res[f"corr_{key}"] = rank_corr(o[a], o[b])
        res[f"top5_overlap_{key}"] = len(topset(o[a]) & topset(o[b]))
        res[f"top1_same_{key}"] = float(np.argmax(o[a]) == np.argmax(o[b]))
        res[f"maxshift_{key}"] = int(np.abs(ranks(o[a]) - ranks(o[b])).max())
        res[f"shift5_{key}"] = int((np.abs(ranks(o[a]) - ranks(o[b])) >= 5).sum())
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    st = make_store(rng)
    ex = expected(st)

    # 1回目の記録（data と図1）
    o1, lines = simulate(rng, st, keep_lines=True)
    lines.to_csv(DATA / "order_lines_one_run.csv", index=False)
    prod = pd.DataFrame({"product": NAMES, "lines": st["n"], "return_event": st["e"].round(4),
                         "extra_pieces_mean": st["lam"].round(4), "whole_return_share": st["w"].round(4),
                         "variant_slope": st["g"].round(4), "base_price": st["price"].astype(int)})
    prod.to_csv(DATA / "products.csv", index=False)

    # 200回
    recs, own = [], {d: [] for d in DEFS}
    prev = None
    sim_all = {d: [] for d in DEFS}
    for _ in range(REPS):
        o, _ = simulate(rng, st)
        recs.append(compare(o))
        for d in DEFS:
            sim_all[d].append(o[d])
        if prev is not None:
            for d in DEFS:
                own[d].append(rank_corr(o[d], prev[d]))
        prev = o
    R = pd.DataFrame(recs)
    mean_rates = {d: np.mean(sim_all[d], 0) for d in DEFS}
    # 商品ごとの表
    tab = pd.DataFrame({"product": NAMES, "lines": st["n"], "pieces_per_line": (1 + st["lam"]).round(3),
                        "whole_return_share": st["w"].round(3), "variant_slope": st["g"].round(3)})
    for d in DEFS:
        tab[f"{d}_rate_pct"] = (100 * mean_rates[d]).round(2)
        tab[f"{d}_formula_pct"] = (100 * ex[d]).round(2)
        tab[f"{d}_rank_formula"] = ranks(ex[d])
        tab[f"{d}_rank_one_run"] = ranks(o1[d])
    tab = tab.sort_values("order_rank_formula")
    tab.to_csv(RES / "products_three_rates.csv", index=False)

    ex_cmp = compare(ex)
    one_cmp = compare(o1)
    main = {"products": P, "reps": REPS,
            "lines_total": int(st["n"].sum()),
            "formula": {k: (r(v) if isinstance(v, float) else v) for k, v in ex_cmp.items()},
            "one_run": {k: (r(v) if isinstance(v, float) else v) for k, v in one_cmp.items()},
            "reps200_mean": {k: r(R[k].mean()) for k in R.columns},
            "reps200_min": {k: r(R[k].min()) for k in R.columns},
            "reps200_max": {k: r(R[k].max()) for k in R.columns},
            "same_definition_rerun_corr_mean": {d: r(np.mean(own[d])) for d in DEFS},
            "same_definition_rerun_corr_min": {d: r(np.min(own[d])) for d in DEFS},
            "same_definition_rerun_corr_mean_all3": r(np.mean([np.mean(own[d]) for d in DEFS]), 3),
            "max_abs_diff_sim_vs_formula_pct": {d: r(100 * np.abs(mean_rates[d] - ex[d]).max()) for d in DEFS},
            "store_rate_pct_range": {d: [r(100 * mean_rates[d].min(), 2), r(100 * mean_rates[d].max(), 2)] for d in DEFS},
            "top1_formula": {d: NAMES[int(np.argmax(ex[d]))] for d in DEFS},
            "top5_formula": {d: [NAMES[i] for i in np.argsort(-ex[d], kind="stable")[:TOP]] for d in DEFS}}

    # 1回目の、①と②・②と③の差の出どころ（式どおりの値で）
    m = 1 + st["lam"]
    retp = st["w"] * m + (1 - st["w"])
    main["piece_over_order_formula_min_max"] = [r((retp / m).min()), r((retp / m).max())]

    # 確かめ：27通り
    grid = []
    for lam_max in [0.0, 1.25, 2.5]:
        for wname, wr in [("all", (1.0, 1.0)), ("0.5-1.0", (0.5, 1.0)), ("0.2-0.9", (0.2, 0.9))]:
            for g_sd in [0.0, 0.5, 1.0]:
                rr = []
                for _ in range(STORES):
                    s2 = make_store(rng, lam_max, wr, g_sd)
                    o, _ = simulate(rng, s2)
                    rr.append(compare(o))
                G = pd.DataFrame(rr)
                row = {"lam_max": lam_max, "whole_share": wname, "variant_slope_sd": g_sd}
                for k in ["corr_order_piece", "corr_order_amount", "corr_piece_amount",
                          "top5_overlap_order_piece", "top5_overlap_order_amount", "top5_overlap_piece_amount",
                          "top1_same_order_piece", "top1_same_order_amount", "top1_same_piece_amount"]:
                    row[k] = r(G[k].mean())
                grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)
    main["grid27_range"] = {k: [r(grid[k].min()), r(grid[k].max())] for k in grid.columns[3:]}
    # 仕組みを切った所
    def pick(lm, wn, gs):
        q = grid[(grid.lam_max == lm) & (grid.whole_share == wn) & (grid.variant_slope_sd == gs)].iloc[0]
        return {k: r(q[k]) for k in grid.columns[3:]}
    main["grid_all_off"] = pick(0.0, "all", 0.0)
    main["grid_base"] = pick(2.5, "0.2-0.9", 0.5)
    main["grid_strongest"] = pick(2.5, "0.2-0.9", 1.0)
    sub = grid[grid.variant_slope_sd == 0.0]
    main["grid_slope0_corr_piece_amount_min"] = r(sub["corr_piece_amount"].min())
    sub = grid[(grid.lam_max == 0.0) | (grid.whole_share == "all")]
    main["grid_no_multi_or_all_whole_corr_order_piece_min"] = r(sub["corr_order_piece"].min())
    run_sec = round(time.time() - t0, 1)  # 結果のファイルには入れない（流し直しで変わるため）
    with open(RES / "a1437_main.json", "w", encoding="utf-8") as f:
        json.dump(main, f, ensure_ascii=False, indent=1)

    # 図1：3つの数え方での順位（式どおりの値）
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    rk = {d: ranks(ex[d]) for d in DEFS}
    t5 = topset(ex["order"])
    for i in range(P):
        y = [rk[d][i] for d in DEFS]
        c = ORANGE if i in t5 else (BLUE if rk["piece"][i] <= TOP or rk["amount"][i] <= TOP else LIGHT)
        lw = 2.0 if c != LIGHT else 1.0
        ax.plot([0, 1, 2], y, color=c, lw=lw, marker="o", ms=4)
        ax.text(-0.06, y[0], f"{NAMES[i]} {100*ex['order'][i]:.1f}%", ha="right", va="center", fontsize=8, color=INK)
        ax.text(2.06, y[2], f"{100*ex['amount'][i]:.1f}% {NAMES[i]}", ha="left", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1, 2], [JP[d] for d in DEFS])
    ax.set_ylim(P + 0.7, 0.3)
    ax.set_yticks([1, 5, 10, 15, 20])
    ax.set_ylabel("返品率の高い順の順位（1が最も高い）")
    ax.set_xlim(-0.9, 2.9)
    ax.set_title("同じ20商品でも、分母を変えると返品率の高い順が入れかわる\n（置いた値からの式どおりの率。橙は①の上位5、青は②か③でだけ上位5）")
    save(fig, "a1437_rank_slope.png", SRC)

    # 図2：200回の平均の重なりと相関
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.8))
    pairs = [("order_piece", "①と②"), ("order_amount", "①と③"), ("piece_amount", "②と③")]
    vals = [R[f"top5_overlap_{k}"].mean() for k, _ in pairs]
    axs[0].bar([l for _, l in pairs], vals, color=[BLUE, ORANGE, GREEN])
    for i, v in enumerate(vals):
        axs[0].text(i, v + 0.08, f"{v:.2f}品", ha="center", fontsize=9)
    axs[0].set_ylim(0, 5)
    axs[0].set_ylabel("上位5品の重なり（200回の平均）")
    axs[0].set_title("上位5品のうち同じ商品の数")
    vals = [R[f"corr_{k}"].mean() for k, _ in pairs]
    own_mean = np.mean([np.mean(own[d]) for d in DEFS])
    axs[1].bar([l for _, l in pairs], vals, color=[BLUE, ORANGE, GREEN])
    for i, v in enumerate(vals):
        axs[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    axs[1].axhline(own_mean, color=GRAY, ls="--", lw=1)
    axs[1].text(-0.45, own_mean + 0.08, f"灰色の線：同じ数え方で記録を作り直したとき {own_mean:.3f}", ha="left", va="bottom", fontsize=8, color=GRAY)
    axs[1].set_ylim(0, 1.15)
    axs[1].set_ylabel("順位どうしの相関（200回の平均）")
    axs[1].set_title("20商品の順位どうしの相関")
    fig.suptitle("分母の違う2つの返品率で、20商品の順位はどれだけ合うか（同じ20商品の記録を200回作り直した平均）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1437_overlap.png", SRC)

    # 図3：27通り
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for wn, c in [("all", GRAY), ("0.5-1.0", BLUE), ("0.2-0.9", ORANGE)]:
        q = grid[(grid.whole_share == wn) & (grid.variant_slope_sd == 0.5)]
        lab = {"all": "いつも全部返す", "0.5-1.0": "全部返す割合0.5〜1.0", "0.2-0.9": "全部返す割合0.2〜0.9"}[wn]
        axs[0].plot(q.lam_max, q.top5_overlap_order_piece, marker="o", color=c, label=lab)
    axs[0].set_xticks([0, 1.25, 2.5])
    axs[0].set_xlabel("1行の追加の品の数の平均の上限（λmax）")
    axs[0].set_ylabel("①と②の上位5品の重なり（品）")
    axs[0].set_ylim(0, 5.3)
    axs[0].legend(fontsize=8, loc="lower left")
    axs[0].set_title("①と②：1行の品の数と返し方で入れかわる\n（型の値と返品の結びつきの散らばり0.5）")
    for lm, c in [(0.0, GRAY), (1.25, BLUE), (2.5, ORANGE)]:
        q = grid[(grid.lam_max == lm) & (grid.whole_share == "0.2-0.9")]
        axs[1].plot(q.variant_slope_sd, q.top5_overlap_piece_amount, marker="o", color=c, label=f"λmax {lm}")
    axs[1].set_xticks([0, 0.5, 1.0])
    axs[1].set_xlabel("型の値と返品の起きやすさの結びつきの散らばり（γsd）")
    axs[1].set_ylabel("②と③の上位5品の重なり（品）")
    axs[1].set_ylim(0, 5.3)
    axs[1].legend(fontsize=8, loc="lower left")
    axs[1].set_title("②と③：高い型ほど返る・返らないの差で入れかわる\n（全部返す割合0.2〜0.9）")
    fig.suptitle("確かめ：置き方を変えた27通り（それぞれ商品の置き方を50回作り直した平均）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1437_grid.png", SRC)
    print(json.dumps(main, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
