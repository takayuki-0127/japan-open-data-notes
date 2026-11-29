"""1425 一緒に買われた件数で並べるか、持ち上げの度合いで並べるかで、本当に結びついた組は上位にどれだけ入るのか？（架空のデータ）

作成者が置いた架空のスーパーの買い物のかご。品は200品。k 番目の品の売れやすさは 1÷k^s に比例（基本 s＝1.0）。
1つのかごでは、品を 1＋（平均 lam の数の乱数）回（基本 lam＝3、平均4回）、売れやすさに比例して選ぶ（同じ品が重なれば1つと数える）。
本当に結びついた組は10組。前の品が入ったかごに後の品がなければ、確率 q（基本0.2）で後の品を足す。
並べ方：①一緒に買われた件数 ②持ち上げの度合い（一緒の件数×かごの数÷（それぞれの件数の積）） ③持ち上げの度合い（一緒の件数5件以上の組だけ）
 ④見込みとの差の件数（一緒の件数−それぞれの件数の積÷かごの数）。19,900組の上位20組に本当の組がいくつ入るか。
基本は1万かご×50回。確かめ：s（0.6・1.0・1.4）×lam（1・3・7）×かごの数（2,000・10,000・30,000）の27通り各10回、q を4通り各20回。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1425_basket_model import NAMES, K, PAIRS, make_baskets, counts, popularity

SEED = 1425
SRC = "架空のスーパーの買い物のかご（作成者が置いた売れやすさ・結びついた組からの乱数、seed 1425）"
N_BASE, REPS = 10000, 50
TOP = 20
METHODS = ["count", "boost", "boost_min5", "excess"]
LABELS = {"count": "①一緒に買われた\n件数", "boost": "②持ち上げの\n度合い", "boost_min5": "③持ち上げの度合い\n（5件以上）",
          "excess": "④見込みとの差\nの件数"}
IU = np.triu_indices(K, 1)
TRUE = set((min(a, b) - 1, max(a, b) - 1) for a, b in PAIRS)
OFFS = {"コーヒー豆": (-160, -22), "カレールー": (-75, -48), "パスタ": (6, 14), "紅茶": (-70, 10), "トマト": (-5, -50),
        "じゃがいも": (8, 6)}
IS_TRUE = np.array([(i, j) in TRUE for i, j in zip(*IU)])


def r(x, d=4):
    return round(float(x), d) + 0.0


def scores(co, n, N):
    c = co[IU].astype(float)
    na, nb = n[IU[0]].astype(float), n[IU[1]].astype(float)
    exp = na * nb / N
    with np.errstate(divide="ignore", invalid="ignore"):
        boost = np.where(exp > 0, c / exp, 0.0)
    b5 = np.where(c >= 5, boost, -np.inf)
    return {"count": c, "boost": np.where(c >= 1, boost, -np.inf), "boost_min5": b5, "excess": c - exp}, c, exp, boost


def top_idx(score, rng):
    tie = rng.random(len(score))
    o = np.lexsort((tie, -score))
    return o[:TOP]


def one_run(rng, N, s=1.0, lam=3.0, q=0.2):
    X = make_baskets(rng, N, s, lam, q)
    co, n = counts(X)
    sc, c, exp, boost = scores(co, n, N)
    out = {}
    for m in METHODS:
        t = top_idx(sc[m], rng)
        out[m] = {"true": int(IS_TRUE[t].sum()), "median_co": float(np.median(c[t])),
                  "share_pop10": float(np.mean((IU[0][t] < 10) & (IU[1][t] < 10))),
                  "share_co_le2": float(np.mean(c[t] <= 2))}
    return out, X, co, n, sc, c, exp, boost


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_items": K, "n_pairs_all": int(len(IU[0])), "n_true_pairs": len(PAIRS),
           "baskets": N_BASE, "reps": REPS, "top": TOP}

    # 1回目（表と図に使う）
    o1, X, co, n, sc, c, exp, boost = one_run(rng, N_BASE)
    sizes = X.sum(1)
    res["one_run"] = {"mean_items_per_basket": r(sizes.mean(), 3), "share_single_item": r((sizes == 1).mean()),
                      "share_top_item": r(n[0] / N_BASE), "share_bottom_item": r(n[-1] / N_BASE),
                      "top_vs_bottom_count_ratio": r(n[0] / n[-1], 2),
                      **{m: o1[m] for m in METHODS}}
    # 本当の10組の順位
    ranks = {}
    for m in METHODS:
        tie = np.random.default_rng(SEED + 7).random(len(IU[0]))
        o = np.lexsort((tie, -sc[m]))
        rk = np.empty(len(o), int); rk[o] = np.arange(1, len(o) + 1)
        ranks[m] = rk
    rows = []
    for a, b in PAIRS:
        i, j = min(a, b) - 1, max(a, b) - 1
        k = np.where((IU[0] == i) & (IU[1] == j))[0][0]
        rows.append({"item_a": NAMES[a - 1], "item_b": NAMES[b - 1], "sales_rank_a": a, "sales_rank_b": b,
                     "count_a": int(n[a - 1]), "count_b": int(n[b - 1]), "together": int(c[k]),
                     "expected_if_unlinked": r(exp[k], 2), "boost": r(boost[k], 3),
                     **{f"rank_{m}": int(ranks[m][k]) for m in METHODS}})
    tp = pd.DataFrame(rows)
    tp.to_csv(RES / "true_pairs_one_run.csv", index=False)
    # 1回目の上位20組
    trows = []
    for m in METHODS:
        t = top_idx(sc[m], np.random.default_rng(SEED + 7))
        for rnk, k in enumerate(t, 1):
            trows.append({"method": m, "rank": rnk, "item_a": NAMES[IU[0][k]], "item_b": NAMES[IU[1][k]],
                          "together": int(c[k]), "boost": r(boost[k], 3), "excess": r(c[k] - exp[k], 2),
                          "is_true_pair": bool(IS_TRUE[k])})
    pd.DataFrame(trows).to_csv(RES / "top20_one_run.csv", index=False)
    # 結びつきを置いていない組
    un = (~IS_TRUE) & (exp >= 5)
    res["one_run"]["unlinked_expected_ge5"] = {"n_pairs": int(un.sum()), "share_boost_gt1": r((boost[un] > 1).mean()),
                                               "median_boost": r(np.median(boost[un]), 4)}
    # データ
    pd.DataFrame({"sales_rank": np.arange(1, K + 1), "item": NAMES, "pick_share": np.round(popularity(1.0), 7),
                  "baskets_with_item": n}).to_csv(DATA / "items.csv", index=False)
    pd.DataFrame({"basket_id": np.arange(1, N_BASE + 1), "n_items": sizes,
                  "items": [" ".join(NAMES[j] for j in np.where(X[i])[0]) for i in range(N_BASE)]}
                 ).to_csv(DATA / "baskets_one_run.csv", index=False)
    scat = pd.DataFrame({"item_a": [NAMES[i] for i in IU[0]], "item_b": [NAMES[j] for j in IU[1]], "together": c.astype(int),
                         "expected_if_unlinked": np.round(exp, 3), "boost": np.round(boost, 4), "is_true_pair": IS_TRUE})
    scat.to_csv(DATA / "pairs_one_run.csv", index=False)

    # 50回
    acc = {m: {"true": [], "median_co": [], "share_pop10": [], "share_co_le2": []} for m in METHODS}
    for m in METHODS:
        for k2 in acc[m]:
            acc[m][k2].append(o1[m][k2])
    for _ in range(REPS - 1):
        o, *_ = one_run(rng, N_BASE)
        for m in METHODS:
            for k2 in acc[m]:
                acc[m][k2].append(o[m][k2])
    res["reps50"] = {m: {"true_mean": r(np.mean(acc[m]["true"]), 2), "true_min": int(min(acc[m]["true"])),
                         "true_max": int(max(acc[m]["true"])), "median_co_mean": r(np.mean(acc[m]["median_co"]), 1),
                         "share_both_top10_items": r(np.mean(acc[m]["share_pop10"])),
                         "share_together_le2": r(np.mean(acc[m]["share_co_le2"]))} for m in METHODS}

    # 確かめ1：27通り
    grows = []
    for s in [0.6, 1.0, 1.4]:
        for lam in [1.0, 3.0, 7.0]:
            for N in [2000, 10000, 30000]:
                a2 = {m: [] for m in METHODS}
                mi = []
                for _ in range(10):
                    o, Xg, *_ = one_run(rng, N, s, lam)
                    mi.append(Xg.sum(1).mean())
                    for m in METHODS:
                        a2[m].append(o[m]["true"])
                p = popularity(s)
                grows.append({"sales_skew": s, "mean_draws": 1 + lam, "mean_items_actual": r(np.mean(mi), 3), "baskets": N, "top_vs_bottom_pick_share": r(p[0] / p[-1], 1),
                              **{f"true_{m}": r(np.mean(a2[m]), 2) for m in METHODS}})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = {f"true_{m}_range": [r(grid[f"true_{m}"].min(), 2), r(grid[f"true_{m}"].max(), 2)] for m in METHODS}
    res["grid27"]["n_count_le_boost_min5"] = int((grid["true_count"] <= grid["true_boost_min5"]).sum())
    res["grid27"]["n_boost_min5_best"] = int((grid["true_boost_min5"] >= grid[[f"true_{m}" for m in METHODS]].max(1)).sum())
    res["grid27"]["n_excess_best"] = int((grid["true_excess"] >= grid[[f"true_{m}" for m in METHODS]].max(1)).sum())
    # 確かめ2：結びつきの強さ
    qrows = []
    for q in [0.1, 0.2, 0.3, 0.5]:
        a2 = {m: [] for m in METHODS}
        for _ in range(20):
            o, *_ = one_run(rng, N_BASE, 1.0, 3.0, q)
            for m in METHODS:
                a2[m].append(o[m]["true"])
        qrows.append({"link_prob": q, **{f"true_{m}": r(np.mean(a2[m]), 2) for m in METHODS}})
    qd = pd.DataFrame(qrows)
    qd.to_csv(RES / "by_link_strength.csv", index=False)

    # 図1：50回の平均
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    vals = [res["reps50"][m]["true_mean"] for m in METHODS]
    cols = [GRAY, ORANGE, BLUE, GREEN]
    b = ax.bar([LABELS[m] for m in METHODS], vals, color=cols)
    for bi, v, m in zip(b, vals, METHODS):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.15, f"{v:g}組", ha="center", fontsize=10)
        ax.text(bi.get_x() + bi.get_width() / 2, 0.25, f"上位20組の\n一緒の件数\n中央値{res['reps50'][m]['median_co_mean']:g}件",
                ha="center", fontsize=8, color="white")
    ax.set_ylim(0, 12)
    ax.set_ylabel("上位20組に入った本当の組（12組中）")
    ax.set_title("並べ方ごとの上位20組に入った本当の組（1万かご、50回の平均）")
    save(fig, "a1425_top20_true.png", SRC)

    # 図2：1回目の全組
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    m1 = (c >= 1) & ~IS_TRUE
    ax.scatter(c[m1], boost[m1], s=6, color=LIGHT, label="結びつきを置いていない組")
    ax.scatter(c[IS_TRUE], boost[IS_TRUE], s=40, color=ORANGE, label="本当に結びついた組", zorder=3)
    for _, rw in tp.iterrows():
        k = np.where((IU[0] == min(rw.sales_rank_a, rw.sales_rank_b) - 1) & (IU[1] == max(rw.sales_rank_a, rw.sales_rank_b) - 1))[0][0]
        dx, dy = OFFS.get(rw.item_a, (4, 3))
        ax.annotate(f"{rw.item_a}・{rw.item_b}", (c[k], boost[k]), fontsize=7.5, xytext=(dx, dy), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5) if (dx, dy) != (4, 3) else None)
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.axvline(5, color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("一緒に買われたかごの数（対数）")
    ax.set_ylabel("持ち上げの度合い（対数、1＝結びつきなし並み）")
    ax.set_title("1万かご・1回目の19,900組（点線は5件）")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "a1425_pairs_scatter.png", SRC)

    # 図3：27通り（かご1万）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    g = grid[grid.baskets == 10000]
    for ax, s in zip(axes, [0.6, 1.0, 1.4]):
        gg = g[g.sales_skew == s]
        x = np.arange(3); w = 0.2
        for i, m in enumerate(METHODS):
            ax.bar(x + (i - 1.5) * w, gg[f"true_{m}"], w, color=cols[i], label=LABELS[m].replace("\n", ""))
        ax.set_xticks(x); ax.set_xticklabels([f"{v:.2f}品" for v in gg.mean_items_actual])
        ax.set_xlabel("1つのかごの品数（平均）", fontsize=9)
        ax.set_title(f"売れやすさの偏り {s}", fontsize=11)
        ax.set_ylim(0, 12)
    axes[0].set_ylabel("上位20組に入った本当の組（12組中）")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("置き方を変えたとき（1万かご、各10回の平均）", y=1.02)
    save(fig, "a1425_grid.png", SRC + "。かご2,000・30,000の通りは results/grid27.csv", y=-0.13)

    res["run_sec"] = r(time.time() - t0, 1)
    rs = res.pop("run_sec")
    with open(RES / "a1425_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1)); print(qd); print(grid); print(tp); print("sec", rs)


if __name__ == "__main__":
    main()
