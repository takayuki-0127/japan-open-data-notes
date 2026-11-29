"""1426 「Aを買ったかごのうちBも買った割合」と「Bを買ったかごのうちAも買った割合」は、同じ組でどれだけ違い、
どちらの向きで並べるかで上位の組はどう入れかわるのか？（架空のデータ）

作成者が置いた架空のスーパーの200品（1425 と同じ作り）。k 番目の品が選ばれる確からしさは 1÷k^s に比例（基本 s＝1.0）。
1つのかごでは品を 1＋（平均3の数の乱数）回選ぶ。本当に結びついた組は12組（前の品→後の品、確率 q＝0.2 で後の品を足す）。
向きのある割合：「Aを買ったかごのうちBも買った割合」＝一緒のかごの数÷Aのかごの数。2つの向きの比は、Bのかごの数÷Aのかごの数に式どおり等しい。
並べ方：(a) 向きのある39,800通りを割合で並べる（一緒に5件以上）。(b) 組ごとに「よく売れる方から見た割合」と「あまり売れない方から見た割合」で並べる。
基本は1万かごを50回。確かめ：s（0.6・1.0・1.4）× 一緒の件数の下限（1・5・20件）× q（0.1・0.2・0.4）の27通り各10回。
置いた向きを逆にした（後の品→前の品で足す）作りでも数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1426_basket_model import NAMES, K, PAIRS, make_baskets, counts

SEED = 1426
SRC = "架空のスーパーの買い物のかご（作成者が置いた売れやすさ・結びついた組からの乱数、seed 1426）"
N_BASE, REPS, TOP, MIN_CO = 10000, 50, 20, 5
POP5 = 5
IU = np.triu_indices(K, 1)
TRUE_U = set((min(a, b) - 1, max(a, b) - 1) for a, b in PAIRS)
IS_TRUE_U = np.array([(i, j) in TRUE_U for i, j in zip(*IU)])
DA, DB = np.where(~np.eye(K, dtype=bool))  # 向きのある組（A→B）
IS_TRUE_D = np.array([(min(a, b), max(a, b)) in TRUE_U for a, b in zip(DA, DB)])
PLACED = set((a - 1, b - 1) for a, b in PAIRS)
IS_PLACED_D = np.array([(a, b) in PLACED for a, b in zip(DA, DB)])
IS_PLACED_D_REV = np.array([(b, a) in PLACED for a, b in zip(DA, DB)])


def r(x, d=4):
    return round(float(x), d) + 0.0


def rank_top(score, rng, top=TOP):
    tie = rng.random(len(score))
    return np.lexsort((tie, -score))[:top]


def one_run(rng, N, s=1.0, q=0.2, min_co=MIN_CO, reverse=False):
    X = make_baskets(rng, N, s, 3.0, q, reverse=reverse)
    co, n = counts(X)
    # (a) 向きのある割合
    cd = co[DA, DB].astype(float)
    share_d = np.where(cd >= min_co, cd / np.maximum(n[DA], 1), -np.inf)
    td = rank_top(share_d, rng)
    # (b) 組ごとの2つの向き
    cu = co[IU].astype(float)
    ni, nj = n[IU[0]].astype(float), n[IU[1]].astype(float)
    big, small = np.maximum(ni, nj), np.minimum(ni, nj)
    ok = cu >= min_co
    from_big = np.where(ok, cu / np.maximum(big, 1), -np.inf)     # よく売れる方から見た割合（小さい方の割合）
    from_small = np.where(ok, cu / np.maximum(small, 1), -np.inf)  # あまり売れない方から見た割合（大きい方の割合）
    boost = np.where(ok, cu * N / np.maximum(ni * nj, 1), -np.inf)
    tb, ts, tl = rank_top(from_big, rng), rank_top(from_small, rng), rank_top(boost, rng)
    # 後ろの品（B）が売れやすさの上位5品か：実際のかごの数の順で数える
    pop_order = np.argsort(-n, kind="stable")
    top5 = set(pop_order[:POP5].tolist())
    placed_d = IS_PLACED_D_REV if reverse else IS_PLACED_D
    out = {"dir_true": int(IS_TRUE_D[td].sum()), "dir_placed": int(placed_d[td].sum()),
           "dir_share_b_top5": float(np.mean([b in top5 for b in DB[td]])),
           "dir_share_a_top5": float(np.mean([a in top5 for a in DA[td]])),
           "dir_share_b_top1": float(np.mean(DB[td] == pop_order[0])),
           "frombig_true": int(IS_TRUE_U[tb].sum()), "fromsmall_true": int(IS_TRUE_U[ts].sum()), "boost_true": int(IS_TRUE_U[tl].sum()),
           "overlap_big_small": len(set(tb) & set(ts)), "overlap_small_boost": len(set(ts) & set(tl)),
           "overlap_big_boost": len(set(tb) & set(tl)),
           "fromsmall_share_partner_top5": float(np.mean([(IU[0][k] in top5) or (IU[1][k] in top5) for k in ts])),
           "frombig_share_partner_top5": float(np.mean([(IU[0][k] in top5) or (IU[1][k] in top5) for k in tb]))}
    # 本当の組の大きい方の向きが置いた向きと同じか
    same = []
    for a, b in PAIRS:
        a, b = a - 1, b - 1
        if reverse:
            a, b = b, a
        ab, ba = co[a, b] / n[a], co[a, b] / n[b]
        same.append(ab > ba)
    out["true_larger_is_placed"] = int(np.sum(same))
    return out, X, co, n, (td, tb, ts, tl, share_d, from_big, from_small, boost)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_items": K, "n_directed": int(len(DA)), "n_pairs": int(len(IU[0])), "baskets": N_BASE,
           "reps": REPS, "top": TOP, "min_together": MIN_CO}
    o1, X, co, n, (td, tb, ts, tl, share_d, from_big, from_small, boost) = one_run(rng, N_BASE)
    res["one_run"] = dict(o1)
    res["one_run"]["top_item"] = NAMES[int(np.argmax(n))]
    res["one_run"]["top_item_share_of_baskets"] = r(n.max() / N_BASE)

    # 本当の12組の2つの向き
    rows = []
    for a, b in PAIRS:
        i, j = a - 1, b - 1
        rows.append({"item_a": NAMES[i], "item_b": NAMES[j], "count_a": int(n[i]), "count_b": int(n[j]), "together": int(co[i, j]),
                     "share_b_given_a": r(co[i, j] / n[i]), "share_a_given_b": r(co[i, j] / n[j]),
                     "ratio_b_given_a_over_a_given_b": r((co[i, j] / n[i]) / (co[i, j] / n[j]), 4),
                     "count_b_over_count_a": r(n[j] / n[i], 4),
                     "larger_over_smaller": r(max(n[i], n[j]) / min(n[i], n[j]), 3),
                     "boost": r(co[i, j] * N_BASE / (n[i] * n[j]), 3)})
    tp = pd.DataFrame(rows)
    tp.to_csv(RES / "true_pairs_both_ways.csv", index=False)
    lr = np.maximum(tp.ratio_b_given_a_over_a_given_b, 1 / tp.ratio_b_given_a_over_a_given_b)
    res["one_run"]["true_pairs_larger_over_smaller"] = {"min": r(lr.min(), 3), "max": r(lr.max(), 3), "median": r(lr.median(), 3)}
    res["one_run"]["max_abs_diff_ratio_vs_count_ratio"] = r(np.abs(tp.ratio_b_given_a_over_a_given_b - tp.count_b_over_count_a).max(), 10)
    # すべての組（一緒に5件以上）の2つの向きの比
    cu = co[IU].astype(float); ni, nj = n[IU[0]].astype(float), n[IU[1]].astype(float)
    ok = cu >= MIN_CO
    big_over_small = np.maximum(ni, nj)[ok] / np.minimum(ni, nj)[ok]
    res["one_run"]["pairs_min5"] = {"n_pairs": int(ok.sum()), "median_larger_over_smaller": r(np.median(big_over_small), 3),
                                    "share_ge2": r((big_over_small >= 2).mean()), "share_ge10": r((big_over_small >= 10).mean())}

    # 1回目の上位20
    rng_t = np.random.default_rng(SEED + 7)
    trows = []
    for rk, k in enumerate(td, 1):
        a, b = DA[k], DB[k]
        trows.append({"list": "directed", "rank": rk, "item_a": NAMES[a], "item_b": NAMES[b], "together": int(co[a, b]),
                      "share": r(co[a, b] / n[a]), "reverse_share": r(co[a, b] / n[b]), "is_true_pair": bool(IS_TRUE_D[k]),
                      "is_placed_direction": bool(IS_PLACED_D[k])})
    for name, t in [("from_more_sold", tb), ("from_less_sold", ts), ("boost", tl)]:
        for rk, k in enumerate(t, 1):
            i, j = IU[0][k], IU[1][k]
            hi, lo = (i, j) if n[i] >= n[j] else (j, i)
            trows.append({"list": name, "rank": rk, "item_a": NAMES[hi], "item_b": NAMES[lo], "together": int(co[i, j]),
                          "share": r(co[i, j] / n[hi]), "reverse_share": r(co[i, j] / n[lo]), "is_true_pair": bool(IS_TRUE_U[k]),
                          "is_placed_direction": None})
    top = pd.DataFrame(trows)
    top.to_csv(RES / "top20_one_run.csv", index=False)
    pd.DataFrame({"sales_rank": np.arange(1, K + 1), "item": NAMES, "baskets_with_item": n}).to_csv(DATA / "items.csv", index=False)
    pd.DataFrame({"item_a": [NAMES[i] for i in IU[0]], "item_b": [NAMES[j] for j in IU[1]], "count_a": n[IU[0]], "count_b": n[IU[1]],
                  "together": co[IU]}).query("together >= 1").to_csv(DATA / "pairs_one_run.csv", index=False)

    # 50回
    keys = list(o1.keys())
    acc = {k: [o1[k]] for k in keys}
    for _ in range(REPS - 1):
        o, *_ = one_run(rng, N_BASE)
        for k in keys:
            acc[k].append(o[k])
    res["reps50"] = {k: r(np.mean(v), 4) for k, v in acc.items()}
    res["reps50"]["dir_true_range"] = [int(min(acc["dir_true"])), int(max(acc["dir_true"]))]
    res["reps50"]["overlap_big_small_range"] = [int(min(acc["overlap_big_small"])), int(max(acc["overlap_big_small"]))]
    # 置いた向きを逆に
    accr = {k: [] for k in keys}
    for _ in range(REPS):
        o, *_ = one_run(rng, N_BASE, reverse=True)
        for k in keys:
            accr[k].append(o[k])
    res["reps50_reversed"] = {k: r(np.mean(v), 4) for k, v in accr.items()}

    # 27通り
    grows = []
    for s in [0.6, 1.0, 1.4]:
        for mc in [1, 5, 20]:
            for q in [0.1, 0.2, 0.4]:
                a2 = {k: [] for k in keys}
                for _ in range(10):
                    o, *_ = one_run(rng, N_BASE, s, q, mc)
                    for k in keys:
                        a2[k].append(o[k])
                grows.append({"sales_skew": s, "min_together": mc, "link_prob": q,
                              **{k: r(np.mean(a2[k]), 3) for k in ["dir_true", "dir_placed", "dir_share_b_top5", "dir_share_a_top5",
                                                                     "frombig_true", "fromsmall_true", "boost_true", "overlap_big_small",
                                                                     "fromsmall_share_partner_top5", "true_larger_is_placed"]}})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = {c + "_range": [r(grid[c].min(), 3), r(grid[c].max(), 3)] for c in
                     ["dir_true", "dir_share_b_top5", "overlap_big_small", "frombig_true", "fromsmall_true", "true_larger_is_placed"]}

    # 図1：本当の12組の2つの向き
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y = np.arange(len(tp))[::-1]
    ax.barh(y + 0.2, tp.share_b_given_a * 100, 0.4, color=BLUE, label="前の品を買ったかごのうち後の品も買った割合（置いた向き）")
    ax.barh(y - 0.2, tp.share_a_given_b * 100, 0.4, color=ORANGE, label="後の品を買ったかごのうち前の品も買った割合")
    ax.set_yticks(y); ax.set_yticklabels([f"{a}→{b}" for a, b in zip(tp.item_a, tp.item_b)], fontsize=9)
    for yy, a_, b_, rr in zip(y, tp.share_b_given_a, tp.share_a_given_b, tp.larger_over_smaller):
        ax.text(max(a_, b_) * 100 + 1, yy, f"比 {rr:.3f}倍", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("割合（%）")
    ax.set_title("本当の12組の2つの向きの割合（1万かご・1回目）")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "a1426_true_pairs_both_ways.png", SRC + "。比は大きい方÷小さい方で、2つの品のかごの数の比に等しい（式どおり）")

    # 図2：50回の上位20組の中身
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["向きのある割合の上位20\n後の品が売れ筋5品", "同じく\n前の品が売れ筋5品", "あまり売れない方から\n見た割合の上位20\n相手が売れ筋5品",
            "よく売れる方から\n見た割合の上位20\n相手が売れ筋5品"]
    vals = [res["reps50"]["dir_share_b_top5"] * 100, res["reps50"]["dir_share_a_top5"] * 100,
            res["reps50"]["fromsmall_share_partner_top5"] * 100, res["reps50"]["frombig_share_partner_top5"] * 100]
    b = ax.bar(labs, vals, color=[ORANGE, GRAY, ORANGE, BLUE])
    for bi, v in zip(b, vals):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1, f"{v:.4g}%", ha="center", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("上位20組に占める割合（%）")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_title("上位20組のうち、売れ筋5品が入った組の割合（50回の平均）")
    save(fig, "a1426_top20_bestsellers.png", SRC + "。一緒に5件以上の組。売れ筋5品はその回のかごの数の上位5品")

    # 図3：27通りの重なり
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    cols = {0.1: LIGHT, 0.2: BLUE, 0.4: INK}
    for ax, s in zip(axes, [0.6, 1.0, 1.4]):
        g = grid[grid.sales_skew == s]
        x = np.arange(3); w = 0.26
        for i, q in enumerate([0.1, 0.2, 0.4]):
            gg = g[g.link_prob == q]
            ax.bar(x + (i - 1) * w, gg.overlap_big_small, w, color=cols[q], label=f"後の品を足す確率{q}")
        ax.set_xticks(x); ax.set_xticklabels([f"{m}件以上" for m in [1, 5, 20]])
        ax.set_xlabel("一緒の件数の下限", fontsize=9)
        ax.set_title(f"売れやすさの偏り {s}", fontsize=11)
        ax.set_ylim(0, 20); ax.set_yticks([0, 5, 10, 15, 20])
    axes[0].set_ylabel("2つの向きの上位20組の重なり（組）")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("よく売れる方から見た割合と、あまり売れない方から見た割合の上位20組の重なり（各10回の平均）", y=1.02, fontsize=11)
    save(fig, "a1426_overlap_grid.png", SRC, y=-0.13)

    rs = r(time.time() - t0, 1)
    with open(RES / "a1426_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1)); print(tp.to_string()); print(grid.to_string()); print("sec", rs)


if __name__ == "__main__":
    main()
