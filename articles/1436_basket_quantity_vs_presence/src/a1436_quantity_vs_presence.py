"""1436 かごの中の個数で数えるか、入っていたかどうかで数えるかで、何個も買われる品の組の強さと順位はどれだけ違うのか？（架空のデータ）

作成者が置いた架空のスーパーの買い物のかご。品は150品。k 番目の品が選ばれる確からしさは 1÷k に比例。
客の家の人数 h は 1・2・3・4人（割合 0.3・0.3・0.25・0.15）。
1つのかごでは、品を 1＋（平均 3×(1＋g×(h−2.25)) の数の乱数）回選ぶ（基本 g＝0.2。同じ品が重なれば1つと数える）。
かごに入った品の個数は 1＋（平均 μ×(h÷2.25)^γ の数の乱数）。何個も買われる品12品は μ＝1.0〜2.5、ほかの品は μ＝0.05（基本 γ＝1）。
本当に結びついた組は12組（前の品が入ったかごに後の品がなければ、確率0.2で後の品を足す。個数は後の品の決まりで引く）。
数え方：①入っていたかどうか（かごの数で数える）②個数で数える（かごの中の1個ずつの組を全部数える＝Aの個数×Bの個数の合計）。
持ち上げの度合い：①一緒のかごの数×かごの数÷（Aのかごの数×Bのかごの数）、②（Aの個数×Bの個数の合計）×かごの数÷（Aの個数の合計×Bの個数の合計）。
基本は1万かごを50回作り直す。確かめ：γ（0・1・2）×g（0・0.2・0.4）×μの倍率（0.5・1・2）の27通り各10回。seed 1436
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1436
SRC = "架空のスーパーの買い物のかご（作成者が置いた売れやすさ・家の人数・個数の決まり・結びついた組からの乱数、seed 1436）"
K = 150
N_BASE, REPS, REPS_GRID = 10000, 50, 10
TOP = 20
H = np.array([1, 2, 3, 4])
H_P = np.array([0.3, 0.3, 0.25, 0.15])
H_MEAN = float((H * H_P).sum())  # 2.25
G_BASE, GAMMA_BASE = 0.2, 1.0
NAMED = {1: "牛乳", 2: "卵", 3: "納豆", 4: "食パン", 5: "バナナ", 6: "ヨーグルト", 7: "シリアル", 8: "玉ねぎ",
         9: "カップ麺", 10: "ねぎ", 11: "にんじん", 12: "ジャム", 13: "鶏肉", 14: "缶コーヒー", 15: "おにぎり",
         16: "キャベツ", 17: "しょうゆ", 18: "水（2L）", 19: "もやし", 20: "パスタ", 21: "トマト", 22: "豚肉",
         23: "きゅうり", 24: "炭酸水", 25: "チーズ", 26: "米", 27: "みそ", 28: "ハム", 29: "ゼリー", 30: "ツナ缶",
         31: "鮭", 32: "パスタソース", 33: "マヨネーズ", 34: "しめじ", 35: "大根", 36: "冷凍うどん", 37: "せんべい",
         38: "わかめ", 39: "ごま", 40: "カレールー", 44: "プリン", 50: "天かす", 55: "ちくわ", 60: "レモン",
         75: "福神漬け"}
NAMES = [NAMED.get(k, f"品{k:03d}") for k in range(1, K + 1)]
# 何個も買われる品（売れやすさの順の番号：個数の平均の上乗せ μ）
MULTI = {3: 2.0, 6: 1.5, 9: 1.0, 14: 2.5, 18: 1.5, 24: 1.0, 29: 1.0, 36: 2.0, 44: 1.0, 55: 1.5, 70: 1.0, 90: 2.0}
MU0 = 0.05
PAIRS = [(1, 7), (4, 12), (3, 10), (9, 15), (6, 29), (14, 44), (20, 32), (36, 50), (24, 60), (40, 75), (80, 120), (55, 100)]
Q_LINK = 0.2
IU = np.triu_indices(K, 1)
TRUE = {(min(a, b) - 1, max(a, b) - 1) for a, b in PAIRS}
IS_TRUE = np.array([(i, j) in TRUE for i, j in zip(*IU)])
IS_MULTI = np.zeros(K, bool)
IS_MULTI[[k - 1 for k in MULTI]] = True
N_MULTI_IN_PAIR = IS_MULTI[IU[0]].astype(int) + IS_MULTI[IU[1]].astype(int)
KIND = {0: "どちらも1個ずつの品", 1: "片方が何個も買われる品", 2: "両方が何個も買われる品"}


def r_(x, d=4):
    return round(float(x), d) + 0.0


def mu_vec(scale=1.0):
    mu = np.full(K, MU0)
    for k, v in MULTI.items():
        mu[k - 1] = v * scale
    return mu


def baskets(rng, N, g=G_BASE, gamma=GAMMA_BASE, mu_scale=1.0):
    p = 1.0 / np.arange(1, K + 1)
    p /= p.sum()
    h = rng.choice(H, N, p=H_P)
    lam = 3.0 * np.clip(1 + g * (h - H_MEAN), 0.05, None)
    sizes = 1 + rng.poisson(lam)
    items = rng.choice(K, sizes.sum(), p=p)
    X = np.zeros((N, K), bool)
    X[np.repeat(np.arange(N), sizes), items] = True
    for a, b in PAIRS:
        a, b = a - 1, b - 1
        X[:, b] |= X[:, a] & ~X[:, b] & (rng.random(N) < Q_LINK)
    mu = mu_vec(mu_scale)
    lamq = mu[None, :] * (h[:, None] / H_MEAN) ** gamma
    Q = np.where(X, 1 + rng.poisson(lamq), 0)
    return X, Q, h


def measures(X, Q):
    N = X.shape[0]
    Xf = X.astype(np.float64)
    co0 = np.rint(Xf.T @ Xf)
    n0 = np.diag(co0).copy()
    Qf = Q.astype(np.float64)
    co1 = np.rint(Qf.T @ Qf)
    n1 = Qf.sum(0)
    c0, c1 = co0[IU], co1[IU]
    with np.errstate(divide="ignore", invalid="ignore"):
        l0 = np.where(n0[IU[0]] * n0[IU[1]] > 0, c0 * N / (n0[IU[0]] * n0[IU[1]]), np.nan)
        l1 = np.where(n1[IU[0]] * n1[IU[1]] > 0, c1 * N / (n1[IU[0]] * n1[IU[1]]), np.nan)
    return c0, c1, l0, l1, n0, n1


def tops(rng, c0, c1, l0, l1):
    tie = rng.random(len(c0))
    ok = c0 >= 5
    sc = {"together_baskets": c0, "together_units": c1,
          "boost_baskets_min5": np.where(ok, l0, -np.inf), "boost_units_min5": np.where(ok, l1, -np.inf)}
    out = {}
    for k, s in sc.items():
        o = np.lexsort((tie, -s))[:TOP]
        out[k] = o
    return out


def rank_of(score, idx, ok=None):
    s = score if ok is None else np.where(ok, score, -np.inf)
    return int((s > s[idx]).sum() + 1)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, trows, ratio_rows = [], [], []
    true_idx = [int(np.where((IU[0] == min(a, b) - 1) & (IU[1] == max(a, b) - 1))[0][0]) for a, b in PAIRS]
    for rep in range(REPS):
        X, Q, h = baskets(rng, N_BASE)
        c0, c1, l0, l1, n0, n1 = measures(X, Q)
        tp = tops(rng, c0, c1, l0, l1)
        row = {"rep": rep}
        for k, o in tp.items():
            row[f"{k}_true"] = int(IS_TRUE[o].sum())
            row[f"{k}_share_both_multi"] = float((N_MULTI_IN_PAIR[o] == 2).mean())
            row[f"{k}_share_any_multi"] = float((N_MULTI_IN_PAIR[o] >= 1).mean())
        a0, a1 = set(tp["boost_baskets_min5"]), set(tp["boost_units_min5"])
        row["boost_top20_overlap"] = len(a0 & a1)
        b0, b1 = set(tp["together_baskets"]), set(tp["together_units"])
        row["together_top20_overlap"] = len(b0 & b1)
        row["mean_units_per_basket"] = float(Q.sum(1).mean())
        row["mean_items_per_basket"] = float(X.sum(1).mean())
        rows.append(row)
        unl = ~IS_TRUE & (c0 >= 5)
        for kk in (0, 1, 2):
            f = unl & (N_MULTI_IN_PAIR == kk)
            ratio_rows.append({"rep": rep, "kind": KIND[kk], "pairs": int(f.sum()),
                               "median_boost_baskets": float(np.median(l0[f])), "median_boost_units": float(np.median(l1[f])),
                               "median_units_over_baskets": float(np.median(l1[f] / l0[f])),
                               "share_boost_units_gt_baskets": float((l1[f] > l0[f]).mean())})
        ok = c0 >= 5
        for (a, b), s in zip(PAIRS, true_idx):
            trows.append({"rep": rep, "pair": f"{NAMES[a - 1]}・{NAMES[b - 1]}",
                          "kind": KIND[int(N_MULTI_IN_PAIR[s])], "together_baskets": c0[s], "together_units": c1[s],
                          "boost_baskets": l0[s], "boost_units": l1[s],
                          "rank_together_baskets": rank_of(c0, s), "rank_together_units": rank_of(c1, s),
                          "rank_boost_baskets_min5": rank_of(l0, s, ok), "rank_boost_units_min5": rank_of(l1, s, ok)})
        if rep == 0:
            pd.DataFrame({"item": NAMES, "sales_rank": np.arange(1, K + 1), "mu_extra_units": mu_vec(),
                          "is_multi_unit_item": IS_MULTI, "baskets_with_item": n0.astype(int),
                          "units": n1.astype(int)}).to_csv(DATA / "items.csv", index=False)
            lines = []
            for i in range(N_BASE):
                js = np.where(X[i])[0]
                lines.append(" ".join(f"{NAMES[j]}×{Q[i, j]}" for j in js))
            pd.DataFrame({"basket_id": np.arange(1, N_BASE + 1), "household": h, "n_items": X.sum(1),
                          "n_units": Q.sum(1), "items": lines}).to_csv(DATA / "baskets_one_run.csv", index=False)
            pd.DataFrame({"A": [NAMES[i] for i in IU[0]], "B": [NAMES[j] for j in IU[1]],
                          "together_baskets": c0.astype(int), "together_units": c1.astype(int),
                          "boost_baskets": np.round(l0, 4), "boost_units": np.round(l1, 4),
                          "multi_unit_items_in_pair": N_MULTI_IN_PAIR, "is_true_pair": IS_TRUE}).to_csv(
                DATA / "pairs_one_run.csv", index=False)
            top_one = []
            for k, o in tp.items():
                for rnk, s in enumerate(o, 1):
                    top_one.append({"method": k, "rank": rnk, "A": NAMES[IU[0][s]], "B": NAMES[IU[1][s]],
                                    "together_baskets": int(c0[s]), "together_units": int(c1[s]),
                                    "boost_baskets": r_(l0[s]), "boost_units": r_(l1[s]),
                                    "multi_unit_items_in_pair": int(N_MULTI_IN_PAIR[s]), "is_true_pair": bool(IS_TRUE[s])})
            pd.DataFrame(top_one).to_csv(RES / "top20_one_run.csv", index=False)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "reps50.csv", index=False)
    tr = pd.DataFrame(trows)
    tsum = tr.groupby("pair", sort=False).agg(kind=("kind", "first"), together_baskets=("together_baskets", "mean"),
                                              together_units=("together_units", "mean"),
                                              boost_baskets=("boost_baskets", "mean"), boost_units=("boost_units", "mean"),
                                              rank_together_baskets=("rank_together_baskets", "mean"),
                                              rank_together_units=("rank_together_units", "mean"),
                                              rank_boost_baskets_min5=("rank_boost_baskets_min5", "mean"),
                                              rank_boost_units_min5=("rank_boost_units_min5", "mean")).reset_index().round(4)
    tsum.to_csv(RES / "true_pairs_reps50.csv", index=False)
    rr = pd.DataFrame(ratio_rows).groupby("kind", sort=False).mean(numeric_only=True).drop(columns="rep").reset_index().round(4)
    rr.to_csv(RES / "unlinked_by_kind.csv", index=False)

    main_res = {"setting": {"items": K, "baskets": N_BASE, "reps": REPS, "g_basket_size_by_household": G_BASE,
                            "gamma_units_by_household": GAMMA_BASE, "multi_unit_items": len(MULTI), "true_pairs": len(PAIRS),
                            "link_prob": Q_LINK},
                "reps50_mean": {k: r_(v) for k, v in df.drop(columns="rep").mean().items()},
                "reps50_min_max": {k: [r_(df[k].min()), r_(df[k].max())] for k in
                                   ["together_baskets_true", "together_units_true", "boost_baskets_min5_true",
                                    "boost_units_min5_true", "boost_top20_overlap", "together_top20_overlap"]},
                "unlinked_by_kind": rr.to_dict(orient="records"),
                "true_pairs": tsum.to_dict(orient="records")}

    # ---- 確かめ：27通り ----
    g = []
    for gamma in (0.0, 1.0, 2.0):
        for gg in (0.0, 0.2, 0.4):
            for ms in (0.5, 1.0, 2.0):
                acc = []
                for rep in range(REPS_GRID):
                    X, Q, h = baskets(rng, N_BASE, g=gg, gamma=gamma, mu_scale=ms)
                    c0, c1, l0, l1, n0, n1 = measures(X, Q)
                    tp = tops(rng, c0, c1, l0, l1)
                    unl = ~IS_TRUE & (c0 >= 5) & (N_MULTI_IN_PAIR == 2)
                    acc.append([IS_TRUE[tp["boost_baskets_min5"]].sum(), IS_TRUE[tp["boost_units_min5"]].sum(),
                                (N_MULTI_IN_PAIR[tp["boost_units_min5"]] == 2).mean(),
                                (N_MULTI_IN_PAIR[tp["boost_baskets_min5"]] == 2).mean(),
                                len(set(tp["boost_baskets_min5"]) & set(tp["boost_units_min5"])),
                                np.median(l1[unl] / l0[unl]), np.median(l0[unl]),
                                (N_MULTI_IN_PAIR[tp["together_units"]] == 2).mean(),
                                len(set(tp["together_baskets"]) & set(tp["together_units"])),
                                IS_TRUE[tp["together_units"]].sum(), IS_TRUE[tp["together_baskets"]].sum()])
                a = np.array(acc, float).mean(0)
                g.append({"gamma_units_by_household": gamma, "g_basket_size_by_household": gg, "mu_scale": ms,
                          "true_in_top20_boost_baskets": r_(a[0]), "true_in_top20_boost_units": r_(a[1]),
                          "share_both_multi_top20_units": r_(a[2]), "share_both_multi_top20_baskets": r_(a[3]),
                          "boost_top20_overlap": r_(a[4]),
                          "unlinked_both_multi_median_units_over_baskets": r_(a[5]),
                          "unlinked_both_multi_median_boost_baskets": r_(a[6]),
                          "share_both_multi_top20_together_units": r_(a[7]), "together_top20_overlap": r_(a[8]),
                          "true_in_top20_together_units": r_(a[9]), "true_in_top20_together_baskets": r_(a[10])})
    g = pd.DataFrame(g)
    g.to_csv(RES / "grid27.csv", index=False)
    main_res["grid27"] = {
        "true_in_top20_boost_baskets_range": [r_(g.true_in_top20_boost_baskets.min()), r_(g.true_in_top20_boost_baskets.max())],
        "true_in_top20_boost_units_range": [r_(g.true_in_top20_boost_units.min()), r_(g.true_in_top20_boost_units.max())],
        "share_both_multi_top20_units_range": [r_(g.share_both_multi_top20_units.min()), r_(g.share_both_multi_top20_units.max())],
        "share_both_multi_top20_units_range_gamma0": [r_(g[g.gamma_units_by_household == 0].share_both_multi_top20_units.min()),
                                                     r_(g[g.gamma_units_by_household == 0].share_both_multi_top20_units.max())],
        "ratio_range_gamma0": [r_(g[g.gamma_units_by_household == 0].unlinked_both_multi_median_units_over_baskets.min()),
                               r_(g[g.gamma_units_by_household == 0].unlinked_both_multi_median_units_over_baskets.max())],
        "ratio_range_gamma2": [r_(g[g.gamma_units_by_household == 2].unlinked_both_multi_median_units_over_baskets.min()),
                               r_(g[g.gamma_units_by_household == 2].unlinked_both_multi_median_units_over_baskets.max())],
        "boost_top20_overlap_range": [r_(g.boost_top20_overlap.min()), r_(g.boost_top20_overlap.max())],
        "share_both_multi_top20_together_units_range": [r_(g.share_both_multi_top20_together_units.min()),
                                                        r_(g.share_both_multi_top20_together_units.max())],
        "together_top20_overlap_range": [r_(g.together_top20_overlap.min()), r_(g.together_top20_overlap.max())]}

    # ---- 図1：上位20組の中身 ----
    m = main_res["reps50_mean"]
    meths = [("together_baskets", "①一緒の\nかごの数"), ("together_units", "②一緒の\n個数"),
             ("boost_baskets_min5", "①持ち上げ\nの度合い"), ("boost_units_min5", "②持ち上げ\nの度合い")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    vals = [m[f"{k}_true"] for k, _ in meths]
    bars = axes[0].bar([l for _, l in meths], vals, color=[BLUE, ORANGE, BLUE, ORANGE])
    for bb, v in zip(bars, vals):
        axes[0].text(bb.get_x() + bb.get_width() / 2, v, f"{v}組", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, 12)
    axes[0].set_title("上位20組に入った本当の組（12組中）", fontsize=11)
    vals = [m[f"{k}_share_both_multi"] * 100 for k, _ in meths]
    bars = axes[1].bar([l for _, l in meths], vals, color=[BLUE, ORANGE, BLUE, ORANGE])
    for bb, v in zip(bars, vals):
        axes[1].text(bb.get_x() + bb.get_width() / 2, v, f"{r_(v, 2)}%", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("上位20組のうち、両方が何個も買われる品の組（%）", fontsize=11)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("入っていたかどうか（①）と個数（②）で数えた上位20組（1万かご、50回の平均。\n持ち上げの度合いは一緒に5かご以上の組だけ）", fontsize=12, y=1.07)
    save(fig, "a1436_top20.png", SRC)

    # ---- 図2：結びつきのない組の①と②（1回目と同じ置き方の最後の回ではなく、基本の50回の中央値） ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(3)
    w = 0.38
    ax.bar(x - w / 2, rr.median_boost_baskets, w, color=BLUE, label="①入っていたかどうか")
    ax.bar(x + w / 2, rr.median_boost_units, w, color=ORANGE, label="②個数")
    for i in range(3):
        ax.text(i - w / 2, rr.median_boost_baskets[i], f"{rr.median_boost_baskets[i]}", ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2, rr.median_boost_units[i], f"{rr.median_boost_units[i]}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rr.kind)
    ax.set_ylim(0, 1.6)
    ax.set_ylabel("持ち上げの度合い（中央値）")
    ax.set_title("結びつきを置いていない組（一緒に5かご以上、50回の平均）", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1436_unlinked.png", SRC)

    # ---- 図3：27通り ----
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey="row")
    for c_, gamma in enumerate((0.0, 1.0, 2.0)):
        for gg, col in zip((0.0, 0.2, 0.4), (GREEN, BLUE, ORANGE)):
            s = g[(g.gamma_units_by_household == gamma) & (g.g_basket_size_by_household == gg)]
            axes[0, c_].plot(s.mu_scale, s.unlinked_both_multi_median_units_over_baskets, "o-", color=col,
                             label=f"かごの品数の人数による差 g={gg}")
            axes[1, c_].plot(s.mu_scale, s.share_both_multi_top20_together_units * 100, "o-", color=col)
        axes[0, c_].axhline(1, color=INK, lw=0.8)
        axes[0, c_].set_ylim(0, 2)
        axes[1, c_].set_ylim(0, 100)
        axes[0, c_].set_title(f"個数の人数による差 γ={gamma:g}", fontsize=10.5)
        for ax in axes[:, c_]:
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks([0.5, 1, 2])
            ax.set_xticklabels(["0.5", "1", "2"])
        axes[1, c_].set_xlabel("何個も買われる品の個数の上乗せ（倍率）")
    axes[0, 0].set_ylabel("結びつきのない両方何個もの組\n②÷①の持ち上げの度合い（中央値）", fontsize=9)
    axes[1, 0].set_ylabel("②一緒の個数の上位20組のうち\n両方が何個も買われる品の組（%）", fontsize=9)
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("置き方を変えた27通り（各10回の平均）", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "a1436_grid.png", SRC)

    with open(RES / "a1436_main.json", "w", encoding="utf-8") as fh:
        json.dump(main_res, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in main_res.items() if k != "true_pairs"}, ensure_ascii=False, indent=1))
    print(tsum.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
