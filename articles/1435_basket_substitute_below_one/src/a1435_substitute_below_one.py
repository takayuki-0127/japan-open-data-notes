"""1435 どちらか1つを買う品の組は、持ち上げの度合いで1をどれだけ下回り、結びつきのない組の振れと見分けられるのか？（架空のデータ）

作成者が置いた架空のスーパーの買い物のかご。品は200品。k 番目の品が選ばれる確からしさは 1÷k に比例。
1つのかごでは、品を 1＋（平均 lam の数の乱数）回（基本 lam＝3）選ぶ（同じ品が重なれば1つと数える）。
どちらか1つを買う品の組（同じ種類の別の品）を10組置く。両方がかごに入ったら、確率 e（基本0.9）でどちらか一方（半々）を外す。
それ以外の組には結びつきを置かない。
持ち上げの度合い＝一緒のかごの数×かごの数÷（それぞれのかごの数の積）。
結びつきのない組を「結びつきがないときの見込み（それぞれのかごの数の積÷かごの数）」で6つの帯に分け、帯ごとの下2.5%の値より下に出たら
「結びつきのない組の振れと見分けられた」と数える。
基本は1万かごを50回作り直す。確かめ：かごの数（2,000・10,000・50,000）×e（0.5・0.8・0.95）×lam（1・3・7）の27通り各10回。seed 1435
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1435
SRC = "架空のスーパーの買い物のかご（作成者が置いた売れやすさ・どちらか1つを買う品の組からの乱数、seed 1435）"
K = 200
N_BASE, REPS, REPS_GRID = 10000, 50, 10
E_BASE, LAM_BASE = 0.9, 3.0
# どちらか1つを買う品の組（売れやすさの順の番号）と名前
SUBS = [(2, 6, "緑茶（2L）", "麦茶（2L）"), (4, 15, "牛乳", "豆乳"), (8, 20, "食パン", "ロールパン"),
        (12, 30, "バター", "マーガリン"), (25, 40, "赤みそ", "白みそ"), (35, 60, "冷凍うどん", "冷凍そば"),
        (50, 90, "ウスターソース", "中濃ソース"), (80, 150, "品080", "品150"), (100, 110, "品100", "品110"),
        (120, 190, "品120", "品190")]
NAMES = [f"品{k:03d}" for k in range(1, K + 1)]
for i, j, a, b in SUBS:
    NAMES[i - 1], NAMES[j - 1] = a, b
BINS = [0.3, 1, 3, 10, 30, 100, np.inf]
BIN_LAB = ["0.3〜1件", "1〜3件", "3〜10件", "10〜30件", "30〜100件", "100件以上"]
IU = np.triu_indices(K, 1)
SUB_SET = {(i - 1, j - 1) for i, j, _, _ in SUBS}
IS_SUB = np.array([(a, b) in SUB_SET for a, b in zip(*IU)])
SUB_IDX = [int(np.where((IU[0] == i - 1) & (IU[1] == j - 1))[0][0]) for i, j, _, _ in SUBS]


def r_(x, d=4):
    return round(float(x), d) + 0.0


def baskets(rng, N, e=E_BASE, lam=LAM_BASE):
    p = 1.0 / np.arange(1, K + 1)
    p /= p.sum()
    sizes = 1 + rng.poisson(lam, N)
    items = rng.choice(K, sizes.sum(), p=p)
    X = np.zeros((N, K), bool)
    X[np.repeat(np.arange(N), sizes), items] = True
    for i, j, _, _ in SUBS:
        i, j = i - 1, j - 1
        drop = X[:, i] & X[:, j] & (rng.random(N) < e)
        coin = rng.random(N) < 0.5
        X[drop & coin, i] = False
        X[drop & ~coin, j] = False
    return X


def pair_table(X):
    N = X.shape[0]
    Xf = X.astype(np.float64)
    co = np.rint(Xf.T @ Xf)
    n = np.diag(co).copy()
    c = co[IU]
    exp = n[IU[0]] * n[IU[1]] / N
    with np.errstate(divide="ignore", invalid="ignore"):
        boost = np.where(exp > 0, c / exp, np.nan)
    return c, exp, boost, n


def judge(c, exp, boost):
    """帯ごとに、結びつきのない組の下2.5%の値と比べる"""
    b = np.digitize(exp, BINS) - 1  # -1 は0.3件未満
    lim = np.full(len(BINS) - 1, np.nan)
    rows = []
    for k in range(len(BINS) - 1):
        f = (b == k) & ~IS_SUB
        if f.sum() == 0:
            continue
        L = boost[f]
        lim[k] = np.quantile(L, 0.025)
        rows.append({"bin": BIN_LAB[k], "pairs": int(f.sum()), "share_boost_lt1": float((L < 1).mean()),
                     "share_boost_0": float((L == 0).mean()), "median_boost": float(np.median(L)),
                     "p2_5_boost": float(lim[k]), "p97_5_boost": float(np.quantile(L, 0.975))})
    det = []
    for s in SUB_IDX:
        k = b[s]
        det.append(bool(k >= 0 and k < len(lim) and boost[s] < lim[k]))
    return rows, np.array(det), b


def bottom20(c, exp, boost, rng, min_exp=5.0):
    ok = exp >= min_exp
    idx = np.where(ok)[0]
    tie = rng.random(len(idx))
    o = idx[np.lexsort((tie, boost[idx]))][:20]
    return int(IS_SUB[o].sum()), int(ok.sum()), int(IS_SUB[ok].sum())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    subrows, binrows, b20 = [], [], []
    for rep in range(REPS):
        X = baskets(rng, N_BASE)
        c, exp, boost, n = pair_table(X)
        rows, det, b = judge(c, exp, boost)
        for r in rows:
            binrows.append({"rep": rep, **r})
        for (i, j, na, nb), s, d in zip(SUBS, SUB_IDX, det):
            subrows.append({"rep": rep, "pair": f"{na}・{nb}", "A_baskets": int(n[i - 1]), "B_baskets": int(n[j - 1]),
                            "together": int(c[s]), "expected_if_unlinked": float(exp[s]), "boost": float(boost[s]),
                            "told_apart": d})
        k20, nok, nsub = bottom20(c, exp, boost, rng)
        unl = ~IS_SUB & (exp >= 0.3)
        b20.append({"rep": rep, "subs_in_bottom20_exp5": k20, "pairs_exp5": nok, "subs_exp5": nsub,
                    "pairs_boost0_all": int(np.sum(boost == 0)), "subs_boost0": int(np.sum(boost[SUB_IDX] == 0)),
                    "unlinked_boost_lt1_share": float((boost[unl] < 1).mean()),
                    "unlinked_boost_median": float(np.median(boost[unl])),
                    "pairs_boost_lt0_5_exp1": int(np.sum((boost < 0.5) & (exp >= 1))),
                    "subs_boost_lt0_5_exp1": int(np.sum((boost[SUB_IDX] < 0.5) & (exp[SUB_IDX] >= 1)))})
        if rep == 0:
            pd.DataFrame({"item": NAMES, "sales_rank": np.arange(1, K + 1), "baskets_with_item": n.astype(int)}).to_csv(
                DATA / "items.csv", index=False)
            pt = pd.DataFrame({"A": [NAMES[i] for i in IU[0]], "B": [NAMES[j] for j in IU[1]], "together": c.astype(int),
                               "expected_if_unlinked": np.round(exp, 4), "boost": np.round(boost, 4),
                               "is_substitute_pair": IS_SUB})
            pt.to_csv(DATA / "pairs_one_run.csv", index=False)
            # 図1のための1回目
            one = {"exp": exp.copy(), "boost": boost.copy(), "b": b.copy()}
            one_rows = rows
    sub = pd.DataFrame(subrows)
    sub.round(4).to_csv(RES / "substitute_pairs_reps50.csv", index=False)
    bins = pd.DataFrame(binrows)
    b20 = pd.DataFrame(b20)
    b20.round(4).to_csv(RES / "bottom_and_zero_reps50.csv", index=False)

    s_sum = sub.groupby("pair", sort=False).agg(A_baskets=("A_baskets", "mean"), B_baskets=("B_baskets", "mean"),
                                                together=("together", "mean"),
                                                expected_if_unlinked=("expected_if_unlinked", "mean"),
                                                boost_mean=("boost", "mean"),
                                                boost_p10=("boost", lambda x: np.nanquantile(x, 0.1)),
                                                boost_p90=("boost", lambda x: np.nanquantile(x, 0.9)),
                                                told_apart_rate=("told_apart", "mean")).reset_index()
    s_sum = s_sum.round(4)
    s_sum.to_csv(RES / "substitute_pairs_summary.csv", index=False)
    bsum = bins.groupby("bin", sort=False).mean(numeric_only=True).drop(columns="rep").reset_index().round(4)
    bsum.to_csv(RES / "unlinked_by_bin.csv", index=False)

    main_res = {
        "setting": {"items": K, "baskets": N_BASE, "reps": REPS, "exclusive_prob_e": E_BASE, "mean_extra_draws": LAM_BASE,
                    "substitute_pairs": len(SUBS)},
        "substitute_pairs": s_sum.to_dict(orient="records"),
        "told_apart_rate_mean_over_10": r_(s_sum.told_apart_rate.mean()),
        "unlinked_by_bin": bsum.to_dict(orient="records"),
        "reps50_mean": {k: r_(v) for k, v in b20.drop(columns="rep").mean().items()},
        "share_subs_among_boost_lt0_5_exp1": r_(b20.subs_boost_lt0_5_exp1.sum() / b20.pairs_boost_lt0_5_exp1.sum()),
        "unlinked_median_boost_exp5_grid_by_draws": None,
    }

    # ---- 確かめ：27通り ----
    g = []
    for N in (2000, 10000, 50000):
        for e in (0.5, 0.8, 0.95):
            for lam in (1.0, 3.0, 7.0):
                acc, k20s, boosts, ums = [], [], [], []
                for rep in range(REPS_GRID):
                    X = baskets(rng, N, e=e, lam=lam)
                    c, exp, boost, n = pair_table(X)
                    rows, det, b = judge(c, exp, boost)
                    acc.append(det.mean())
                    k20s.append(bottom20(c, exp, boost, rng)[0])
                    boosts.append(np.nanmean(boost[SUB_IDX]))
                    ums.append(np.nanmedian(boost[~IS_SUB & (exp >= 5)]))
                g.append({"baskets": N, "exclusive_prob_e": e, "mean_extra_draws": lam,
                          "told_apart_rate": r_(np.mean(acc)), "subs_in_bottom20_exp5": r_(np.mean(k20s)),
                          "sub_boost_mean": r_(np.mean(boosts)), "unlinked_boost_median_exp5": r_(np.mean(ums)),
                          "formula_boost_if_e": r_(1 - e)})
    g = pd.DataFrame(g)
    g.to_csv(RES / "grid27.csv", index=False)
    main_res["grid27"] = {"told_apart_rate_range": [r_(g.told_apart_rate.min()), r_(g.told_apart_rate.max())],
                          "subs_in_bottom20_range": [r_(g.subs_in_bottom20_exp5.min()), r_(g.subs_in_bottom20_exp5.max())],
                          "told_apart_by_baskets": {str(k): r_(v) for k, v in g.groupby("baskets").told_apart_rate.mean().items()},
                          "told_apart_by_e": {str(k): r_(v) for k, v in g.groupby("exclusive_prob_e").told_apart_rate.mean().items()},
                          "told_apart_by_draws": {str(k): r_(v) for k, v in g.groupby("mean_extra_draws").told_apart_rate.mean().items()}}
    main_res["unlinked_median_boost_exp5_grid_by_draws"] = {
        str(k): [r_(v.min()), r_(v.max())] for k, v in g.groupby("mean_extra_draws").unlinked_boost_median_exp5}

    # ---- 図1：見込みと持ち上げの度合い（1回目） ----
    exp1, boost1 = one["exp"], one["boost"]
    f = (exp1 >= 0.3) & ~IS_SUB
    rs = np.random.default_rng(0)
    pick = np.where(f)[0]
    pick = rs.choice(pick, min(4000, len(pick)), replace=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(exp1[pick], boost1[pick], s=5, color=GRAY, alpha=0.35, lw=0, label="結びつきのない組（1回目から4,000組）")
    for k, r in enumerate(one_rows):
        lo, hi = max(BINS[k], 0.3), min(BINS[k + 1], exp1.max() * 1.2)
        ax.plot([lo, hi], [r["p2_5_boost"]] * 2, color=BLUE, lw=2, label="帯ごとの下2.5%の値" if k == 0 else None)
    ax.scatter(exp1[SUB_IDX], boost1[SUB_IDX], s=40, color=ORANGE, zorder=3, label="どちらか1つを買う品の組（10組）")
    marks = "①②③④⑤⑥⑦⑧⑨⑩"
    named = sorted([(exp1[s], a, b_, s) for (i, j, a, b_), s in zip(SUBS, SUB_IDX) if exp1[s] >= 3])
    for k, (e, a, b_, s) in enumerate(named):
        ax.annotate(marks[k], (exp1[s], boost1[s]), xytext=(0, 6), textcoords="offset points", fontsize=8,
                    color=ORANGE, ha="center")
    ax.text(40, 3.1, "\n".join(f"{marks[k]} {a}・{b_}" for k, (e, a, b_, s) in enumerate(named)),
            fontsize=7.5, color=ORANGE, va="top", ha="left")
    few = [s for s in SUB_IDX if exp1[s] < 3]
    ax.text(0.17, 0.5, f"見込み3件未満の{len(few)}組\n（左下の点）", fontsize=7.5, color=ORANGE)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0, 4)
    ax.set_xlabel("結びつきがないときの見込み（件、対数の目盛り）")
    ax.set_ylabel("持ち上げの度合い")
    ax.set_title("どちらか1つを買う品の組と、結びつきのない組（1万かご・1回目）")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1435_scatter.png", SRC)

    # ---- 図2：見分けられた割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ss = s_sum.sort_values("expected_if_unlinked")
    bars = ax.barh(ss.pair + "（見込み" + ss.expected_if_unlinked.round(1).astype(str) + "件）", ss.told_apart_rate * 100,
                   color=BLUE)
    for bb, v in zip(bars, ss.told_apart_rate * 100):
        ax.text(v + 1, bb.get_y() + bb.get_height() / 2, f"{r_(v, 2)}%", va="center", fontsize=8.5)
    ax.set_xlim(0, 110)
    ax.set_xlabel("結びつきのない組の下2.5%より下に出た回の割合（%、50回）")
    ax.set_title("どちらか1つを買う品の組を、振れと見分けられた割合")
    save(fig, "a1435_told_apart.png", SRC)

    # ---- 図3：27通り ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, lam in zip(axes, (1.0, 3.0, 7.0)):
        for e, col in zip((0.5, 0.8, 0.95), (GREEN, BLUE, ORANGE)):
            s = g[(g.mean_extra_draws == lam) & (g.exclusive_prob_e == e)]
            ax.plot(s.baskets, s.told_apart_rate * 100, "o-", color=col, label=f"両方入ると外す確率 {e}")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([2000, 10000, 50000])
        ax.set_xticklabels(["2,000", "1万", "5万"])
        ax.set_ylim(0, 100)
        ax.set_xlabel("かごの数")
        ax.set_title(f"1かごで選ぶ回数 1＋平均{lam:g}", fontsize=10.5)
    axes[0].set_ylabel("見分けられた割合（%、10組の平均）")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("置き方を変えた27通り（各10回の平均）", fontsize=12, y=1.03)
    save(fig, "a1435_grid.png", SRC)

    with open(RES / "a1435_main.json", "w", encoding="utf-8") as fh:
        json.dump(main_res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
