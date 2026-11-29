"""1474 見つかった問題だけから「1人が問題に出会う確率」を見積もると、誰も出会わなかった問題が抜ける分だけ高く出て、「もう8割見つかった」はどれだけ言いすぎになるのか？（架空のデータ）

作成者が置いた架空の予約のアプリの画面（使いにくい所＝問題が40か所）。
・問題 j の「1人が出会う確率」p_j は、平均31%・標準偏差0.15のベータ分布（0〜1の形の決まった分布）から引く（基本）
・5人に使ってもらい、問題ごとに出会った人数 k_j（0〜5人）を数える。1人でも出会えば「見つかった」
・人の違いは「1人ずつの出会いやすさの揺れ」として対数オッズに足す（基本は揺れなし。確かめで散らばり1.0）。平均の出会う確率は変えない
見積もり：
 ① そのまま：見つかった問題だけで k_j÷5 を平均し、それを「1人が出会う確率」として 1−(1−p)^5 を「見つかった割合」と言う
 ② 0人の分を見込んで直す：どの問題も同じ確率と置き、「1人以上が出会った問題の k÷5 の平均＝p÷(1−(1−p)^5)」を解いた p で同じ式に入れる
本当の値：その回に40か所のうち本当に見つかった割合（作成者は40か所すべてを知っている）
くり返し：20,000回。確かめは 平均の出会う確率（10・20・31%）×問題ごとの標準偏差（0・0.1・0.2）×人数（5・10人）×人の揺れ（0・1.0）の36通り、各10,000回。
seed 1474
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1474
SRC = "架空の予約のアプリの画面の問題（作成者が置いた出会う確率からの乱数、seed 1474）"
NPROB = 40
TESTS = 20000
GTESTS = 10000
BASE = {"m": 0.31, "sd": 0.15, "n": 5, "s": 0.0}
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()


def r(x, d=2):
    return round(float(x), d) + 0.0


def expit(x):
    return 1 / (1 + np.exp(-x))


def beta_ab(m, sd):
    k = m * (1 - m) / sd ** 2 - 1
    return m * k, (1 - m) * k


def center_for(p, s):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    if s == 0:
        return np.log(p / (1 - p))
    cs = np.linspace(-25, 25, 4001)
    mean = (expit(cs[:, None] + s * GH_X[None, :]) * GH_W).sum(axis=1)
    lm = np.log(mean / (1 - mean))
    return np.interp(np.log(p / (1 - p)), lm, cs)


# ②の直し：mean(k/n | k>=1) = p / (1-(1-p)^n) を p について解く表
def corrected_p(mbar, n):
    pg = np.linspace(1e-6, 1, 200001)
    g = pg / (1 - (1 - pg) ** n)          # 1/n から 1 まで増える
    return np.interp(mbar, g, pg)


def simulate(rng, m, sd, n, s, tests):
    if sd == 0:
        p = np.full((tests, NPROB), m)
    else:
        a, b = beta_ab(m, sd)
        p = rng.beta(a, b, (tests, NPROB))
    if s == 0:
        k = rng.binomial(n, p)
    else:
        c = center_for(p.ravel(), s).reshape(p.shape)
        z = rng.normal(0, 1, (tests, n))
        k = (rng.random((tests, n, NPROB)) < expit(c[:, None, :] + s * z[:, :, None])).sum(axis=1)
    fnd = k >= 1
    nf = fnd.sum(axis=1)
    truth = nf / NPROB
    with np.errstate(invalid="ignore"):
        mbar = np.where(nf > 0, (k / n * fnd).sum(axis=1) / np.maximum(nf, 1), np.nan)
    p1 = mbar
    p2 = corrected_p(np.where(np.isnan(mbar), 1 / n, mbar), n)
    p2 = np.where(np.isnan(mbar), np.nan, p2)
    c1 = 1 - (1 - p1) ** n
    c2 = 1 - (1 - p2) ** n
    return {"p": p, "k": k, "fnd": fnd, "truth": truth, "p1": p1, "p2": p2, "c1": c1, "c2": c2,
            "true_mean_p": p.mean(axis=1)}


def summarize(o):
    t, c1, c2 = o["truth"], o["c1"], o["c2"]
    ok = ~np.isnan(c1)
    t, c1, c2 = t[ok], c1[ok], c2[ok]
    return {"true_mean_meet_prob_pct": r(o["true_mean_p"].mean() * 100), "est_meet_prob_plain_pct": r(np.nanmean(o["p1"]) * 100),
            "est_meet_prob_corrected_pct": r(np.nanmean(o["p2"]) * 100),
            "true_found_share_pct": r(t.mean() * 100), "claimed_plain_pct": r(c1.mean() * 100), "claimed_corrected_pct": r(c2.mean() * 100),
            "overclaim_plain_pt": r((c1 - t).mean() * 100), "overclaim_corrected_pt": r((c2 - t).mean() * 100),
            "share_claim80_true_below80_plain": r(((c1 >= 0.8) & (t < 0.8)).mean() * 100),
            "share_claim80_true_below80_corrected": r(((c2 >= 0.8) & (t < 0.8)).mean() * 100),
            "share_claim_above_truth_plain": r((c1 > t).mean() * 100)}


def main():
    rng = np.random.default_rng(SEED)
    o = simulate(rng, BASE["m"], BASE["sd"], BASE["n"], BASE["s"], TESTS)
    base = summarize(o)
    # 同じ確率（ばらつきなし）：①の上ぶれは式どおり
    o0 = simulate(rng, BASE["m"], 0.0, BASE["n"], 0.0, TESTS)
    same = summarize(o0)
    m = BASE["m"]
    formula_p1 = m / (1 - (1 - m) ** 5)
    # 見つかった問題と見つからなかった問題の、本当の出会う確率
    pf, ff = o["p"].ravel(), o["fnd"].ravel()
    split = {"found_mean_meet_prob_pct": r(pf[ff].mean() * 100), "unfound_mean_meet_prob_pct": r(pf[~ff].mean() * 100),
             "unfound_share_pct": r((~ff).mean() * 100)}
    # 出会った人数ごとの内訳（見つかった問題の k の分布）
    kk = o["k"].ravel()[ff]
    kdist = pd.DataFrame({"users_met": np.arange(1, 6), "share_of_found_problems_pct": [r((kk == j).mean() * 100) for j in range(1, 6)]})
    kdist.to_csv(RES / "found_problems_by_users_met.csv", index=False)

    grid = []
    for mm in [0.10, 0.20, 0.31]:
        for sd in [0.0, 0.1, 0.2]:
            for n in [5, 10]:
                for s in [0.0, 1.0]:
                    g = summarize(simulate(rng, mm, sd, n, s, GTESTS))
                    grid.append({"mean_meet_prob_pct": int(mm * 100), "problem_sd": sd, "users": n, "person_spread": s, **g})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    pd.DataFrame({"problem": np.tile(np.arange(1, NPROB + 1), 25), "test": np.repeat(np.arange(1, 26), NPROB),
                  "true_meet_prob": np.round(o["p"][:25].ravel(), 4), "users_met_of_5": o["k"][:25].ravel()}).to_csv(DATA / "problems_first25tests.csv", index=False)

    sd_rows = grid[(grid.problem_sd > 0)]
    res = {"setup": {"problems": NPROB, **{k: v for k, v in BASE.items()}, "tests": TESTS, "grid_tests": GTESTS},
           "base": base, "same_prob": same, "same_prob_formula_plain_meet_prob_pct": r(formula_p1 * 100),
           "same_prob_formula_claim_plain_pct": r((1 - (1 - formula_p1) ** 5) * 100),
           "same_prob_formula_true_found_pct": r((1 - (1 - m) ** 5) * 100), "base_split": split,
           "grid_range": {"overclaim_plain_pt": [r(grid.overclaim_plain_pt.min()), r(grid.overclaim_plain_pt.max())],
                          "overclaim_corrected_pt": [r(grid.overclaim_corrected_pt.min()), r(grid.overclaim_corrected_pt.max())],
                          "overclaim_plain_pt_with_spread": [r(sd_rows.overclaim_plain_pt.min()), r(sd_rows.overclaim_plain_pt.max())],
                          "overclaim_corrected_pt_with_spread": [r(sd_rows.overclaim_corrected_pt.min()), r(sd_rows.overclaim_corrected_pt.max())],
                          "overclaim_corrected_pt_no_spread": [r(grid[grid.problem_sd == 0].overclaim_corrected_pt.min()), r(grid[grid.problem_sd == 0].overclaim_corrected_pt.max())],
                          "overclaim_plain_pt_no_spread": [r(grid[grid.problem_sd == 0].overclaim_plain_pt.min()), r(grid[grid.problem_sd == 0].overclaim_plain_pt.max())],
                          "configs_plain_above_truth": int((grid.overclaim_plain_pt > 0).sum()), "configs": int(len(grid)),
                          "configs_with_spread_corrected_above_truth": int((sd_rows.overclaim_corrected_pt > 0).sum()),
                          "configs_with_spread": int(len(sd_rows))}}
    with open(RES / "a1474_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：本当に見つかった割合と、言った割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = ["本当に見つかった割合\n（40か所のうち）", "①見つかった問題だけで\n見積もって言った割合", "②0人の分を見込んで\n直して言った割合"]
    for j, (d, ttl) in enumerate([(same, "どの問題も31%"), (base, "問題ごとにばらつく（平均31%）")]):
        vals = [d["true_found_share_pct"], d["claimed_plain_pct"], d["claimed_corrected_pct"]]
        x = np.arange(3) + (j - 0.5) * 0.38
        ax.bar(x, vals, 0.36, color=[LIGHT, BLUE][j], label=ttl)
        for xi, v in zip(x, vals):
            ax.text(xi, v - 6, f"{v:.2f}%", ha="center", fontsize=8.5, color=INK if j == 0 else "white")
    ax.axhline(80, color=INK, lw=0.8, ls="--", zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9.5); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("5人のテストでの見つかった割合（%、20,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("見つかった問題だけで見積もると、見つかった割合を高く言う", fontsize=12)
    save(fig, "a1474_claim.png", "出典：" + SRC + "。各20,000回")

    # 図2：見つかった問題と見つからなかった問題の、本当の出会う確率
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.linspace(0, 1, 41)
    ax.hist(pf[ff] * 100, bins=bins * 100, color=BLUE, alpha=0.75, label=f"見つかった問題（平均{split['found_mean_meet_prob_pct']:.2f}%）", weights=np.full(ff.sum(), 100 / len(pf)))
    ax.hist(pf[~ff] * 100, bins=bins * 100, color=ORANGE, alpha=0.75, label=f"誰も出会わなかった問題（平均{split['unfound_mean_meet_prob_pct']:.2f}%）", weights=np.full((~ff).sum(), 100 / len(pf)))
    ax.set_xlabel("その問題に1人が出会う本当の確率（%、作成者が置いた値）"); ax.set_ylabel("問題の割合（%）"); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("見積もりから抜けるのは、出会う確率の低い問題", fontsize=12)
    save(fig, "a1474_hidden.png", "出典：" + SRC + "。平均31%・標準偏差0.15、5人、20,000回×40か所")

    # 図3：36通りの言いすぎ
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    sub = grid[grid.person_spread == 0].reset_index(drop=True)
    xx = np.arange(len(sub))
    ax.bar(xx - 0.2, sub.overclaim_plain_pt, 0.4, color=BLUE, label="①そのまま")
    ax.bar(xx + 0.2, sub.overclaim_corrected_pt, 0.4, color=ORANGE, label="②0人の分を見込んで直す")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"{a}%\n{b}\n{c}人" for a, b, c in zip(sub.mean_meet_prob_pct, sub.problem_sd, sub.users)], fontsize=7)
    ax.set_xlabel("平均の出会う確率・問題ごとの標準偏差・人数（人の揺れなしの18通り）")
    ax.set_ylabel("言った割合 − 本当の割合（ポイント）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("ばらつき0では②で消えるが、ばらつくと②でも高く言う", fontsize=12)
    save(fig, "a1474_grid.png", "出典：" + SRC + "。各10,000回", y=-0.06)


if __name__ == "__main__":
    main()
