"""1477 5人のうち1人だけが出会った問題を「たまたま」として外すと、本当は使う人の3割以上が出会う問題を何割外すことになるのか？（架空のデータ）

作成者が置いた架空の予約のアプリの画面の問題（使いにくい所）60個。
  - 問題ごとの「1人が出会う確率」の元の値 p0：0〜1の山の形の乱数（基本は平均0.25。少ない人の問題が多い置き方は平均約0.17、
    多くの人の問題が多い置き方は平均0.375）
  - 問題ごとの「出会うと先へ進めなくなる割合」b：0.05〜0.6の一様な乱数
  - 1人ずつの出会いやすさの揺れ τ（基本0.5）：参加する人ごとに1つの乱数 u を引き、その人が問題に出会う確率を、
    p0 の対数オッズに u を足した値にする（同じ人はどの問題にも出会いやすい・出会いにくい）
  - 問題の「本当の出会う割合」p：使う人全体で出会う人の割合（u を数値積分でならした値）。「3割以上」は p≥0.3
決まり：5人のテストで、問題ごとに出会った人の数 k を数え、①k≥1 を残す、②「1人だけ」を外して k≥2 を残す、③k≥3 を残す
数えるもの：p≥0.3 の問題のうち、②で外れる（k=1）割合、見つからない（k=0）割合、残る割合。外した問題のうち p≥0.3 の割合
式：揺れがないとき、ちょうど1人になる確率は n×p×(1−p)^(n−1)（式どおり）
確かめ：p の置き方3通り × 揺れ τ（0・0.5・1.0）× 人数（5・8・10人）の27通り（各2,000回）。seed 1477
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1477
SRC = "出典：架空の予約のアプリの画面の問題（作成者が置いた出会う確率・1人ずつの揺れからの乱数、seed 1477）"
N_PROB = 60
REPS, GRID_REPS = 4000, 2000
MIXES = {"few": ("少ない人の問題が多い", 0.8, 4.0), "base": ("基本", 1.0, 3.0), "many": ("多くの人の問題が多い", 1.5, 2.5)}
TH = 0.3
GH = np.polynomial.hermite_e.hermegauss(41)


def r(v, d=4):
    return round(float(v), d) + 0.0


def expit(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


def pop_share(p0, tau):
    if tau == 0:
        return p0
    x, w = GH
    w = w / w.sum()
    return (expit(logit(p0)[:, None] + tau * x[None, :]) * w[None, :]).sum(1)


def run(rng, mix, tau, n, reps, keep_rows=False):
    _, a, b = MIXES[mix]
    p0 = np.clip(rng.beta(a, b, (reps, N_PROB)), 0.002, 0.98)
    bl = rng.uniform(0.05, 0.6, (reps, N_PROB))
    p = pop_share(p0.ravel(), tau).reshape(p0.shape)
    u = tau * rng.standard_normal((reps, 1, n))
    pr = expit(logit(p0)[:, :, None] + u)
    met = rng.random((reps, N_PROB, n)) < pr
    k = met.sum(2)
    return p, bl, k


def summary(p, bl, k):
    hi = p >= TH
    found = k >= 1
    one = k == 1
    kept = k >= 2
    out = dict(n_hi_per_test=r(hi.sum(1).mean(), 2),
               hi_not_found_pct=r(100 * (~found[hi]).mean(), 2),
               hi_dropped_pct=r(100 * one[hi].mean(), 2),
               hi_kept_pct=r(100 * kept[hi].mean(), 2),
               hi_not_kept_pct=r(100 * (~kept[hi]).mean(), 2),
               hi_dropped_among_found_pct=r(100 * one[hi & found].mean(), 2),
               dropped_per_test=r(one.sum(1).mean(), 2),
               found_per_test=r(found.sum(1).mean(), 2),
               dropped_share_of_found_pct=r(100 * one.sum() / found.sum(), 2),
               dropped_that_are_hi_pct=r(100 * hi[one].mean(), 2),
               weight_dropped_share_of_found_pct=r(100 * (p * bl)[one].sum() / (p * bl)[found].sum(), 2),
               k3_hi_dropped_pct=r(100 * ((k >= 1) & (k <= 2))[hi].mean(), 2))
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_problems": N_PROB, "threshold": TH,
           "mixes": {k: dict(label=v[0], mean_p0=r(v[1] / (v[1] + v[2]))) for k, v in MIXES.items()}}

    # 式どおり：揺れなしでちょうど1人になる確率
    frows = []
    for n in [5, 8, 10]:
        for pp in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            frows.append(dict(n=n, p=pp, none_pct=r(100 * (1 - pp) ** n, 2),
                              exactly_one_pct=r(100 * n * pp * (1 - pp) ** (n - 1), 2),
                              two_or_more_pct=r(100 * (1 - (1 - pp) ** n - n * pp * (1 - pp) ** (n - 1)), 2)))
    formula = pd.DataFrame(frows)
    formula.to_csv(RES / "formula_exactly_one.csv", index=False)
    res["formula_n5"] = {str(x["p"]): x for x in frows if x["n"] == 5}
    res["formula_n5_peak_p"] = 0.2

    # 基本：揺れ0と0.5、5人
    base = {}
    for tau in [0.0, 0.5]:
        p, bl, k = run(rng, "base", tau, 5, REPS)
        base[str(tau)] = summary(p, bl, k)
        if tau == 0.5:
            # 本当の出会う割合の帯ごと
            bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
            labs = ["0〜10%", "10〜20%", "20〜30%", "30〜40%", "40〜50%", "50%以上"]
            idx = np.digitize(p, bins[1:-1])
            brow = []
            for i, lb in enumerate(labs):
                m = idx == i
                pm = p[m].mean()
                brow.append(dict(band=lb, problems_per_test=r(m.sum() / REPS, 2), mean_p=r(pm), mean_p_pct=r(100 * pm, 2),
                                 none_pct=r(100 * (k[m] == 0).mean(), 2), exactly_one_pct=r(100 * (k[m] == 1).mean(), 2),
                                 two_or_more_pct=r(100 * (k[m] >= 2).mean(), 2),
                                 exactly_one_formula_no_sway_pct=r(100 * np.mean(5 * p[m] * (1 - p[m]) ** 4), 2)))
            band = pd.DataFrame(brow)
            band.to_csv(RES / "by_band_base.csv", index=False)
            res["by_band_base"] = brow
            res["by_band_max_abs_diff_vs_formula_pt"] = r(np.max(np.abs(band.exactly_one_pct - band.exactly_one_formula_no_sway_pct)), 2)
            pd.DataFrame(dict(problem_id=np.arange(1, N_PROB + 1), true_share=np.round(p[0], 4),
                              block_share=np.round(bl[0], 4), met_people_of5=k[0])).to_csv(
                DATA / "problems_test1.csv", index=False)
            kp = pd.DataFrame(np.c_[np.repeat(np.arange(1, 201), N_PROB), np.tile(np.arange(1, N_PROB + 1), 200),
                                    np.round(p[:200].ravel(), 4), k[:200].ravel()],
                              columns=["test_id", "problem_id", "true_share", "met_people_of5"])
            kp[["test_id", "problem_id", "met_people_of5"]] = kp[["test_id", "problem_id", "met_people_of5"]].astype(int)
            kp.to_csv(DATA / "tests_first200.csv", index=False)
    res["base_n5"] = base

    # 人数ごと（基本・揺れ0.5）
    nrows = []
    for n in [5, 8, 10, 15]:
        s = base["0.5"] if n == 5 else summary(*run(rng, "base", 0.5, n, REPS))
        nrows.append(dict(n=n, **s))
    by_n = pd.DataFrame(nrows)
    by_n.to_csv(RES / "by_people.csv", index=False)
    res["by_people"] = nrows

    # 27通り
    grows = []
    for mix in MIXES:
        for tau in [0.0, 0.5, 1.0]:
            for n in [5, 8, 10]:
                s = summary(*run(rng, mix, tau, n, GRID_REPS))
                grows.append(dict(mix=mix, tau=tau, n=n, hi_dropped_pct=s["hi_dropped_pct"],
                                  hi_not_found_pct=s["hi_not_found_pct"], hi_kept_pct=s["hi_kept_pct"],
                                  dropped_that_are_hi_pct=s["dropped_that_are_hi_pct"],
                                  dropped_share_of_found_pct=s["dropped_share_of_found_pct"]))
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid27.csv", index=False)
    g5 = grid[grid.n == 5]
    res["grid27"] = dict(n5_hi_dropped_min=r(g5.hi_dropped_pct.min(), 2), n5_hi_dropped_max=r(g5.hi_dropped_pct.max(), 2),
                         n5_dropped_hi_min=r(g5.dropped_that_are_hi_pct.min(), 2),
                         n5_dropped_hi_max=r(g5.dropped_that_are_hi_pct.max(), 2),
                         n10_hi_dropped_min=r(grid[grid.n == 10].hi_dropped_pct.min(), 2),
                         n10_hi_dropped_max=r(grid[grid.n == 10].hi_dropped_pct.max(), 2),
                         tau1_n5_hi_not_found_min=r(g5[g5.tau == 1.0].hi_not_found_pct.min(), 2),
                         tau1_n5_hi_not_found_max=r(g5[g5.tau == 1.0].hi_not_found_pct.max(), 2),
                         tau0_n5_hi_not_found_min=r(g5[g5.tau == 0.0].hi_not_found_pct.min(), 2),
                         tau0_n5_hi_not_found_max=r(g5[g5.tau == 0.0].hi_not_found_pct.max(), 2))

    eff = [g5[g5.mix == mx].hi_dropped_pct.max() - g5[g5.mix == mx].hi_dropped_pct.min() for mx in MIXES]
    res["grid27"]["n5_tau_effect_max_pt"] = r(max(eff), 2)
    with open(RES / "a1477_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：式どおりの曲線と、揺れ0.5の帯ごと
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    pg = np.linspace(0, 0.8, 161)
    ax.plot(pg * 100, 100 * (1 - pg) ** 5, color=GRAY, lw=2, label="だれも出会わない（式）")
    ax.plot(pg * 100, 100 * 5 * pg * (1 - pg) ** 4, color=ORANGE, lw=2.5, label="ちょうど1人（式）")
    ax.plot(pg * 100, 100 * (1 - (1 - pg) ** 5 - 5 * pg * (1 - pg) ** 4), color=BLUE, lw=2, label="2人以上（式）")
    ax.scatter(band.mean_p * 100, band.exactly_one_pct, color=ORANGE, edgecolor=INK, zorder=4, s=36,
               label="ちょうど1人（揺れ0.5の乱数）")
    ax.axvline(30, color=INK, lw=1, ls="--")
    ax.text(31, 92, "3割", fontsize=9)
    ax.set_xlim(0, 80); ax.set_ylim(0, 100)
    ax.set_xlabel("問題に出会う人の本当の割合（%）"); ax.set_ylabel("5人のテストでの確率（%）")
    ax.set_title("5人のうち何人が出会うか（揺れなしは式どおり）")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    save(fig, "a1477_formula.png", SRC, y=-0.03)

    # 図2：3割以上の問題の行き先（人数ごと）
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    y = np.arange(len(by_n))
    l1, l2, l3 = by_n.hi_not_found_pct.values, by_n.hi_dropped_pct.values, by_n.hi_kept_pct.values
    ax.barh(y, l1, color=GRAY, label="だれも出会わない")
    ax.barh(y, l2, left=l1, color=ORANGE, label="1人だけ（外す）")
    ax.barh(y, l3, left=l1 + l2, color=BLUE, label="2人以上（残る）")
    for i in range(len(by_n)):
        ax.text(l1[i] + l2[i] + 1, i, f"1人だけ {l2[i]:.2f}%", ha="left", va="center", fontsize=9, color="white")
    ax.set_yticks(y); ax.set_yticklabels([f"{n}人" for n in by_n.n]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("本当は3割以上が出会う問題のうちの割合（%）")
    ax.set_title("本当は3割以上が出会う問題の行き先（基本・揺れ0.5）")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "a1477_people.png", SRC, y=-0.22)

    # 図3：27通り（5人）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    cmap = {0.0: LIGHT, 0.5: BLUE, 1.0: INK}
    w = 0.26
    top = 0
    for j, tau in enumerate([0.0, 0.5, 1.0]):
        vals = [g5[(g5.mix == mix) & (g5.tau == tau)].hi_dropped_pct.iloc[0] for mix in MIXES]
        xs = np.arange(3) + (j - 1) * w
        ax.bar(xs, vals, width=w, color=cmap[tau], label=f"1人ずつの揺れ {tau}")
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.5, f"{v:.2f}", ha="center", fontsize=8)
        top = max(top, max(vals))
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([v[0] for v in MIXES.values()])
    ax.set_ylim(0, top * 1.25); ax.set_ylabel("「1人だけ」で外れる割合（%）")
    ax.set_title("本当は3割以上の問題のうち「1人だけ」で外れる割合（5人）")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    save(fig, "a1477_grid.png", SRC, y=-0.03)


if __name__ == "__main__":
    main()
