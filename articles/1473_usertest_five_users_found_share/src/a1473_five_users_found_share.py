"""1473 1人が出会う確率が31%の問題は、5人に使ってもらうと何割の確率で見つかり、「5人で8割」は人数と確率のどんな組で成り立つのか？（架空のデータ）

作成者が置いた架空の社内の申請の画面（使いにくい所＝問題が30か所）。
・問題 j に「1人が出会う確率」p_j を置く。基本は30か所すべて31%
・5人に使ってもらい、1人でも出会えばその問題は「見つかった」とする
・1つの問題が n 人で見つかる確率は、式で 1−(1−p)^n（人どうしは別々に出会う）
・人の違いは「1人ずつの出会いやすさの揺れ」として、出会う確率の対数オッズに人ごとの揺れ（散らばり σ）を足す。
  揺れを足しても、使う人全体で平均した出会う確率が p_j のままになるよう、問題ごとに中心をずらす（人の属性では分けない）
・問題ごとに出会う確率がばらつく置き方は、平均31%・標準偏差0.1〜0.25のベータ分布（形の決まった0〜1の分布）
くり返し：1回のテスト（5人）を20,000回。確かめの27通りは各10,000回。
seed 1473
"""
import json
from math import log, ceil, lgamma, exp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1473
SRC = "架空の申請の画面の問題（作成者が置いた出会う確率からの式と乱数、seed 1473）"
NPROB = 30
TESTS = 20000
GTESTS = 10000
P0 = 0.31
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()


def r(x, d=2):
    return round(float(x), d) + 0.0


def found(p, n):
    return 1 - (1 - p) ** n


def min_p_for(n, target=0.8):
    return 1 - (1 - target) ** (1 / n)


def n_needed(p, target=0.8):
    return int(ceil(log(1 - target) / log(1 - p) - 1e-12))


def beta_ab(m, sd):
    k = m * (1 - m) / sd ** 2 - 1
    return m * k, (1 - m) * k


def beta_found(m, sd, n):
    """問題ごとに出会う確率がベータ分布でばらつくときの、見つかる割合の平均（式）"""
    if sd == 0:
        return found(m, n)
    a, b = beta_ab(m, sd)
    return 1 - exp(lgamma(b + n) + lgamma(a + b) - lgamma(b) - lgamma(a + b + n))


def expit(x):
    return 1 / (1 + np.exp(-x))


def center_for(p, s):
    """人ごとの揺れ s を足しても、使う人全体の平均が p になる中心（対数オッズ）。表を作って内挿する"""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    if s == 0:
        return np.log(p / (1 - p))
    cs = np.linspace(-25, 25, 4001)
    mean = (expit(cs[:, None] + s * GH_X[None, :]) * GH_W).sum(axis=1)
    lm = np.log(mean / (1 - mean))
    return np.interp(np.log(p / (1 - p)), lm, cs)


def simulate(rng, m, sd, s, n=5, tests=TESTS):
    """1回のテストごとに、30か所のうち見つかった割合"""
    if sd == 0:
        p = np.full((tests, NPROB), m)
    else:
        a, b = beta_ab(m, sd)
        p = rng.beta(a, b, (tests, NPROB))
    c = center_for(p.ravel(), s).reshape(p.shape)
    z = rng.normal(0, 1, (tests, n))
    pij = expit(c[:, None, :] + s * z[:, :, None])           # テスト×人×問題
    met = rng.random(pij.shape) < pij
    fnd = met.any(axis=1)
    return fnd.mean(axis=1), p, fnd


def main():
    rng = np.random.default_rng(SEED)
    # 式：人数×出会う確率
    ps = [0.05, 0.10, 0.15, 0.20, 0.25, 0.31, 0.40, 0.50]
    rows = []
    for p in ps:
        for n in range(1, 16):
            rows.append({"meet_prob_pct": r(p * 100, 0), "users": n, "found_prob_pct": r(found(p, n) * 100, 2),
                         "sum_n_times_p_pct": r(n * p * 100, 1)})
    ftab = pd.DataFrame(rows)
    ftab.to_csv(RES / "formula_found_by_users.csv", index=False)
    need = pd.DataFrame({"meet_prob_pct": [r(p * 100, 0) for p in ps], "users_needed_for_80pct": [n_needed(p) for p in ps],
                         "found_prob_at_5_users_pct": [r(found(p, 5) * 100, 2) for p in ps]})
    need.to_csv(RES / "users_needed_80pct.csv", index=False)
    minp = pd.DataFrame({"users": list(range(1, 16)), "min_meet_prob_for_80pct": [r(min_p_for(n) * 100, 2) for n in range(1, 16)]})
    minp.to_csv(RES / "min_meet_prob_for_80pct.csv", index=False)

    # 基本：30か所すべて31%、人の揺れなし
    share0, _, fnd0 = simulate(rng, P0, 0, 0)
    # 人の揺れあり（σ=1.0）
    share_s, _, _ = simulate(rng, P0, 0, 1.0)
    # 問題ごとのばらつきあり（sd 0.15）
    share_d, pd_, fnd_d = simulate(rng, P0, 0.15, 0)
    k80 = int(ceil(0.8 * NPROB))

    def summ(x):
        return {"mean_found_share_pct": r(x.mean() * 100, 2), "p5_pct": r(np.percentile(x, 5) * 100, 2),
                "p95_pct": r(np.percentile(x, 95) * 100, 2), "share_tests_found_80pct_or_more": r((x >= k80 / NPROB - 1e-9).mean() * 100, 2)}

    # 問題ごとのばらつき：出会う確率の区切りごとの見つかった割合
    pf, ff = pd_.ravel(), fnd_d.ravel()
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
    band = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mk = (pf >= lo) & (pf < hi)
        band.append({"meet_prob_from_pct": int(lo * 100), "meet_prob_to_pct": int(hi * 100), "share_of_problems_pct": r(mk.mean() * 100, 2),
                     "found_share_pct": r(ff[mk].mean() * 100, 2)})
    band = pd.DataFrame(band)
    band.to_csv(RES / "spread_by_meet_prob_band.csv", index=False)

    # 問題ごとのばらつきの大きさ（式）
    sp = []
    for sd in [0, 0.1, 0.15, 0.2, 0.25]:
        fs = [beta_found(P0, sd, n) for n in range(1, 41)]
        nn = next(i + 1 for i, v in enumerate(fs) if v >= 0.8 - 1e-12)
        sp.append({"problem_sd": sd, "found_share_5_users_pct": r(fs[4] * 100, 2), "users_needed_for_80pct": nn})
    sp = pd.DataFrame(sp)
    sp.to_csv(RES / "problem_spread_formula.csv", index=False)

    # 確かめ：27通り
    grid = []
    for m in [0.20, 0.31, 0.40]:
        for sd in [0, 0.1, 0.2]:
            for s in [0, 0.5, 1.0]:
                x, _, _ = simulate(rng, m, sd, s, tests=GTESTS)
                fs = [beta_found(m, sd, n) for n in range(1, 61)]
                nn = next(i + 1 for i, v in enumerate(fs) if v >= 0.8 - 1e-12)
                grid.append({"mean_meet_prob_pct": int(m * 100), "problem_sd": sd, "person_spread": s,
                             "mean_found_share_pct": r(x.mean() * 100, 2), "formula_found_share_pct": r(beta_found(m, sd, 5) * 100, 2),
                             "p5_pct": r(np.percentile(x, 5) * 100, 2), "p95_pct": r(np.percentile(x, 95) * 100, 2),
                             "share_tests_found_80pct_or_more": r((x >= k80 / NPROB - 1e-9).mean() * 100, 2),
                             "users_needed_for_80pct_mean": nn})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    pd.DataFrame({"test": np.arange(1, 1001), "found_of_30_same_prob": np.round(share0[:1000] * NPROB).astype(int),
                  "found_of_30_person_spread": np.round(share_s[:1000] * NPROB).astype(int),
                  "found_of_30_problem_spread": np.round(share_d[:1000] * NPROB).astype(int)}).to_csv(DATA / "tests_first1000.csv", index=False)

    res = {"setup": {"problems": NPROB, "meet_prob_pct": P0 * 100, "users": 5, "tests": TESTS, "grid_tests": GTESTS},
           "formula": {"found_prob_5_users_pct": r(found(P0, 5) * 100, 2), "sum_5_times_p_pct": r(5 * P0 * 100, 1),
                       "users_needed_80pct_at_31pct": n_needed(P0), "min_meet_prob_80pct_at_5_users_pct": r(min_p_for(5) * 100, 2),
                       "found_prob_4_users_pct": r(found(P0, 4) * 100, 2)},
           "base_same_prob": summ(share0), "person_spread_1": summ(share_s), "problem_spread_015": summ(share_d),
           "problem_spread_015_formula_pct": r(beta_found(P0, 0.15, 5) * 100, 2),
           "grid_range": {"mean_found_share_pct": [r(grid.mean_found_share_pct.min()), r(grid.mean_found_share_pct.max())],
                          "share_tests_found_80pct_or_more": [r(grid.share_tests_found_80pct_or_more.min()), r(grid.share_tests_found_80pct_or_more.max())],
                          "users_needed_for_80pct_mean": [int(grid.users_needed_for_80pct_mean.min()), int(grid.users_needed_for_80pct_mean.max())],
                          "max_abs_gap_sim_vs_formula": r((grid.mean_found_share_pct - grid.formula_found_share_pct).abs().max())}}
    with open(RES / "a1473_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：人数と見つかる確率（式）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ns = np.arange(1, 16)
    for p, c in zip([0.10, 0.20, 0.31, 0.50], [GRAY, LIGHT, ORANGE, BLUE]):
        ax.plot(ns, found(p, ns) * 100, "o-", ms=4, color=c, lw=2 if p == P0 else 1.4, label=f"1人が出会う確率 {int(p*100)}%")
    ax.axhline(80, color=INK, lw=0.8, ls="--"); ax.text(1, 82, "8割", va="bottom", fontsize=9)
    ax.annotate(f"5人で{found(P0,5)*100:.2f}%", (5, found(P0, 5) * 100), (6.3, 62), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xticks(ns); ax.set_xlabel("参加する人数"); ax.set_ylim(0, 102); ax.set_ylabel("その問題が見つかる確率（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("1つの問題が見つかる確率は 1−(1−出会う確率)^人数（式どおり）", fontsize=11.5)
    save(fig, "a1473_curve.png", "出典：" + SRC + "。式の値")

    # 図2：8割に要る最低の出会う確率
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    vals = minp.min_meet_prob_for_80pct.values
    cols = [ORANGE if n == 5 else BLUE for n in ns]
    ax.bar(ns, vals, color=cols)
    for n, v in zip(ns, vals):
        ax.text(n, v + 1.2, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(ns); ax.set_xlabel("参加する人数（棒の値：8割の確率で見つかるのに要る、1人が出会う確率）"); ax.set_ylim(0, 90)
    ax.set_ylabel("要る出会う確率（%）")
    ax.set_title(f"「5人で8割」は、1人が出会う確率{min_p_for(5)*100:.2f}%以上の問題で成り立つ（式どおり）", fontsize=11)
    save(fig, "a1473_minprob.png", "出典：" + SRC + "。式の値")

    # 図3：1回のテストで30か所のうち見つかった数
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    edges = np.arange(-0.5, NPROB + 1.5, 1)
    for x, c, lab in [(share0, BLUE, "30か所すべて31%"), (share_s, GREEN, "人ごとの揺れあり（平均は31%のまま）"),
                      (share_d, ORANGE, "問題ごとにばらつく（平均31%・標準偏差0.15）")]:
        h, _ = np.histogram(np.round(x * NPROB), bins=edges)
        ax.step(np.arange(0, NPROB + 1), h / len(x) * 100, where="mid", color=c, lw=1.6, label=lab)
    ax.axvline(k80 - 0.5, color=INK, lw=0.8, ls="--"); ax.text(k80 - 0.7, 21.5, "24か所（8割）以上 →", fontsize=8.5, ha="right")
    ax.set_xlabel("5人のテスト1回で見つかった問題の数（30か所のうち）"); ax.set_ylabel("テストの割合（%）"); ax.set_ylim(0, 23); ax.set_xlim(9.5, 30.8); ax.set_xticks(range(10, 31, 2))
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("平均が8割を超えても、1回のテストで8割に届かない回がある", fontsize=11.5)
    save(fig, "a1473_tests.png", "出典：" + SRC + "。各20,000回")


if __name__ == "__main__":
    main()
