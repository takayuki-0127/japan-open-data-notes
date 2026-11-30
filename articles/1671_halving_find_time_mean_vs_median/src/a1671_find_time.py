"""1671 見つかるまでの時間の平均と、真ん中の時間・長引いた1割の時間は、どれだけ違い、
平均で「1件の探しにかかる時間」を見込むと何を読み違えるのか？

企画73の共通の場（設定の候補20か所、手間は場の種1665で引いた値、見落とし20%）を作り、
確かめの値と照らしてから、(b)「見込み÷手間の順」で探したときの時間の分布を、式（表の計算）と
10,000回のシミュレーション（seed 1671）で数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT

NO = 1671
FIELD_SEED = 1665
SIM_SEED = NO
N_SIM = 10_000
MAX_CHECKS = 500
MISS = 0.2
DECAY = 0.75
SOURCE = "出典：架空の設定の候補20か所（企画73の共通の場。作成者が置いた見込み・手間・見落とし20%、場の seed 1665、くり返し seed 1671）"
COST_EXPECTED = [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29]


# ---------- 共通の場 ----------
def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    return cost, lines


def make_prior(decay=DECAY):
    p = decay ** np.arange(20)
    return p / p.sum()


def halving_checks(cause, n):
    lo, hi, k = 0, n, 0
    while hi - lo > 1:
        m = (lo + hi) // 2
        k += 1
        if m >= cause:
            hi = m
        else:
            lo = m
    return k


def linear_checks(cause, n):
    k = 0
    for v in range(n - 1, 0, -1):
        k += 1
        if v < cause:
            return k
    return k


def field_check():
    cost, lines = build_field()
    prior = make_prior()
    s = np.sort(lines)
    fc = {
        "rng_lib_version": np.__version__,
        "cost": cost.tolist(), "cost_expected": COST_EXPECTED,
        "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "lines_min": float(s[0]), "lines_max": float(s[-1]),
        "lines_median_200th": float(s[199]), "lines_sum": float(lines.sum()),
        "prior_rank1_pct": float(prior[0] * 100), "prior_rank2_pct": float(prior[1] * 100),
        "halving_mean_400": float(np.mean([halving_checks(c, 400) for c in range(1, 401)])),
        "halving_min_400": int(min(halving_checks(c, 400) for c in range(1, 401))),
        "halving_max_400": int(max(halving_checks(c, 400) for c in range(1, 401))),
        "linear_mean_400": float(np.mean([linear_checks(c, 400) for c in range(1, 401)])),
        "halving_mean_800": float(np.mean([halving_checks(c, 800) for c in range(1, 801)])),
    }
    fc["matches_expected"] = bool(
        fc["cost"] == COST_EXPECTED and fc["cost_sum"] == 285
        and abs(fc["halving_mean_400"] - 8.72) < 1e-9 and abs(fc["linear_mean_400"] - 200.4975) < 1e-9
        and abs(fc["halving_mean_800"] - 9.72) < 1e-9 and fc["lines_min"] == 1 and fc["lines_max"] == 281
        and fc["lines_median_200th"] == 23 and fc["lines_sum"] == 14411
        and round(fc["prior_rank1_pct"], 2) == 25.08 and round(fc["prior_rank2_pct"], 2) == 18.81)
    return cost, prior, fc


# ---------- 探し方 ----------
def check_order(belief, cost, miss=MISS, rule="ratio", k_max=MAX_CHECKS):
    """「ここではない」が続くときの確かめの並び。見込みの直し方だけで決まるので先に作る。
    rule: ratio＝今の見込み÷手間がいちばん大きい候補、prob＝今の見込みがいちばん大きい候補。同点は順位の小さい候補"""
    b = belief.astype(float).copy()
    out = []
    for _ in range(k_max):
        score = b / cost if rule == "ratio" else b
        i = int(np.flatnonzero(score == score.max())[0])
        out.append(i)
        b[i] *= miss
        if b.sum() == 0:      # 見落としなしで全部を確かめ終えた
            break
        b = b / b.sum()
    return np.array(out)


def exact_dist(order, truth, cost, miss=MISS):
    """k 回目の確かめで見つかる確率と、そのときの時間（分）"""
    n_seen = np.zeros(len(truth))
    t, ts, ps, ks = 0, [], [], []
    for k, i in enumerate(order):
        t += int(cost[i])
        ps.append(truth[i] * (1 - miss) * miss ** n_seen[i])
        n_seen[i] += 1
        ts.append(t)
        ks.append(k + 1)
    return np.array(ts), np.array(ps), np.array(ks)


def wquantile(values, probs, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    o = np.argsort(values, kind="stable")
    v, c = values[o], np.cumsum(probs[o])
    return v[int(np.argmax(c >= q - 1e-12))].item()


def squantile(values, q):
    s = np.sort(np.asarray(values))
    idx = -(-int(round(q * 1000)) * len(s) // 1000) - 1
    return s[max(idx, 0)].item()


def summarize_exact(order, truth, cost, miss=MISS):
    t, p, k = exact_dist(order, truth, cost, miss)
    mass = p.sum()
    mean = float((t * p).sum() / mass)
    out = {
        "found_within_limit": float(min(mass, 1.0)), "not_found_by_limit": float(max(1 - mass, 0.0)),
        "mean_min": mean,
        "p10_min": wquantile(t, p, 0.1), "p50_min": wquantile(t, p, 0.5),
        "p90_min": wquantile(t, p, 0.9), "p99_min": wquantile(t, p, 0.99),
        "mean_checks": float((k * p).sum() / mass),
        "p50_checks": wquantile(k, p, 0.5), "p90_checks": wquantile(k, p, 0.9),
        "share_le_mean_pct": float(p[t <= mean].sum() * 100),
        "share_gt_2mean_pct": float(p[t > 2 * mean].sum() * 100),
    }
    out["mean_over_median"] = out["mean_min"] / out["p50_min"]
    return out


def simulate(order, truth_p, cost, rng, n=N_SIM, miss=MISS):
    causes = rng.choice(len(truth_p), size=n, p=truth_p)
    u = rng.random((n, len(order)))
    hit = (order[None, :] == causes[:, None]) & (u < 1 - miss)
    found = hit.any(axis=1)
    k = np.where(found, hit.argmax(axis=1) + 1, len(order))
    ctime = np.cumsum(cost[order])
    t = ctime[k - 1]
    return causes, k, t, int((~found).sum())


# ---------- 図 ----------
def fig_cdf(t, p, ex):
    o = np.argsort(t)
    tt, cc = t[o], np.cumsum(p[o]) * 100
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.step(np.r_[0, tt], np.r_[0, cc], where="post", color=BLUE, lw=2)
    for v, lab, col, yy in [(ex["p50_min"], f"真ん中 {ex['p50_min']}分", GREEN, 36),
                            (ex["mean_min"], f"平均 {ex['mean_min']:.1f}分", ORANGE, 22),
                            (ex["p90_min"], f"90%点 {ex['p90_min']}分", INK, 8)]:
        ax.axvline(v, color=col, lw=1.2, ls="--")
        ax.text(v + 4, yy, lab, color=col, fontsize=10)
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 100)
    ax.set_xlabel("見つかるまでの時間（分）")
    ax.set_ylabel("見つかった探しの割合（%）")
    ax.set_title("見つかるまでの時間の累積（式の値、400分より右は省略）")
    save(fig, f"a{NO}_cdf.png", SOURCE)


def fig_by_rank(df):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(df["rank"], df["mean_min_given_cause"], color=BLUE)
    ax.axhline(df.attrs["mean"], color=ORANGE, ls="--", lw=1.2)
    ax.text(0.6, df.attrs["mean"] + 14, f"全体の平均 {df.attrs['mean']:.1f}分", color=ORANGE, ha="left", fontsize=10)
    ax.set_xticks(df["rank"])
    ax.set_ylim(0, None)
    ax.set_xlabel("原因があった候補の順位（前もっての見込みの大きい順）")
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_title("原因の場所ごとの、見つかるまでの時間の平均（式の値）")
    save(fig, f"a{NO}_by_rank.png", SOURCE)


def fig_block_mean(block_means, mean):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bins = np.arange(0, 251, 10)
    ax.hist(np.clip(block_means, 0, 249.9), bins=bins, color=LIGHT, edgecolor=BLUE)
    ax.axvline(mean, color=ORANGE, ls="--", lw=1.4)
    ax.text(mean + 4, ax.get_ylim()[1] * 0.9, f"全体の平均 {mean:.1f}分", color=ORANGE, fontsize=10)
    ax.set_xlabel("10件の探しの平均の時間（分、250分以上は右端にまとめた）")
    ax.set_ylabel("10件の組の数（1,000組のうち）")
    ax.set_title("10件ずつの記録から出した平均のばらつき（シミュレーション）")
    save(fig, f"a{NO}_ten_search_mean.png", SOURCE)


def main():
    cost, prior, fc = field_check()
    order = check_order(prior, cost)
    t, p, k = exact_dist(order, prior, cost)
    ex = summarize_exact(order, prior, cost)

    # 原因の場所ごと（式）
    rows = []
    n_seen = np.zeros(20)
    pf_given = np.zeros((20, len(order)))
    for j, i in enumerate(order):
        pf_given[i, j] = (1 - MISS) * MISS ** n_seen[i]
        n_seen[i] += 1
    for r in range(20):
        w = pf_given[r]
        rows.append({"rank": r + 1, "prior_pct": prior[r] * 100, "cost_min": int(cost[r]),
                     "first_check_no": int(np.flatnonzero(order == r)[0] + 1),
                     "mean_min_given_cause": float((t * w).sum() / w.sum()),
                     "mean_checks_given_cause": float((k * w).sum() / w.sum()),
                     "share_of_total_time_pct": float(prior[r] * (t * w).sum() / w.sum() / ex["mean_min"] * 100)})
    by_rank = pd.DataFrame(rows)
    by_rank.attrs["mean"] = ex["mean_min"]
    by_rank.to_csv(RES / "by_cause_rank.csv", index=False)

    # シミュレーション
    rng = np.random.default_rng(SIM_SEED)
    causes, ks, ts, trunc = simulate(order, prior, cost, rng)
    st = np.sort(ts)
    top10 = st[-N_SIM // 10:]
    sim = {
        "n": N_SIM, "truncated": trunc,
        "mean_min": float(ts.mean()), "p10_min": squantile(ts, 0.1), "p50_min": squantile(ts, 0.5),
        "p90_min": squantile(ts, 0.9), "p99_min": squantile(ts, 0.99), "max_min": int(ts.max()),
        "mean_checks": float(ks.mean()), "max_checks": int(ks.max()),
        "share_le_mean_pct": float((ts <= ts.mean()).mean() * 100),
        "share_gt_2mean_pct": float((ts > 2 * ts.mean()).mean() * 100),
        "longest10pct_share_of_total_time_pct": float(top10.sum() / ts.sum() * 100),
        "shortest50pct_share_of_total_time_pct": float(st[:N_SIM // 2].sum() / ts.sum() * 100),
    }
    pd.DataFrame({"search": np.arange(1, N_SIM + 1), "cause_rank": causes + 1, "checks": ks, "minutes": ts}).to_csv(
        DATA / "sim_searches.csv", index=False)

    # 10件ずつの記録の平均（シミュレーションの1〜10件目、11〜20件目、…）
    block = ts.reshape(-1, 10)
    bmean, bmed = block.mean(axis=1), np.median(block, axis=1)
    blocks = {
        "n_blocks": int(len(block)),
        "block_mean_p10": float(squantile(bmean, 0.1)), "block_mean_p50": float(squantile(bmean, 0.5)),
        "block_mean_p90": float(squantile(bmean, 0.9)),
        "block_mean_below_true_mean_pct": float((bmean < ex["mean_min"]).mean() * 100),
        "block_mean_below_half_true_mean_pct": float((bmean < ex["mean_min"] / 2).mean() * 100),
        "block_mean_above_1_5x_true_mean_pct": float((bmean > ex["mean_min"] * 1.5).mean() * 100),
        "block_with_any_over_p90_pct": float((block > ex["p90_min"]).any(axis=1).mean() * 100),
        "block_sum_over_10x_mean_pct": float((block.sum(axis=1) > 10 * ex["mean_min"]).mean() * 100),
    }
    pd.DataFrame({"block": np.arange(1, len(block) + 1), "mean_min": bmean, "median_min": bmed}).to_csv(
        RES / "ten_search_blocks.csv", index=False)

    # 確かめ：見落としの割合・見込みの偏り・確かめる順の決まりを変える（式）
    rob = []
    for miss in [0.0, 0.1, 0.2, 0.3, 0.4]:
        for decay in [0.6, 0.75, 0.9]:
            for rule in ["ratio", "prob"]:
                pr = make_prior(decay)
                od = check_order(pr, cost, miss, rule)
                s = summarize_exact(od, pr, cost, miss)
                rob.append({"miss_pct": miss * 100, "decay": decay, "rule": rule, **s})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)
    base_ratio = rob[(rob.rule == "ratio")]
    robust_range = {
        "ratio_rule_15_settings": {
            "mean_over_median_min": float(base_ratio.mean_over_median.min()),
            "mean_over_median_max": float(base_ratio.mean_over_median.max()),
            "share_le_mean_min_pct": float(base_ratio.share_le_mean_pct.min()),
            "share_le_mean_max_pct": float(base_ratio.share_le_mean_pct.max()),
            "p90_over_mean_min": float((base_ratio.p90_min / base_ratio.mean_min).min()),
            "p90_over_mean_max": float((base_ratio.p90_min / base_ratio.mean_min).max()),
        },
        "all_30_settings": {
            "mean_over_median_min": float(rob.mean_over_median.min()),
            "mean_over_median_max": float(rob.mean_over_median.max()),
        },
    }

    pd.DataFrame({"check_no": np.arange(1, 61), "candidate_rank": order[:60] + 1,
                  "cost_min": cost[order[:60]], "cum_min": np.cumsum(cost[order])[:60],
                  "found_prob": p[:60]}).to_csv(DATA / "check_order_first60.csv", index=False)

    res = {"field_check": fc, "exact": ex, "sim": sim, "ten_search_blocks": blocks,
           "robust_range": robust_range,
           "order_first20_ranks": (order[:20] + 1).tolist(),
           "rank_groups": {
               "rank1_3_prior_pct": float(by_rank.prior_pct[:3].sum()),
               "rank1_3_time_share_pct": float(by_rank.share_of_total_time_pct[:3].sum()),
               "rank10_20_prior_pct": float(by_rank.prior_pct[9:].sum()),
               "rank10_20_time_share_pct": float(by_rank.share_of_total_time_pct[9:].sum())},
           "p90_over_mean": ex["p90_min"] / ex["mean_min"],
           "median_step": {"time_before_median_min": int(t[t < ex["p50_min"]].max()),
                           "cum_pct_before_median": float(p[t < ex["p50_min"]].sum() * 100),
                           "cum_pct_at_median": float(p[t <= ex["p50_min"]].sum() * 100),
                           "median_check_no": int(k[t == ex["p50_min"]][0])},
           "mean_multiples_min": {"half_mean": ex["mean_min"] / 2, "two_mean": ex["mean_min"] * 2,
                                  "ten_mean": ex["mean_min"] * 10},
           "p90_over_median": ex["p90_min"] / ex["p50_min"]}
    (RES / f"a{NO}_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    fig_cdf(t, p, ex)
    fig_by_rank(by_rank)
    fig_block_mean(bmean, ex["mean_min"])
    print(json.dumps(res, ensure_ascii=False, indent=1)[:4000])
    print(by_rank.round(2).to_string())
    print(rob[["miss_pct", "decay", "rule", "mean_min", "p50_min", "p90_min", "mean_over_median", "share_le_mean_pct"]].round(3).to_string())


if __name__ == "__main__":
    main()
