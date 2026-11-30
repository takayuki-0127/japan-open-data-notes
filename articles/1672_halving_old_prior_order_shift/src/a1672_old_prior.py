"""1672 前の不具合のときにありそうだった場所から先に確かめる決まりは、原因の場所の偏りが変わると、
見つかるまでの時間がどれだけ延びるのか？

企画73の共通の場（設定の候補20か所、手間は場の種1665で引いた値、見落とし20%）を作り、確かめの値と照らしてから、
探す人は前の不具合のときの見込み（順位1〜20、0.75 の r−1 乗）で (b)「見込み÷手間の順」に確かめ、
本当の見込みが (i) 変わらない、(ii) 順位を逆にした並び、(iii) 探しごとにでたらめに並べかえた並び、のときの
見つかるまでの時間を、式（表の計算）と10,000回のシミュレーション（seed 1672）で数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT

NO = 1672
FIELD_SEED = 1665
SIM_SEED = NO
N_SIM = 10_000
MAX_CHECKS = 500
MISS = 0.2
DECAY = 0.75
SOURCE = "出典：架空の設定の候補20か所（企画73の共通の場。作成者が置いた見込み・手間・見落とし20%、場の seed 1665、くり返し seed 1672）"
COST_EXPECTED = [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29]
TRUTH_LABEL = {"same": "(i) 変わらない", "reversed": "(ii) 順位が逆", "shuffled": "(iii) でたらめに並べかえ"}
SEARCHER_LABEL = {"old": "前の見込みで探す", "flat": "見込みを使わない（全部同じと置く）", "ideal": "本当の見込みを知って探す"}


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
def check_order(belief, cost, miss=MISS, k_max=MAX_CHECKS):
    """(b) 今の見込み÷手間がいちばん大きい候補（同点は順位の小さい候補）。
    「ここではない」が続くときの並びは、見込みの直し方だけで決まるので先に作る"""
    b = belief.astype(float).copy()
    out = []
    for _ in range(k_max):
        score = b / cost
        i = int(np.flatnonzero(score == score.max())[0])
        out.append(i)
        b[i] *= miss
        b = b / b.sum()
    return np.array(out)


def exact_dist(order, truth, cost, miss=MISS):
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
    return {"not_found_by_limit": float(max(1 - mass, 0.0)),
            "mean_min": float((t * p).sum() / mass), "p10_min": wquantile(t, p, 0.1),
            "p50_min": wquantile(t, p, 0.5), "p90_min": wquantile(t, p, 0.9),
            "mean_checks": float((k * p).sum() / mass)}


def run_fixed(order, causes, u, cost, miss=MISS):
    hit = (order[None, :] == causes[:, None]) & (u < 1 - miss)
    found = hit.any(axis=1)
    k = np.where(found, hit.argmax(axis=1) + 1, len(order))
    return k, np.cumsum(cost[order])[k - 1], int((~found).sum())


def run_ideal_each(truths, causes, u, cost, miss=MISS):
    """探しごとに本当の見込みを知って (b) の順に確かめる（見つかるまで1回ずつ）"""
    ks, ts, trunc = np.zeros(len(causes), int), np.zeros(len(causes), int), 0
    for n in range(len(causes)):
        b = truths[n].copy()
        t = 0
        for k in range(MAX_CHECKS):
            score = b / cost
            i = int(np.flatnonzero(score == score.max())[0])
            t += int(cost[i])
            if i == causes[n] and u[n, k] < 1 - miss:
                break
            b[i] *= miss
            b = b / b.sum()
        else:
            trunc += 1
        ks[n], ts[n] = k + 1, t
    return ks, ts, trunc


def sim_summary(k, t, trunc):
    return {"truncated": trunc, "mean_min": float(t.mean()), "p10_min": squantile(t, 0.1),
            "p50_min": squantile(t, 0.5), "p90_min": squantile(t, 0.9), "mean_checks": float(k.mean()),
            "max_checks": int(k.max())}


def clean(v):
    """json に書く値：欠け（式で出さない所）は null"""
    if isinstance(v, (np.floating, float)) and np.isnan(v):
        return None
    return v.item() if isinstance(v, (np.floating, np.integer)) else v


# ---------- 図 ----------
def fig_bars(tab):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    truths = ["same", "reversed", "shuffled"]
    searchers = ["old", "flat", "ideal"]
    cols = [ORANGE, GRAY, BLUE]
    w = 0.26
    for j, (s, c) in enumerate(zip(searchers, cols)):
        vals = [tab[(tab.truth == tr) & (tab.searcher == s)]["mean_min"].iloc[0] for tr in truths]
        x = np.arange(3) + (j - 1) * w
        ax.bar(x, vals, w, color=c, label=SEARCHER_LABEL[s])
        for xi, v in zip(x, vals):
            ax.text(xi, v + 6, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([TRUTH_LABEL[t] for t in truths])
    ax.set_ylim(0, None)
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_xlabel("本当の原因の場所の偏り")
    ax.set_title("前の見込みで並べた順は、偏りが変わるとどれだけ延びるか")
    ax.text(2.0, 330, "(iii) の「本当の見込みを知って探す」だけ\n10,000回のシミュレーション、ほかは式の値", ha="center", fontsize=8.5, color=GRAY)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_mean_by_truth.png", SOURCE)


def fig_mix(mix):
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for s, c in zip(["old", "flat", "ideal"], [ORANGE, GRAY, BLUE]):
        d = mix[mix.searcher == s]
        ax.plot(d["lambda"] * 100, d["mean_min"], marker="o", color=c, label=SEARCHER_LABEL[s])
    ax.set_ylim(0, None)
    ax.set_xlabel("本当の見込みのうち「順位が逆の並び」をまぜた割合（%）")
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_title("偏りが少しずつ逆へ変わるときの平均の時間（式の値）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_mix_line.png", SOURCE)


def fig_cdf(dists):
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for key, c in zip(["same", "reversed", "shuffled"], [BLUE, ORANGE, GREEN]):
        t, p = dists[key]
        o = np.argsort(t)
        ax.step(np.r_[0, t[o]], np.r_[0, np.cumsum(p[o]) * 100], where="post", color=c, lw=2, label=TRUTH_LABEL[key])
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("見つかるまでの時間（分）")
    ax.set_ylabel("見つかった探しの割合（%）")
    ax.set_title("前の見込みで探したときの、見つかるまでの時間の累積（式の値）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, f"a{NO}_cdf_old_searcher.png", SOURCE)


def main():
    cost, prior, fc = field_check()
    rev = prior[::-1].copy()
    flat = np.full(20, 1 / 20)
    order_old = check_order(prior, cost)
    order_flat = check_order(flat, cost)
    order_ideal_rev = check_order(rev, cost)

    # 式：(iii) は探しごとの並べかえで、どの候補の見込みも平均 1/20 になる。見つかる確率は見込みについて一次なので、
    # 前の見込み・全部同じの探し方の時間の分布は、本当の見込みを全部 1/20 と置いた分布と同じになる
    exact_rows = []
    dists = {}
    for truth_key, truth in [("same", prior), ("reversed", rev), ("shuffled", flat)]:
        for s_key, od in [("old", order_old), ("flat", order_flat)]:
            exact_rows.append({"truth": truth_key, "searcher": s_key, **summarize_exact(od, truth, cost)})
            if s_key == "old":
                t, p, _ = exact_dist(od, truth, cost)
                dists[truth_key] = (t, p)
    exact_rows.append({"truth": "same", "searcher": "ideal", **summarize_exact(order_old, prior, cost)})
    exact_rows.append({"truth": "reversed", "searcher": "ideal", **summarize_exact(order_ideal_rev, rev, cost)})
    exact = pd.DataFrame(exact_rows)

    # 前の見込みの並びで、順位20・19・18を初めて確かめるまで
    cum = np.cumsum(cost[order_old])
    first_check = {f"rank{r}": {"check_no": int(np.flatnonzero(order_old == r - 1)[0] + 1),
                                "minutes_before": int(cum[np.flatnonzero(order_old == r - 1)[0]] - cost[r - 1])}
                   for r in [1, 10, 18, 19, 20]}

    # シミュレーション
    rng = np.random.default_rng(SIM_SEED)
    sim_rows = []
    per_search = {}
    for truth_key in ["same", "reversed", "shuffled"]:
        if truth_key == "shuffled":
            perms = np.array([rng.permutation(20) for _ in range(N_SIM)])
            truths = prior[perms]                       # 候補 r の本当の見込み＝prior[perm[r]]
            cdf = np.cumsum(truths, axis=1)
            r = rng.random(N_SIM)
            causes = np.minimum((cdf < r[:, None]).sum(axis=1), 19)
        else:
            q = prior if truth_key == "same" else rev
            truths = np.tile(q, (N_SIM, 1))
            causes = rng.choice(20, size=N_SIM, p=q)
        u = rng.random((N_SIM, MAX_CHECKS))
        for s_key, od in [("old", order_old), ("flat", order_flat)]:
            k, t, tr = run_fixed(od, causes, u, cost)
            sim_rows.append({"truth": truth_key, "searcher": s_key, **sim_summary(k, t, tr)})
            per_search[(truth_key, s_key)] = t
        if truth_key == "shuffled":
            k, t, tr = run_ideal_each(truths, causes, u, cost)
        else:
            od = order_old if truth_key == "same" else order_ideal_rev
            k, t, tr = run_fixed(od, causes, u, cost)
        sim_rows.append({"truth": truth_key, "searcher": "ideal", **sim_summary(k, t, tr)})
        per_search[(truth_key, "ideal")] = t
        per_search[(truth_key, "cause_rank")] = causes + 1
    sim = pd.DataFrame(sim_rows)

    tab = sim.merge(exact, on=["truth", "searcher"], how="left", suffixes=("_sim", "_exact"))
    tab["mean_min"] = tab["mean_min_exact"].fillna(tab["mean_min_sim"])
    base = tab[(tab.truth == "same") & (tab.searcher == "old")]["mean_min"].iloc[0]
    tab["ratio_to_same_old"] = tab["mean_min"] / base
    ideal_mean = {tr: tab[(tab.truth == tr) & (tab.searcher == "ideal")]["mean_min"].iloc[0] for tr in TRUTH_LABEL}
    tab["ratio_to_ideal"] = [m / ideal_mean[tr] for m, tr in zip(tab["mean_min"], tab["truth"])]
    tab["extra_vs_ideal_min"] = [m - ideal_mean[tr] for m, tr in zip(tab["mean_min"], tab["truth"])]
    tab.to_csv(RES / "by_truth_searcher.csv", index=False)

    pd.DataFrame({"search": np.arange(1, N_SIM + 1),
                  **{f"{tr}_cause_rank": per_search[(tr, "cause_rank")] for tr in TRUTH_LABEL},
                  **{f"{tr}_{s}_min": per_search[(tr, s)] for tr in TRUTH_LABEL for s in ["old", "flat", "ideal"]}}
                 ).to_csv(DATA / "sim_searches.csv", index=False)

    # 偏りが少しずつ逆へ変わる（式）
    mix_rows = []
    for lam in np.round(np.arange(0, 1.01, 0.1), 1):
        q = (1 - lam) * prior + lam * rev
        for s_key, od in [("old", order_old), ("flat", order_flat), ("ideal", check_order(q, cost))]:
            mix_rows.append({"lambda": lam, "searcher": s_key, **summarize_exact(od, q, cost)})
    mix = pd.DataFrame(mix_rows)
    mix.to_csv(RES / "mix_reversed.csv", index=False)
    mix_old = mix[mix.searcher == "old"].set_index("lambda")["mean_min"]
    mix_flat = mix[mix.searcher == "flat"].set_index("lambda")["mean_min"]
    cross = [float(l) for l in mix_old.index if mix_old[l] > mix_flat[l]]

    # 確かめ：見落としの割合・見込みの偏りの強さを変える（式。(iii) は全部 1/20 と同じ）
    rob = []
    for miss in [0.1, 0.2, 0.3]:
        for decay in [0.6, 0.75, 0.9]:
            pr = make_prior(decay)
            rv = pr[::-1].copy()
            od_old = check_order(pr, cost, miss)
            od_flat = check_order(flat, cost, miss)
            row = {"miss_pct": miss * 100, "decay": decay}
            for tk, tq in [("same", pr), ("reversed", rv), ("shuffled", flat)]:
                row[f"{tk}_old_mean"] = summarize_exact(od_old, tq, cost, miss)["mean_min"]
                row[f"{tk}_flat_mean"] = summarize_exact(od_flat, tq, cost, miss)["mean_min"]
            row["reversed_ideal_mean"] = summarize_exact(check_order(rv, cost, miss), rv, cost, miss)["mean_min"]
            row["same_ideal_mean"] = row["same_old_mean"]
            row["reversed_over_same_old"] = row["reversed_old_mean"] / row["same_old_mean"]
            row["shuffled_over_same_old"] = row["shuffled_old_mean"] / row["same_old_mean"]
            row["reversed_old_over_ideal"] = row["reversed_old_mean"] / row["reversed_ideal_mean"]
            rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    res = {"field_check": fc,
           "table": {f"{r.truth}|{r.searcher}": {k: clean(v) for k, v in r._asdict().items() if k != "Index"}
                     for r in tab.itertuples()},
           "old_order_first_check": first_check,
           "decomposition_reversed": {
               "same_old_mean": float(base),
               "reversed_old_mean": float(tab[(tab.truth == "reversed") & (tab.searcher == "old")]["mean_min"].iloc[0]),
               "increase_total_min": float(tab[(tab.truth == "reversed") & (tab.searcher == "old")]["mean_min"].iloc[0] - base),
               "from_new_arrangement_min": float(ideal_mean["reversed"] - base),
               "from_old_order_min": float(tab[(tab.truth == "reversed") & (tab.searcher == "old")]["mean_min"].iloc[0] - ideal_mean["reversed"])},
           "decomposition_shuffled": {
               "increase_total_min": float(tab[(tab.truth == "shuffled") & (tab.searcher == "old")]["mean_min"].iloc[0] - base),
               "from_new_arrangement_min": float(ideal_mean["shuffled"] - base),
               "from_old_order_min": float(tab[(tab.truth == "shuffled") & (tab.searcher == "old")]["mean_min"].iloc[0] - ideal_mean["shuffled"])},
           "mix_lambda_old_slower_than_flat": cross,
           "robust_range": {
               "reversed_over_same_old_min": float(rob.reversed_over_same_old.min()),
               "reversed_over_same_old_max": float(rob.reversed_over_same_old.max()),
               "shuffled_over_same_old_min": float(rob.shuffled_over_same_old.min()),
               "shuffled_over_same_old_max": float(rob.shuffled_over_same_old.max()),
               "reversed_old_over_ideal_min": float(rob.reversed_old_over_ideal.min()),
               "reversed_old_over_ideal_max": float(rob.reversed_old_over_ideal.max())}}
    (RES / f"a{NO}_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    fig_bars(tab)
    fig_mix(mix)
    fig_cdf(dists)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())
    print(first_check, cross)
    print(mix.round(2).to_string())
    print(rob.round(3).to_string())


if __name__ == "__main__":
    main()
