"""1669 設定の候補を「ありそうな順」と「見込み÷手間の順」で確かめると、見つかるまでの時間はどれだけ違うか（企画73の共通の場）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT

SRC = "出典：架空の設定の候補20か所（作成者が置いた見込み・手間・見落とし、共通の場 seed 1665、くり返し seed 1669）"
K = 20
DECAY = 0.75
MISS = 0.20
MAX_CHECKS = 500
N_SEARCH = 10_000
N_COSTS = 200       # 確かめ：手間を引き直す回数


# ---------- 共通の場 ----------
def field():
    rng = np.random.default_rng(1665)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    return cost, lines


def prior(decay=DECAY):
    p = decay ** np.arange(K)
    return p / p.sum()


def field_check():
    cost, lines = field()
    p = prior()

    def bis(c, n):
        lo, hi, k = 0, n, 0
        while hi - lo > 1:
            m = (lo + hi) // 2
            k += 1
            if m >= c:
                hi = m
            else:
                lo = m
        return k
    b400 = [bis(c, 400) for c in range(1, 401)]
    lin = [(401 - c) if c >= 2 else 399 for c in range(1, 401)]
    return {"cost": cost.tolist(), "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
            "lines_min": float(lines.min()), "lines_max": float(lines.max()), "lines_sum": float(lines.sum()),
            "prior_rank1_pct": float(p[0] * 100), "prior_rank2_pct": float(p[1] * 100), "prior_sum": float(p.sum()),
            "halving400_mean": float(np.mean(b400)), "halving800_mean": float(np.mean([bis(c, 800) for c in range(1, 801)])),
            "linear400_mean": float(np.mean(lin)), "numpy": np.__version__}


# ---------- 確かめる順（「ここではない」が続くかぎり、順は決まっている） ----------
def sequence(p, cost, rule, miss=MISS, max_checks=MAX_CHECKS):
    """返す：確かめた候補（0始まり）、その手前で見つかっていない見込み W、確かめる前の今の見込み"""
    w = p.astype(float).copy()          # 正規化しない重み（合計＝まだ見つかっていない見込み）
    seq, reach, qnow = [], [], []
    for _ in range(max_checks):
        tot = w.sum()
        if tot < 1e-15:
            break
        qv = w / tot
        score = qv if rule == "a" else qv / cost
        i = int(np.flatnonzero(score == score.max())[0])   # 同点は順位の小さい候補
        seq.append(i)
        reach.append(tot)
        qnow.append(qv[i])
        w[i] *= miss
    return np.array(seq), np.array(reach), np.array(qnow)


def expected(p, cost, rule, miss=MISS):
    seq, reach, _ = sequence(p, cost, rule, miss)
    c = cost[seq]
    return {"time": float((c * reach).sum()), "checks": float(reach.sum()),
            "n_steps_in_sequence": int(len(seq))}


def by_cause(p, cost, rule, miss=MISS):
    """原因が順位 r にあるときの見つかるまでの時間の平均（式）"""
    seq, _, _ = sequence(p, cost, rule, miss)
    cum = np.cumsum(cost[seq])
    out = []
    for r in range(K):
        idx = np.flatnonzero(seq == r)          # r を確かめた回
        prob = (1 - miss) * miss ** np.arange(len(idx))
        out.append(float((prob * cum[idx]).sum() / prob.sum()) if len(idx) else np.nan)
    return np.array(out)


def main():
    fc = field_check()
    cost, _ = field()
    cost = cost.astype(float)
    p = prior()

    seqs = {r: sequence(p, cost, r) for r in "ab"}
    ex = {r: expected(p, cost, r) for r in "ab"}
    bc = {r: by_cause(p, cost, r) for r in "ab"}

    # 確かめる順の表（最初の40回）
    rows = []
    for r in "ab":
        s, reach, qv = seqs[r]
        cum = np.cumsum(cost[s])
        for k in range(min(40, len(s))):
            rows.append({"rule": r, "step": k + 1, "rank": int(s[k]) + 1, "cost_min": int(cost[s[k]]),
                         "cum_min": int(cum[k]), "prob_now_pct": qv[k] * 100, "not_found_yet_pct": reach[k] * 100})
    pd.DataFrame(rows).to_csv(DATA / "check_order_first40.csv", index=False, float_format="%.4f")

    # ---------- シミュレーション ----------
    rng = np.random.default_rng(1669)
    causes = rng.choice(K, size=N_SEARCH, p=p)
    U = rng.random((N_SEARCH, 60))
    misses = np.argmax(U < (1 - MISS), axis=1)      # 原因の候補で何回見落としてから見つかったか
    sim = {"cause_rank": causes + 1, "misses_before_found": misses}
    capped = {}
    for r in "ab":
        s = seqs[r][0]
        cum = np.cumsum(cost[s])
        t = np.empty(N_SEARCH)
        n = np.empty(N_SEARCH, dtype=int)
        cap = 0
        for j in range(N_SEARCH):
            idx = np.flatnonzero(s == causes[j])
            if misses[j] >= len(idx):
                cap += 1
                t[j], n[j] = cum[-1], len(s)
                continue
            k = idx[misses[j]]
            t[j], n[j] = cum[k], k + 1
        sim[f"time_{r}_min"] = t
        sim[f"checks_{r}"] = n
        capped[r] = cap
    sim = pd.DataFrame(sim)
    sim.to_csv(DATA / "sim_searches.csv", index=False, float_format="%.1f")

    ta, tb = sim.time_a_min.values, sim.time_b_min.values
    rank_tab = pd.DataFrame({
        "rank": np.arange(1, K + 1), "prior_pct": p * 100, "cost_min": cost.astype(int),
        "ratio_prob_per_min": p / cost,
        "time_a_formula_min": bc["a"], "time_b_formula_min": bc["b"],
        "time_a_sim_min": [sim.time_a_min[sim.cause_rank == r].mean() if (sim.cause_rank == r).any() else np.nan for r in range(1, K + 1)],
        "time_b_sim_min": [sim.time_b_min[sim.cause_rank == r].mean() if (sim.cause_rank == r).any() else np.nan for r in range(1, K + 1)],
        "n_sim": [int((sim.cause_rank == r).sum()) for r in range(1, K + 1)],
        "first_check_step_a": [int(np.flatnonzero(seqs["a"][0] == r)[0]) + 1 for r in range(K)],
        "first_check_step_b": [int(np.flatnonzero(seqs["b"][0] == r)[0]) + 1 for r in range(K)],
    })
    rank_tab.to_csv(RES / "by_cause_rank.csv", index=False, float_format="%.4f")
    slower_b = rank_tab[rank_tab.time_b_formula_min > rank_tab.time_a_formula_min]

    # ---------- 確かめ（式で） ----------
    rob = []
    for miss in (0.0, 0.10, 0.20, 0.40):
        ea, eb = expected(p, cost, "a", miss), expected(p, cost, "b", miss)
        rob.append({"case": f"見落とし{int(miss*100)}%", "miss_pct": miss * 100, "decay": DECAY,
                    "time_a_min": ea["time"], "time_b_min": eb["time"], "ratio_b_over_a": eb["time"] / ea["time"],
                    "checks_a": ea["checks"], "checks_b": eb["checks"]})
    for dec in (0.6, 0.9):
        pp = prior(dec)
        ea, eb = expected(pp, cost, "a"), expected(pp, cost, "b")
        rob.append({"case": f"見込みの減り方{dec}", "miss_pct": MISS * 100, "decay": dec,
                    "time_a_min": ea["time"], "time_b_min": eb["time"], "ratio_b_over_a": eb["time"] / ea["time"],
                    "checks_a": ea["checks"], "checks_b": eb["checks"]})
    eq = np.full(K, cost.mean())
    ea, eb = expected(p, eq, "a"), expected(p, eq, "b")
    rob.append({"case": "手間を全部14.25分", "miss_pct": MISS * 100, "decay": DECAY,
                "time_a_min": ea["time"], "time_b_min": eb["time"], "ratio_b_over_a": eb["time"] / ea["time"],
                "checks_a": ea["checks"], "checks_b": eb["checks"]})
    rob = pd.DataFrame(rob)
    rob["shrink_pct"] = (1 - rob.ratio_b_over_a) * 100
    rob.to_csv(RES / "robust.csv", index=False, float_format="%.6f")

    rc = []
    for _ in range(N_COSTS):
        c2 = rng.integers(1, 31, size=K).astype(float)
        ea, eb = expected(p, c2, "a"), expected(p, c2, "b")
        rc.append({"time_a_min": ea["time"], "time_b_min": eb["time"], "ratio_b_over_a": eb["time"] / ea["time"]})
    rc = pd.DataFrame(rc)
    rc.to_csv(RES / "robust_random_costs.csv", index=False, float_format="%.6f")
    rr = np.sort(rc.ratio_b_over_a.values)

    def qn(x, pr):
        s = np.sort(np.asarray(x))
        return float(s[max(int(np.ceil(pr * len(s))) - 1, 0)])

    res = {
        "field_check": fc,
        "settings": {"k": K, "decay": DECAY, "miss": MISS, "max_checks": MAX_CHECKS, "n_search": N_SEARCH,
                     "seed_field": 1665, "seed_sim": 1669, "n_random_costs": N_COSTS},
        "formula": {r: ex[r] for r in "ab"},
        "sim": {r: {"time_mean_min": float(sim[f"time_{r}_min"].mean()), "checks_mean": float(sim[f"checks_{r}"].mean()),
                    "capped_at_500": capped[r]} for r in "ab"},
        "compare_sim": {
            "diff_min": float(ta.mean() - tb.mean()), "ratio_b_over_a": float(tb.mean() / ta.mean()),
            "shrink_pct": float((1 - tb.mean() / ta.mean()) * 100),
            "b_faster_pct": float((tb < ta).mean() * 100), "same_pct": float((tb == ta).mean() * 100),
            "b_slower_pct": float((tb > ta).mean() * 100),
        },
        "compare_formula": {"diff_min": ex["a"]["time"] - ex["b"]["time"], "ratio_b_over_a": ex["b"]["time"] / ex["a"]["time"],
                            "shrink_pct": (1 - ex["b"]["time"] / ex["a"]["time"]) * 100},
        "first_checks": {r: [int(x) + 1 for x in seqs[r][0][:8]] for r in "ab"},
        "ranks_slower_under_b": slower_b["rank"].tolist(),
        "prior_mass_slower_under_b_pct": float(slower_b.prior_pct.sum()),
        "random_costs": {"ratio_min": float(rr.min()), "ratio_p10": qn(rr, 0.1), "ratio_p50": qn(rr, 0.5),
                         "ratio_p90": qn(rr, 0.9), "ratio_max": float(rr.max()),
                         "b_not_slower_share_pct": float((rr <= 1 + 1e-12).mean() * 100),
                         "shrink_pct_min": float((1 - rr.max()) * 100), "shrink_pct_p10": qn((1 - rr) * 100, 0.1),
                         "shrink_pct_p50": qn((1 - rr) * 100, 0.5), "shrink_pct_p90": qn((1 - rr) * 100, 0.9),
                         "shrink_pct_max": float((1 - rr.min()) * 100)},
    }
    with open(RES / "a1669_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    lab = ["(a) ありそうな順", "(b) 見込み÷手間の順"]
    vals = [ta.mean(), tb.mean()]
    fvals = [ex["a"]["time"], ex["b"]["time"]]
    ax.bar(lab, vals, color=[GRAY, BLUE], width=0.55, label="シミュレーション（10,000回）")
    ax.plot(lab, fvals, "o", color=ORANGE, label="式")
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.03, f"{v:.1f}分（式 {fvals[i]:.1f}分）", ha="center", fontsize=10)
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("確かめる順の決まりと、見つかるまでの時間の平均")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1669_mean_time.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(1, K + 1)
    ax.bar(x - 0.2, bc["a"], width=0.4, color=GRAY, label="(a) ありそうな順")
    ax.bar(x + 0.2, bc["b"], width=0.4, color=BLUE, label="(b) 見込み÷手間の順")
    ax.set_xticks(x, [f"{i}\n{int(c)}分" for i, c in zip(x, cost)], fontsize=8)
    ax.set_xlabel("原因があった候補の順位（下は1回の手間）")
    ax.set_ylabel("見つかるまでの時間の平均（分、式）")
    ax.set_ylim(0, max(bc["a"].max(), bc["b"].max()) * 1.12)
    ax.set_title("原因の場所ごとの、見つかるまでの時間")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1669_by_cause_rank.png", SRC, y=-0.04)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    lab2 = list(rob.case)
    pct = (1 - rob.ratio_b_over_a.values) * 100
    cols = [BLUE if c == "見落とし20%" else LIGHT for c in lab2]
    ax.barh(lab2[::-1], pct[::-1], color=cols[::-1])
    for i, v in enumerate(pct[::-1]):
        ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(pct.max(), 1) * 1.25)
    ax.set_xlabel("(b) で縮んだ時間の割合（(a) の平均に対して、%、式）")
    ax.set_title("置き方を変えたときの (b) の縮み（濃い色が基本）")
    save(fig, "a1669_robust.png", SRC)


if __name__ == "__main__":
    main()
