"""1670 1回確かめて「ここではない」と出た候補に、まだ原因がある見込みはどれだけ残るか（企画73の共通の場）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT

SRC = "出典：架空の設定の候補20か所（作成者が置いた見込み・見落とし、共通の場 seed 1665、くり返し seed 1670）"
K = 20
DECAY = 0.75
MISS = 0.20
N_SEARCH = 10_000
KMAX = 3          # 同じ候補を続けて確かめる回数（1〜3回）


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
    return {"cost": cost.tolist(), "cost_sum": int(cost.sum()),
            "lines_min": float(lines.min()), "lines_max": float(lines.max()), "lines_sum": float(lines.sum()),
            "prior_rank1_pct": float(p[0] * 100), "prior_rank2_pct": float(p[1] * 100), "prior_sum": float(p.sum()),
            "halving400_mean": float(np.mean(b400)), "halving800_mean": float(np.mean([bis(c, 800) for c in range(1, 801)])),
            "linear400_mean": float(np.mean(lin)), "numpy": np.__version__}


def post(p, miss=MISS, k=1):
    """k 回続けて「ここではない」と出たあとの見込み（見込みに miss^k を掛けて合計を1に直す）"""
    m = miss ** k
    return m * p / (1 - (1 - m) * p)


def new_position(p, i, miss=MISS):
    """候補 i を1回確かめて「ここではない」と出たあと、i が見込みの大きい順で何番目か（同点は順位の小さい方が先）"""
    w = p.copy()
    w[i] *= miss
    order = sorted(range(K), key=lambda j: (-w[j], j))
    return order.index(i) + 1


def main():
    fc = field_check()
    p = prior()

    # ---------- シミュレーション ----------
    rng = np.random.default_rng(1670)
    causes = rng.choice(K, size=N_SEARCH, p=p)
    U = rng.random((N_SEARCH, KMAX))          # 原因の候補を1〜3回確かめたときの乱数（u < 0.8 で見つかる）
    # 原因の候補が何回目の確かめで見つかるか（KMAX+1 は3回では見つからない）
    first = np.full(N_SEARCH, KMAX + 1)
    for k in range(1, KMAX + 1):
        hit = (U[:, k - 1] < 1 - MISS) & (first == KMAX + 1)
        first[hit] = k
    sim = pd.DataFrame({"cause_rank": causes + 1, "found_on_check": first})
    sim.to_csv(DATA / "sim_searches.csv", index=False)

    rows = []
    for r in range(K):
        row = {"rank": r + 1, "prior_pct": p[r] * 100}
        for k in range(1, KMAX + 1):
            not_here = (causes != r) | (first > k)          # 候補 r を k 回確かめて k 回とも「ここではない」
            still = (causes == r) & (first > k)
            row[f"post{k}_formula_pct"] = post(p, MISS, k)[r] * 100
            row[f"post{k}_sim_pct"] = still.sum() / not_here.sum() * 100
            row[f"post{k}_sim_count"] = int(still.sum())
        row["post1_over_prior"] = post(p)[r] / p[r]
        row["naive_20pct_of_prior_pct"] = p[r] * MISS * 100
        row["others_multiplier_after_miss"] = 1 / (1 - (1 - MISS) * p[r])
        row["new_position_after_one_miss"] = new_position(p, r)
        row["cause_count"] = int((causes == r).sum())
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_rank.csv", index=False, float_format="%.6f")

    # 1位の候補を1回「ここではない」としたあとの20か所の見込み
    w = p.copy(); w[0] *= MISS; w = w / w.sum()
    after1 = pd.DataFrame({"rank": np.arange(1, K + 1), "prior_pct": p * 100, "after_rank1_miss_pct": w * 100})
    after1.to_csv(RES / "after_rank1_not_here.csv", index=False, float_format="%.6f")

    # 決めた見込みの候補（20か所とは別に、見込みだけを変えて式で）
    grid = pd.DataFrame({"prior_pct": [1, 5, 10, 25.0795, 50, 80, 95]})
    for miss in (0.10, 0.20, 0.40):
        grid[f"post_miss{int(miss*100)}_pct"] = post(grid.prior_pct.values / 100, miss) * 100
    grid.to_csv(RES / "prior_grid.csv", index=False, float_format="%.6f")

    # 確かめ：見落としの割合と見込みの減り方
    rob = []
    for miss in (0.10, 0.20, 0.40):
        for dec in (0.6, 0.75, 0.9):
            pp = prior(dec)
            po = post(pp, miss)
            rob.append({"miss_pct": miss * 100, "decay": dec, "rank1_prior_pct": pp[0] * 100,
                        "rank1_post_pct": po[0] * 100, "rank1_post_over_prior": po[0] / pp[0],
                        "rank20_post_over_prior": po[-1] / pp[-1],
                        "rank1_new_position": new_position(pp, 0, miss)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False, float_format="%.6f")

    t1 = tab.iloc[0]
    res = {
        "field_check": fc,
        "settings": {"k": K, "decay": DECAY, "miss": MISS, "n_search": N_SEARCH, "seed_field": 1665, "seed_sim": 1670},
        "rank1": {"prior_pct": t1.prior_pct, "post1_formula_pct": t1.post1_formula_pct, "post1_sim_pct": t1.post1_sim_pct,
                  "post2_formula_pct": t1.post2_formula_pct, "post2_sim_pct": t1.post2_sim_pct,
                  "post3_formula_pct": t1.post3_formula_pct, "post3_sim_pct": t1.post3_sim_pct,
                  "post1_over_prior": t1.post1_over_prior, "new_position": int(t1.new_position_after_one_miss),
                  "rank2_after_rank1_miss_pct": float(after1.after_rank1_miss_pct[1]),
                  "others_multiplier": t1.others_multiplier_after_miss},
        "rank20": {k: float(v) for k, v in tab.iloc[-1].items()},
        "post1_over_prior_range": [float(tab.post1_over_prior.min()), float(tab.post1_over_prior.max())],
        "max_abs_gap_sim_formula_post1_pt": float((tab.post1_sim_pct - tab.post1_formula_pct).abs().max()),
        "searches_cause_missed_first_check_pct": float((first > 1).mean() * 100),
    }
    res["rank1"] = {k: float(v) for k, v in res["rank1"].items()}
    with open(RES / "a1670_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    xs = np.linspace(0, 1, 201)
    ax.plot(xs * 100, post(xs) * 100, color=BLUE, label="「ここではない」のあとに残る見込み（式）")
    ax.plot(xs * 100, xs * 100, color=GRAY, ls="--", lw=1, label="確かめる前の見込みのまま")
    ax.plot(xs * 100, xs * MISS * 100, color=ORANGE, ls=":", lw=1.5, label="確かめる前の見込み×0.2")
    ax.plot(p * 100, post(p) * 100, "o", color=BLUE, ms=4, label="20か所の候補")
    for v, off in ((p[0] * 100, (-60, 30)), (50, (20, -32)), (80, (-110, 10))):
        y = post(np.array([v / 100]))[0] * 100
        ax.annotate(f"{v:.2f}% → {y:.2f}%", (v, y), textcoords="offset points", xytext=off, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("確かめる前の見込み（%）")
    ax.set_ylabel("1回「ここではない」と出たあとの見込み（%）")
    ax.set_title("1回の「ここではない」で、見込みはどこまで下がるか（見落とし20%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1670_prior_vs_after.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(1, K + 1)
    ax.bar(x - 0.2, tab.prior_pct, width=0.4, color=LIGHT, label="確かめる前")
    ax.bar(x + 0.2, tab.post1_formula_pct, width=0.4, color=BLUE, label="1回「ここではない」のあと（式）")
    ax.plot(x + 0.2, tab.post1_sim_pct, "o", color=ORANGE, ms=4, label="同（シミュレーション10,000回）")
    for i in (0, 1, 2):
        ax.text(x[i] + 0.2, tab.post1_formula_pct[i] + 0.6, f"{tab.post1_formula_pct[i]:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xlabel("候補の順位")
    ax.set_ylabel("原因がある見込み（%）")
    ax.set_ylim(0, tab.prior_pct.max() * 1.15)
    ax.set_title("候補ごとの、確かめる前と「ここではない」のあとの見込み")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1670_by_rank.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cols = [ORANGE if r == 1 else BLUE for r in after1["rank"]]
    ax.bar(x, after1.after_rank1_miss_pct, color=cols)
    ax.plot(x, after1.prior_pct, "_", color=INK_GRAY, ms=14, mew=2, label="確かめる前の見込み")
    ax.text(1, after1.after_rank1_miss_pct[0] + 0.6, f"{after1.after_rank1_miss_pct[0]:.2f}%\n（{int(t1.new_position_after_one_miss)}番目）", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xlabel("候補の順位")
    ax.set_ylabel("原因がある見込み（%）")
    ax.set_ylim(0, after1.prior_pct.max() * 1.15)
    ax.set_title("1位の候補を1回確かめて「ここではない」と出たあとの20か所の見込み")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1670_after_rank1.png", SRC)


INK_GRAY = "#555555"

if __name__ == "__main__":
    main()
