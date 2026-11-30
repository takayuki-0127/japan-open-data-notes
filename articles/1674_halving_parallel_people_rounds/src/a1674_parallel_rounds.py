"""1674 2人・3人で同じ回に別々の版を確かめると、見つかるまでの時間は半分・3分の1になるのか、
確かめの合計の回数はどれだけ増えるのか？

企画73の共通の場（変更の履歴400件）を作り、確かめの値と照らしてから数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN

NO = 1674
FIELD_SEED = 1665          # 共通の場を作る乱数（企画の最初の記事番号）
SIM_SEED = NO              # 場面の乱数（記事番号）
N_CHANGES = 400
ROUND_MIN = 15             # 1回（1巡）：組み立て5分＋試験10分
N_SIM = 10_000
KS = [1, 2, 3]
SOURCE = "出典：架空の変更の履歴（企画73の共通の場。作成者が置いた400件、原因は同じ割合で1件、seed 1674）"


# ---------- 共通の場 ----------
def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)          # 設定の候補の手間（順位1→20）
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)  # 変更ごとの行数
    prior = 0.75 ** np.arange(20)
    prior = prior / prior.sum()
    return cost, lines, prior


def quantile(values, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(values))
    n = len(s)
    idx = int(np.ceil(round(q * n, 9))) - 1
    return s[max(idx, 0)].item()


def linear_checks(cause, n):
    """1件ずつ：新しい方から版 n-1, n-2, ... 。初めて良い版 v で原因 v+1。版1まで悪ければ原因1"""
    k = 0
    for v in range(n - 1, 0, -1):
        k += 1
        if v < cause:
            return k
    return k


def search(cause, n, k):
    """k 人で同じ回に k 個の版を確かめる。k=1 は共通の場の半分ずつの探し方と同じ。
    返り値：巡の数、確かめの合計、各巡で確かめた版の数のリスト"""
    lo, hi = 0, n
    rounds, checks, per_round = 0, 0, []
    while hi - lo > 1:
        vs = sorted({lo + ((hi - lo) * j) // (k + 1) for j in range(1, k + 1)})
        vs = [v for v in vs if lo + 1 <= v <= hi - 1]
        rounds += 1
        checks += len(vs)
        per_round.append(len(vs))
        goods = [v for v in vs if v < cause]
        bads = [v for v in vs if v >= cause]
        if goods:
            lo = max(goods)
        if bads:
            hi = min(bads)
    assert hi == cause
    return rounds, checks, per_round


def field_check():
    cost, lines, prior = build_field()
    lin400 = np.mean([linear_checks(c, 400) for c in range(1, 401)])
    bis400 = [search(c, 400, 1)[0] for c in range(1, 401)]
    bis800 = [search(c, 800, 1)[0] for c in range(1, 801)]
    out = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "prior_rank1_pct": float(prior[0] * 100), "prior_rank2_pct": float(prior[1] * 100),
        "lines_min": int(lines.min()), "lines_max": int(lines.max()),
        "lines_median_np": float(np.median(lines)), "lines_median_rule": quantile(lines, 0.5),
        "lines_sum": int(lines.sum()),
        "linear_mean_400": float(lin400), "halving_mean_400": float(np.mean(bis400)),
        "halving_min_400": int(min(bis400)), "halving_max_400": int(max(bis400)),
        "halving_mean_800": float(np.mean(bis800)),
    }
    expect = {"cost_sum": 285, "linear_mean_400": 200.4975, "halving_mean_400": 8.72,
              "halving_min_400": 8, "halving_max_400": 9, "halving_mean_800": 9.72,
              "lines_min": 1, "lines_max": 281, "lines_sum": 14411}
    exp_cost = [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29]
    ok = all(abs(out[key] - v) < 1e-9 for key, v in expect.items()) and out["cost"] == exp_cost \
        and round(out["prior_rank1_pct"], 2) == 25.08 and round(out["prior_rank2_pct"], 2) == 18.81 \
        and out["lines_median_rule"] == 23
    out["matches_common_field"] = bool(ok)
    return out


def exact_table(n, k):
    rows = []
    for c in range(1, n + 1):
        r, ch, _ = search(c, n, k)
        rows.append((c, r, ch))
    return pd.DataFrame(rows, columns=["cause", "rounds", "checks"])


def summarize(r, ch):
    return {
        "rounds_mean": float(np.mean(r)), "rounds_min": int(np.min(r)), "rounds_max": int(np.max(r)),
        "rounds_q10": quantile(r, 0.1), "rounds_q50": quantile(r, 0.5), "rounds_q90": quantile(r, 0.9),
        "time_min_mean": float(np.mean(r) * ROUND_MIN),
        "time_min_q90": quantile(r, 0.9) * ROUND_MIN, "time_min_max": int(np.max(r)) * ROUND_MIN,
        "checks_mean": float(np.mean(ch)), "checks_min": int(np.min(ch)), "checks_max": int(np.max(ch)),
        "person_min_mean": float(np.mean(ch) * ROUND_MIN),
    }


def main():
    t0 = time.time()
    fc = field_check()
    print("field check:", fc["matches_common_field"], fc)

    # ---- 式どおり（原因1〜400 を全部たどる） ----
    exact = {}
    per_cause = None
    for k in KS:
        df = exact_table(N_CHANGES, k)
        exact[k] = summarize(df.rounds.values, df.checks.values)
        exact[k]["parts_log_rounds"] = float(np.log(N_CHANGES) / np.log(k + 1))   # (k+1) を底にした400の対数
        exact[k]["min_possible_max_rounds"] = int(np.ceil(np.log(N_CHANGES) / np.log(k + 1) - 1e-12))
        df = df.rename(columns={"rounds": f"rounds_k{k}", "checks": f"checks_k{k}"})
        per_cause = df if per_cause is None else per_cause.merge(df, on="cause")
    per_cause.to_csv(DATA / "per_cause.csv", index=False)
    base = exact[1]
    for k in KS:
        exact[k]["time_ratio_vs_1"] = exact[k]["time_min_mean"] / base["time_min_mean"]
        exact[k]["checks_ratio_vs_1"] = exact[k]["checks_mean"] / base["checks_mean"]
        exact[k]["time_ratio_if_divided"] = 1 / k
        exact[k]["time_min_if_divided"] = base["time_min_mean"] / k
        exact[k]["idle_person_rounds_mean"] = k * exact[k]["rounds_mean"] - exact[k]["checks_mean"]
        exact[k]["time_ratio_log_formula"] = float(np.log(2) / np.log(k + 1))   # 2を底の回数÷(k+1)を底の回数

    # ---- シミュレーション（原因を同じ割合で10,000回） ----
    rng = np.random.default_rng(SIM_SEED)
    causes = rng.integers(1, N_CHANGES + 1, size=N_SIM)
    sim = {}
    rows = []
    for k in KS:
        rr, cc, idle = [], [], 0
        for c in causes:
            r, ch, pr = search(int(c), N_CHANGES, k)
            rr.append(r); cc.append(ch)
            idle += sum(k - x for x in pr)
        sim[k] = summarize(rr, cc)
        sim[k]["idle_person_rounds_mean"] = idle / N_SIM   # 版が足りず手の空いた人×巡
        rows.append(pd.DataFrame({"sim": np.arange(1, N_SIM + 1), "k": k, "cause": causes,
                                  "rounds": rr, "checks": cc}))
    pd.concat(rows).to_csv(DATA / "sim_searches.csv", index=False)

    # 巡の数の分布（式どおり）
    dist = []
    for k in KS:
        vc = per_cause[f"rounds_k{k}"].value_counts().sort_index()
        for r, cnt in vc.items():
            dist.append({"k": k, "rounds": int(r), "causes": int(cnt), "share_pct": cnt * 100 / N_CHANGES})
    dist = pd.DataFrame(dist)
    dist.to_csv(RES / "rounds_dist.csv", index=False)

    # ---- 確かめ：件数と人数を変える（式どおり） ----
    grid = []
    for n in [100, 200, 400, 800, 1600]:
        r1 = None
        for k in [1, 2, 3, 4, 5]:
            df = exact_table(n, k)
            s = summarize(df.rounds.values, df.checks.values)
            if k == 1:
                r1 = s
            grid.append({"n_changes": n, "k": k, "rounds_mean": s["rounds_mean"], "rounds_max": s["rounds_max"],
                         "time_min_mean": s["time_min_mean"], "checks_mean": s["checks_mean"],
                         "time_ratio_vs_1": s["rounds_mean"] / r1["rounds_mean"],
                         "checks_ratio_vs_1": s["checks_mean"] / r1["checks_mean"],
                         "time_ratio_if_divided": 1 / k,
                         "time_ratio_log_formula": float(np.log(2) / np.log(k + 1)),
                         "log_rounds": float(np.log(n) / np.log(k + 1))})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "robust_n_k.csv", index=False)

    summary = pd.DataFrame([{"k": k, **{f"exact_{a}": b for a, b in exact[k].items()},
                             **{f"sim_{a}": b for a, b in sim[k].items()}} for k in KS])
    summary.to_csv(RES / "by_people.csv", index=False)

    out = {"no": NO, "field_check": fc, "n_changes": N_CHANGES, "round_min": ROUND_MIN, "n_sim": N_SIM,
           "exact": {str(k): v for k, v in exact.items()}, "sim": {str(k): v for k, v in sim.items()},
           "robust_ratio_range": {
               str(k): {"time_ratio_min": float(grid[grid.k == k].time_ratio_vs_1.min()),
                        "time_ratio_max": float(grid[grid.k == k].time_ratio_vs_1.max()),
                        "checks_ratio_min": float(grid[grid.k == k].checks_ratio_vs_1.min()),
                        "checks_ratio_max": float(grid[grid.k == k].checks_ratio_vs_1.max())}
               for k in [2, 3, 4, 5]},
           }

    # ---- 図1：見つかるまでの時間（平均）と「人数で割った」見込み ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(KS))
    t = [exact[k]["time_min_mean"] for k in KS]
    div = [base["time_min_mean"] / k for k in KS]
    ax.bar(x - 0.18, t, width=0.36, color=BLUE, label="実際の平均（式どおり）")
    ax.bar(x + 0.18, div, width=0.36, color=GRAY, label="1人の時間÷人数")
    for i in range(len(KS)):
        ax.text(x[i] - 0.18, t[i] + 2, f"{t[i]:.1f}分", ha="center", fontsize=9, color=INK)
        ax.text(x[i] + 0.18, div[i] + 2, f"{div[i]:.1f}分", ha="center", fontsize=9, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}人" for k in KS])
    ax.set_ylim(0, max(t) * 1.18)
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_title("2人・3人にしても、時間は半分・3分の1まで縮まない")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1674_time_by_people.png", SOURCE)

    # ---- 図2：確かめの合計の回数 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    c = [exact[k]["checks_mean"] for k in KS]
    ax.bar(x, c, width=0.5, color=ORANGE)
    for i in range(len(KS)):
        ax.text(x[i], c[i] + 0.2, f"{c[i]:.3f}回", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}人" for k in KS])
    ax.set_ylim(0, max(c) * 1.18)
    ax.set_ylabel("確かめの合計の回数の平均（回）")
    ax.set_title("人数を増やすと、確かめの合計は増える（400件、式どおり）")
    save(fig, "a1674_checks_by_people.png", SOURCE)

    # ---- 図3：件数ごとの巡の数 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = {1: BLUE, 2: ORANGE, 3: GREEN, 4: GRAY, 5: INK}
    for k in [1, 2, 3, 4, 5]:
        g = grid[grid.k == k]
        ax.plot(g.n_changes, g.rounds_mean, marker="o", color=cols[k], label=f"{k}人")
    ax.set_xscale("log", base=2)
    ax.set_xticks([100, 200, 400, 800, 1600]); ax.set_xticklabels(["100", "200", "400", "800", "1,600"])
    ax.set_ylim(0, grid.rounds_mean.max() * 1.15)
    ax.set_xlabel("変更の件数（目盛りは2倍ずつ）")
    ax.set_ylabel("巡の数の平均（回）")
    ax.set_title("件数が2倍になると、どの人数でも巡は少しずつしか増えない")
    ax.legend(frameon=False, ncol=5, loc="lower right", fontsize=9)
    save(fig, "a1674_rounds_by_n.png", SOURCE)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1674_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
