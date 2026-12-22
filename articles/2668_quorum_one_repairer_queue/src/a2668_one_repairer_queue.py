"""2668 直す人が1人しかおらず2台目の止まりは順番を待つ決まりでは、3台の全体が止まる割合は、すぐ直せる見込みよりどれだけ増えるのか？（台の多数決）

企画156の共通の場の作り（3台・1%・直すまで平均120分・ばらつき係数1・1年を10,000回）で、直す人を1人にする：
sim_one_repairer(2668, n=3)（止まった順に直す。直し始めは直す人が空いてから。どの年も3台とも動いた状態で始める）。
すぐ直せる見込み＝台が独立のときの式 3p²−2p³（0.0298%）と、共通の場（seed 2661）の M1〜M3。
確かめ：5台（sim_one_repairer(266801, years=2000, n=5)）、直す時間のばらつき係数0（seed 2668）、場を作り直す（seed 266801〜266805）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, sim_one_repairer, down_frac, formula_down, down_thr,
                    field_check, FIELD_EXPECTED, q_inv, round_half_up, repair_params, n_cycles, rnd,
                    T_YEAR, P_DOWN, REPAIR_MEAN, REPAIR_CV, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2668
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場の作り（3台・1%・直すまで平均120分）、直す人1人は乱数 seed 2668、すぐ直せる場は seed 2661"
R = round_half_up


def repair_draws(seed, years, n, p=P_DOWN, mean=REPAIR_MEAN, cv=REPAIR_CV, T=T_YEAR):
    """sim_one_repairer と同じ順で乱数を引き直し、k 番目の止まりの直す時間（待ちを入れない）を返す"""
    rng = np.random.default_rng(seed)
    mu, s = repair_params(mean, cv)
    mtbf = mean * (1 - p) / p
    K = n_cycles(p, mean, T)
    rng.exponential(mtbf, (years, n, K))
    z = rng.standard_normal((years, n, K))
    return np.maximum(1, rnd(np.exp(mu + s * z) if cv > 0 else np.full_like(z, mean))).astype(np.int64)


def summ(G, n=3, seed=None, cv=REPAIR_CV):
    r = system_stats(count_sweep(G), down_thr(n))
    m, ep = r["minutes"], r["ep_len"]
    out = {"min_mean": R(m.mean(), 4), "frac_pct": R(r["frac"] * 100, 6), "count_mean": R(r["count"].mean(), 4),
           "ep_len_mean": R(ep.mean(), 4), "ep_len_med": float(q_inv(ep, .5)), "ep_len_p90": float(q_inv(ep, .9)),
           "ep_len_p99": float(q_inv(ep, .99)), "zero_years_pct": R((m == 0).mean() * 100, 2),
           "min_p50": float(q_inv(m, .5)), "min_p90": float(q_inv(m, .9)), "min_p99": float(q_inv(m, .99)),
           "machine_down_frac_pct": [R(x * 100, 4) for x in down_frac(G)],
           "machine_down_frac_mean_pct": R(down_frac(G).mean() * 100, 4)}
    ok = (G["end"] > G["start"]) & (G["end"] < G["T"])
    L = (G["end"] - G["start"])[ok]
    out["stop_len_mean"] = R(L.mean(), 4)
    if seed is not None:
        D = repair_draws(seed, G["start"].shape[0], n, cv=cv)            # years×n×K（G は K＋1 列、最後の列は使われない）
        K = D.shape[2]
        okk = ok[:, :, :K]
        wait = ((G["end"][:, :, :K] - G["start"][:, :, :K]) - D)[okk]
        out["wait_mean"] = R(wait.mean(), 4)
        out["waited_share_pct"] = R((wait > 0).mean() * 100, 2)
        out["wait_mean_if_waited"] = R(wait[wait > 0].mean(), 4)
    return r, out


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F3 = take(F, range(3))
    del F
    r_ind, s_ind = summ(F3)
    del F3
    G = sim_one_repairer(NO, n=3)
    r_one, s_one = summ(G, seed=NO)
    del G
    f3 = formula_down(3, P_DOWN)
    out["main"] = {"one_repairer": s_one, "independent_common_field": s_ind,
                   "formula_pct": R(f3 * 100, 6), "formula_min": R(f3 * T_YEAR, 4),
                   "ratio_vs_formula": R(r_one["frac"] / f3, 4), "ratio_vs_common": R(r_one["frac"] / r_ind["frac"], 4),
                   "extra_min_vs_formula": R(r_one["minutes"].mean() - f3 * T_YEAR, 4),
                   "extra_min_vs_common": R(r_one["minutes"].mean() - r_ind["minutes"].mean(), 4),
                   "count_ratio_vs_common": R(r_one["count"].mean() / r_ind["count"].mean(), 4),
                   "ep_mean_ratio_vs_common": R(r_one["ep_len"].mean() / r_ind["ep_len"].mean(), 4)}
    # 確かめ：直す時間のばらつき係数0（同じ seed 2668）
    G = sim_one_repairer(NO, n=3, cv=0.0)
    r0, s0 = summ(G, seed=NO, cv=0.0)
    del G
    out["cv0"] = dict(s0, ratio_vs_formula=R(r0["frac"] / f3, 4))
    # 確かめ：5台（2,000年）
    G = sim_one_repairer(266801, years=2000, n=5)
    r5, s5 = summ(G, n=5)
    del G
    f5 = formula_down(5, P_DOWN)
    out["n5_2000y"] = dict(s5, formula_min=R(f5 * T_YEAR, 4), ratio_vs_formula=R(r5["frac"] / f5, 4))
    # 確かめ：場を作り直す
    reseed = []
    for sd in [NO * 100 + k for k in range(1, 6)]:
        G = sim_one_repairer(sd, n=3)
        r, s = summ(G)
        del G
        reseed.append({"seed": sd, "min_mean": s["min_mean"], "frac_pct": s["frac_pct"], "ratio_vs_formula": R(r["frac"] / f3, 4),
                       "count_mean": s["count_mean"], "ep_len_mean": s["ep_len_mean"], "machine_down_frac_mean_pct": s["machine_down_frac_mean_pct"]})
    out["reseed"] = reseed
    out["reseed_range"] = {k: [min(x[k] for x in reseed), max(x[k] for x in reseed)] for k in reseed[0] if k != "seed"}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["min_mean", "frac_pct", "count_mean", "ep_len_mean", "ep_len_med", "ep_len_p90", "ep_len_p99", "zero_years_pct",
            "min_p90", "min_p99", "machine_down_frac_mean_pct", "stop_len_mean"]
    with open(RES / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case"] + keys)
        for name, s in [("one_repairer_seed2668", s_one), ("independent_common_seed2661", s_ind),
                        ("one_repairer_cv0_seed2668", s0), ("one_repairer_n5_2000y_seed266801", s5)]:
            w.writerow([name] + [s[k] for k in keys])
    with open(RES / "reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(reseed[0].keys()))
        for x in reseed:
            w.writerow(list(x.values()))
    edges = np.arange(0, 1210, 10)
    with open(DATA / "ep_len_hist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from_min", "to_min", "independent_common", "one_repairer"])
        h1 = np.histogram(np.minimum(r_ind["ep_len"], edges[-1] - 1), edges)[0]
        h2 = np.histogram(np.minimum(r_one["ep_len"], edges[-1] - 1), edges)[0]
        for i in range(len(edges) - 1):
            w.writerow([int(edges[i]), int(edges[i + 1]), int(h1[i]), int(h2[i])])
    with open(DATA / "yearly_minutes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "independent_common", "one_repairer"])
        for i in range(len(r_one["minutes"])):
            w.writerow([i + 1, int(r_ind["minutes"][i]), int(r_one["minutes"][i])])

    # 図1：全体が止まった分（1年の平均）
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    vals = [out["main"]["formula_min"], s_ind["min_mean"], s_one["min_mean"]]
    labs = ["すぐ直せる（台が独立の式）", "すぐ直せる（共通の場で数えた値）", "直す人1人（順番を待つ）"]
    ax.barh(range(3), vals, color=[GRAY, LIGHT, ORANGE], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 5, i, f"{v:,.2f}分", va="center", fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(labs, fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("3台の全体が止まった分（1年の平均、分）")
    ax.set_title(f"直す人が1人だと、全体が止まる分は式の{out['main']['ratio_vs_formula']:.3f}倍")
    save(fig, f"a{NO}_minutes.png", SRC, y=-0.05)

    # 図2：1回の長さ（その長さ以上の割合）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for e, lab, col in ((r_ind["ep_len"], f"すぐ直せる（共通の場）：平均{s_ind['ep_len_mean']:.2f}分", BLUE),
                        (r_one["ep_len"], f"直す人1人：平均{s_one['ep_len_mean']:.2f}分", ORANGE)):
        e = np.sort(e)
        xs = np.unique(e)
        ys = 1 - np.searchsorted(e, xs, side="left") / len(e)
        ax.step(xs, ys * 100, where="post", color=col, label=lab)
    ax.set_yscale("log"); ax.set_xlim(0, 1000); ax.set_ylim(0.009, 110)
    ax.set_xlabel("全体が止まった1回の長さ（分）"); ax.set_ylabel("その長さ以上の回の割合（%、対数）")
    ax.set_title("回数はほぼ同じで、1回の長さが延びる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_ep_len_ccdf.png", SRC)

    # 図3：回数と1回の長さの平均・1台の止まっている割合
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 3.6))
    items = [("count_mean", "全体の止まりの回数（1年）", "{:.3f}回"), ("ep_len_mean", "1回の長さの平均（分）", "{:.2f}分"),
             ("machine_down_frac_mean_pct", "1台の止まっている割合（%）", "{:.4f}%")]
    for ax, (k, ttl, fmt) in zip(axs, items):
        v = [s_ind[k], s_one[k]]
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.6)
        for i, y in enumerate(v):
            ax.text(i, y * 1.02, fmt.format(y), ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["すぐ直せる", "直す人1人"], fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.2); ax.set_title(ttl, fontsize=10.5)
    fig.tight_layout()
    save(fig, f"a{NO}_count_len_machine.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "cv0", "n5_2000y", "reseed_range")}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"])
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
