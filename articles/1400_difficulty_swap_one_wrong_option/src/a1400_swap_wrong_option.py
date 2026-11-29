"""1400 同じことを聞く問題で、誤りの選択肢を1つだけ紛らわしいものに入れかえると、正答率は何ポイント動くのか？（架空のデータ）

作成者が置いた架空のC社の社内クイズ大会の4択の問題。
答える人の力 θ は平均0・標準偏差1の左右対称の山の形の乱数。答えを知っている確率＝1/(1+exp(−1.7(θ−b)))。b は知っている人の割合の平均（基本0.5）に合わせて決めた。
知らない人は、選択肢の引き寄せの重みに比例して選ぶ。正答1・誤りA 1・誤りB 1・誤りC（入れかえる前 0.15）。
入れかえたあとは誤りC を紛らわしいもの（重み w。基本2）にする。
知っている人も、紛らわしい選択肢があると割合 m で引きずられると置いた（基本0）。
本当の正答率：入れかえ前＝K＋(1−K)×1/3.15、入れかえ後＝K(1−m)＋(1−K)×1/(3＋w)（式どおり）。差は (1−K)(1/(3＋w)−1/3.15)−Km。
見分ける力：力の上位3割と下位3割の正答率の差（作成者が置いた力で分けた）。
試し：同じ回に、答える人をくじで半分ずつ入れかえ前と後に分け（基本300人ずつ）、正答率の差を数える。
確かめ：K 3通り × w 3通り × 人数 3通り × m 3通りの81通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1400
SRC = "架空のC社のクイズ大会の4択（作成者が置いた力・知っている割合・選択肢の引き寄せからの乱数、seed 1400）"
W_OLD, W_BASE, K_BASE, N_BASE = 0.15, 2.0, 0.5, 300
REPS, GRID_REPS = 4000, 4000
TH = np.linspace(-6, 6, 2401)
WTH = np.exp(-TH ** 2 / 2); WTH /= WTH.sum()
Q30, Q70 = -0.5244005127080407, 0.5244005127080407  # 下位3割・上位3割の境（左右対称の山の形の30%点）


def r(x, d=4):
    return round(float(x), d) + 0.0


def logi(x):
    return 1 / (1 + np.exp(-x))


def b_for(K):
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = (lo + hi) / 2
        k = (logi(1.7 * (TH - mid)) * WTH).sum()
        lo, hi = (mid, hi) if k > K else (lo, mid)
    return (lo + hi) / 2


def probs(th, b, w, m, new):
    k = logi(1.7 * (th - b))
    S = 3 + w
    pc = k * (1 - (m if new else 0)) + (1 - k) / S
    pnew = (k * m if new else 0) + (1 - k) * w / S
    return pc, pnew


def true_vals(K, w, m):
    b = b_for(K)
    out = {}
    for tag, ww, new in [("before", W_OLD, False), ("after", w, True)]:
        pc, pn = probs(TH, b, ww, m, new)
        top = TH >= Q70; bot = TH <= Q30
        out[f"p_{tag}"] = (pc * WTH).sum()
        out[f"option_c_{tag}"] = (pn * WTH).sum()
        out[f"disc_{tag}"] = (pc * WTH)[top].sum() / WTH[top].sum() - (pc * WTH)[bot].sum() / WTH[bot].sum()
    out["diff"] = out["p_after"] - out["p_before"]
    out["formula_diff"] = (1 - K) * (1 / (3 + w) - 1 / (3 + W_OLD)) - K * m
    out["b"] = b
    return out


def sim_people(rng, K, w, m, n, reps):
    b = b_for(K)
    th = rng.normal(0, 1, (reps, 2 * n))
    after = np.zeros((reps, 2 * n), bool)
    for i in range(reps):
        after[i, rng.permutation(2 * n)[:n]] = True
    pcA, _ = probs(th, b, W_OLD, m, False)
    pcB, _ = probs(th, b, w, m, True)
    pc = np.where(after, pcB, pcA)
    x = rng.random((reps, 2 * n)) < pc
    pa = (x & after).sum(1) / n
    pb = (x & ~after).sum(1) / n
    d = pa - pb
    # 見分ける力（各組の中の力の上位3割−下位3割）
    disc = {}
    for tag, msk in [("after", after), ("before", ~after)]:
        dd = []
        for i in range(reps):
            t, xx = th[i][msk[i]], x[i][msk[i]]
            q3, q7 = np.quantile(t, [0.3, 0.7])
            dd.append(xx[t >= q7].mean() - xx[t <= q3].mean())
        disc[tag] = np.array(dd)
    return d, pa, pb, disc, th[0], x[0], after[0]


def main():
    t0 = time.time()
    tv = true_vals(K_BASE, W_BASE, 0.0)
    rng = np.random.default_rng([SEED, 1])
    d, pa, pb, disc, th0, x0, af0 = sim_people(rng, K_BASE, W_BASE, 0.0, N_BASE, REPS)
    pd.DataFrame({"person": np.arange(1, 2 * N_BASE + 1), "version": np.where(af0, "after", "before"),
                  "ability": np.round(th0, 4), "correct": x0.astype(int)}).to_csv(DATA / "one_round_600.csv", index=False)
    pd.DataFrame({"rep": np.arange(1, REPS + 1), "p_before": np.round(pb, 4), "p_after": np.round(pa, 4), "diff": np.round(d, 4),
                  "disc_before": np.round(disc["before"], 4), "disc_after": np.round(disc["after"], 4)}).to_csv(RES / "base_reps.csv", index=False)
    base = {"true": {k: r(v) for k, v in tv.items()},
            "true_points": {"p_before": r(tv["p_before"] * 100, 2), "p_after": r(tv["p_after"] * 100, 2), "diff": r(tv["diff"] * 100, 2),
                            "option_c_before": r(tv["option_c_before"] * 100, 2), "option_c_after": r(tv["option_c_after"] * 100, 2)},
            "sim_300_each": {"diff_mean_points": r(d.mean() * 100, 2), "diff_p2_5_points": r(np.quantile(d, 0.025) * 100, 2), "diff_p97_5_points": r(np.quantile(d, 0.975) * 100, 2),
                             "share_no_drop": r((d >= 0).mean()), "share_off_by_5pt": r((np.abs(d - tv["diff"]) > 0.05).mean()),
                             "p_before_mean_pct": r(pb.mean() * 100, 2), "p_after_mean_pct": r(pa.mean() * 100, 2),
                             "disc_before_mean": r(disc["before"].mean()), "disc_after_mean": r(disc["after"].mean()),
                             "share_disc_up": r((disc["after"] > disc["before"]).mean())}}

    # 重みごと（K=0.5、m=0）
    wrows = []
    for w in [0.15, 0.5, 1.0, 2.0, 3.0, 5.0]:
        t = true_vals(K_BASE, w, 0.0)
        wrows.append({"weight_new": w, "guess_correct_after": r(1 / (3 + w)), "p_before": r(t["p_before"]), "p_after": r(t["p_after"]),
                      "diff_points": r(t["diff"] * 100, 2), "option_c_after": r(t["option_c_after"]),
                      "disc_before": r(t["disc_before"]), "disc_after": r(t["disc_after"])})
    wdf = pd.DataFrame(wrows); wdf.to_csv(RES / "by_weight.csv", index=False)
    # 知っている割合ごと（w=2）
    krows = []
    for K in [0.2, 0.35, 0.5, 0.65, 0.8]:
        for m in [0.0, 0.05]:
            t = true_vals(K, W_BASE, m)
            krows.append({"known_share": K, "misled": m, "p_before": r(t["p_before"]), "p_after": r(t["p_after"]),
                          "diff_points": r(t["diff"] * 100, 2), "formula_diff_points": r(t["formula_diff"] * 100, 2),
                          "disc_before": r(t["disc_before"]), "disc_after": r(t["disc_after"])})
    kdf = pd.DataFrame(krows); kdf.to_csv(RES / "by_known.csv", index=False)

    # 確かめ：81通り（くじで分けた2組の正答の数は二項の乱数で作る。人ごとの正解の確率の平均が本当の正答率なので、作りどおり同じ）
    grid = []
    gi = 0
    for K in [0.2, 0.5, 0.8]:
        for w in [0.5, 2.0, 5.0]:
            for m in [0.0, 0.05, 0.1]:
                t = true_vals(K, w, m)
                for n in [50, 300, 1000]:
                    gi += 1
                    g = np.random.default_rng([SEED, 3, gi])
                    dd = g.binomial(n, t["p_after"], GRID_REPS) / n - g.binomial(n, t["p_before"], GRID_REPS) / n
                    grid.append({"known_share": K, "weight_new": w, "misled": m, "people_each": n,
                                 "true_diff_points": r(t["diff"] * 100, 2), "formula_diff_points": r(t["formula_diff"] * 100, 2),
                                 "sim_diff_mean_points": r(dd.mean() * 100, 2),
                                 "sim_p2_5_points": r(np.quantile(dd, 0.025) * 100, 2), "sim_p97_5_points": r(np.quantile(dd, 0.975) * 100, 2),
                                 "share_no_drop": r((dd >= 0).mean()),
                                 "disc_before": r(t["disc_before"]), "disc_after": r(t["disc_after"])})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    g1 = grid.drop_duplicates(["known_share", "weight_new", "misled"])
    out = {"setting": {"weight_before": W_OLD, "weight_after_base": W_BASE, "known_share_base": K_BASE, "people_each_base": N_BASE,
                       "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED},
           "base": base,
           "max_abs_formula_vs_integral_points": r(max(abs(grid.true_diff_points - grid.formula_diff_points)), 4),
           "grid_summary": {
               "true_diff_points_min_max": [r(g1.true_diff_points.min(), 2), r(g1.true_diff_points.max(), 2)],
               "true_diff_m0_min_max": [r(g1[g1.misled == 0].true_diff_points.min(), 2), r(g1[g1.misled == 0].true_diff_points.max(), 2)],
               "share_no_drop_by_people": grid.groupby("people_each").share_no_drop.agg(["min", "max"]).round(4).reset_index().to_dict(orient="records"),
               "share_no_drop_n50_K08_w05_m0": r(grid[(grid.people_each == 50) & (grid.known_share == 0.8) & (grid.weight_new == 0.5) & (grid.misled == 0)].share_no_drop.iloc[0]),
               "width_95_by_people_base": {int(n): r(row.sim_p97_5_points - row.sim_p2_5_points, 2) for n, row in grid[(grid.known_share == 0.5) & (grid.weight_new == 2.0) & (grid.misled == 0)].set_index("people_each").iterrows()},
               "disc_up_cells": int((g1.disc_after > g1.disc_before).sum()), "cells_27": int(len(g1)),
               "disc_change_min_max": [r((g1.disc_after - g1.disc_before).min()), r((g1.disc_after - g1.disc_before).max())],
               "cells": int(len(grid))}}
    with open(RES / "a1400_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：重みごとの本当の正答率
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    xs = np.arange(len(wdf))
    ax.bar(xs, wdf.p_after * 100, color=BLUE, width=0.6, label="入れかえたあと")
    ax.axhline(wdf.p_before.iloc[0] * 100, color=ORANGE, ls="--", lw=1.2, label=f"入れかえる前 {wdf.p_before.iloc[0] * 100:.2f}%")
    for i, row in wdf.iterrows():
        ax.text(i, row.p_after * 100 - 2, f"{row.p_after * 100:.2f}%\n（{row.diff_points:+.2f}）", ha="center", va="top", fontsize=8, color="white")
    ax.set_xticks(xs, [f"{w:g}" for w in wdf.weight_new])
    ax.set_xlabel("入れかえた誤りの選択肢の引き寄せの重み（正答・ほかの誤りは1）")
    ax.set_ylabel("本当の正答率（%）")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("知っている人が5割の問題：誤りを1つ入れかえるだけで正答率は動く（式どおり）", fontsize=10.5)
    save(fig, "a1400_by_weight.png", SRC + "。知っている人は引きずられないと置いた。括弧は入れかえる前からのポイント")

    # 図2：知っている割合ごと
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for m, c in [(0.0, BLUE), (0.05, ORANGE)]:
        sub = kdf[kdf.misled == m]
        ax.bar(np.arange(len(sub)) + (-0.2 if m == 0 else 0.2), -sub.diff_points, 0.38, color=c, label=f"知っている人が引きずられる割合 {m:g}")
        for i, v in enumerate(sub.diff_points):
            ax.text(i + (-0.2 if m == 0 else 0.2), -v + 0.3, f"{-v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(5), [f"{k:g}" for k in kdf.known_share.unique()])
    ax.set_xlabel("答えを知っている人の割合")
    ax.set_ylabel("正答率の下がり（ポイント）")
    ax.set_ylim(0, 14)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("知らない人が多い問題ほど大きく下がった（重み0.15→2、式どおり）", fontsize=10.5)
    save(fig, "a1400_by_known.png", SRC)

    # 図3：試しの振れ
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    sub = grid[(grid.known_share == 0.5) & (grid.misled == 0)]
    for j, (w, c) in enumerate([(0.5, LIGHT), (2.0, BLUE), (5.0, ORANGE)]):
        s2 = sub[sub.weight_new == w]
        xs = np.arange(3) + (j - 1) * 0.22
        ax.errorbar(xs, s2.sim_diff_mean_points, yerr=[s2.sim_diff_mean_points - s2.sim_p2_5_points, s2.sim_p97_5_points - s2.sim_diff_mean_points],
                    fmt="o", color=c, capsize=3, ms=4, label=f"重み{w:g}（本当{s2.true_diff_points.iloc[0]:+.2f}）")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(3), ["50人ずつ", "300人ずつ", "1,000人ずつ"])
    ax.set_ylabel("2組の正答率の差（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("くじで分けた2組で試すと、50人ずつでは95%の幅がどれも0をまたいだ（点は平均、ひげは95%）", fontsize=10)
    save(fig, "a1400_trial_noise.png", SRC + "。知っている人5割、引きずられ0、各4,000回")
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
