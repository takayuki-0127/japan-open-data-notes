"""1398 部分点のある問題の「正答率」を、満点の人の割合で出すか、平均の得点の割合で出すかで、問題の難しさの順番はどれだけ違うのか？（架空のデータ）

作成者が置いた架空のA社の業務知識の確認テスト（手順を書く問題20問、部分点あり）。
答える人の力 θ は平均0・標準偏差1の左右対称の山の形の乱数。
問題 j の満点は K_j 点（基本：2・3・4・5点が5問ずつ）。k 点以上を取る確率＝1/(1+exp(−1.7(θ−t_jk)))、t_jk は段ごとの難しさ。
段ごとの難しさ＝問題の位置 b_j ＋ 段の開き s_j ×（k −（K_j＋1）/2）。b_j は平均0・標準偏差0.8、s_j は 0.1〜1.5 の一様な乱数 × 開きの倍率（基本1）。
開きが大きい問題は「部分点は取りやすいが満点は取りにくい」、小さい問題は「取れるか取れないか」に近い。
3つの数え方：①満点の人の割合、②平均の得点÷満点、③1点以上の人の割合。低いほど難しいとして順位を付ける。
本当の値：力の分布で積分した値（たくさんの人で数えたときの値）。観測：500人の答え。
確かめ：開きの倍率4通り × 満点の組4通り × 人数3通り（50・500・2,000人）の48通り。開き0、満点がすべて1点なら①②は同じ（作りどおり）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1398
SRC = "架空のA社の確認テスト（作成者が置いた力・段ごとの難しさからの乱数、seed 1398）"
NI, NP = 20, 500
REPS, GRID_REPS = 1000, 100
TH = np.linspace(-6, 6, 241)
WTH = np.exp(-TH ** 2 / 2); WTH /= WTH.sum()
KS_BASE = np.repeat([2, 3, 4, 5], 5)
KSETS = {"すべて1点": np.ones(NI, int), "すべて2点": np.full(NI, 2), "2〜5点": KS_BASE, "すべて5点": np.full(NI, 5)}


def r(x, d=4):
    return round(float(x), d)


def logi(x):
    return 1 / (1 + np.exp(-x))


def items(rng, ks, scale):
    b = rng.normal(0, 0.8, NI)
    s = rng.uniform(0.1, 1.5, NI) * scale
    kmax = ks.max()
    t = np.full((NI, kmax), np.inf)
    for j in range(NI):
        k = np.arange(1, ks[j] + 1)
        t[j, :ks[j]] = b[j] + s[j] * (k - (ks[j] + 1) / 2)
    return t, s


def true_vals(t, ks):
    # P(X>=k | θ) を積分
    ge = logi(1.7 * (TH[None, None, :] - t[:, :, None]))  # (問, 段, θ)
    ge = np.where(np.isfinite(t)[:, :, None], ge, 0.0)
    full = (ge[np.arange(NI), ks - 1, :] * WTH).sum(1)
    mean = (ge.sum(1) * WTH).sum(1) / ks
    one = (ge[:, 0, :] * WTH).sum(1)
    return full, mean, one


def answer(rng, t, ks, n):
    th = rng.normal(0, 1, n)
    ge = logi(1.7 * (th[:, None, None] - t[None, :, :]))
    u = rng.random((n, NI, 1))
    x = (u < ge).sum(2)  # 1つの一様乱数で k 点以上の確率を比べる（段は単調）
    full = (x == ks[None, :]).mean(0)
    mean = x.mean(0) / ks
    one = (x >= 1).mean(0)
    return full, mean, one, x, th


def rank_hard(v):
    # 低いほど難しい：1位がいちばん難しい
    o = np.argsort(v, kind="stable")
    rk = np.empty(len(v), int); rk[o] = np.arange(1, len(v) + 1)
    return rk


def disc(a, b):
    i, j = np.triu_indices(len(a), 1)
    da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
    return float(np.mean(da * db < 0))


def rankcorr(a, b):
    return float(np.corrcoef(rank_hard(a), rank_hard(b))[0, 1])


def compare(a, b):
    ra, rb = rank_hard(a), rank_hard(b)
    top_a, top_b = set(np.where(ra <= 5)[0]), set(np.where(rb <= 5)[0])
    return {"swap_pairs": disc(a, b), "rank_corr": rankcorr(a, b),
            "max_rank_shift": int(np.abs(ra - rb).max()), "mean_rank_shift": float(np.abs(ra - rb).mean()),
            "top5_overlap": len(top_a & top_b), "same_hardest": int(np.argmin(a) == np.argmin(b))}


def run(rng, ks, scale, n):
    t, s = items(rng, ks, scale)
    tf, tm, to = true_vals(t, ks)
    of, om, oo, x, th = answer(rng, t, ks, n)
    return t, s, (tf, tm, to), (of, om, oo), x, th


def agg(lst):
    d = pd.DataFrame(lst)
    return {k: float(d[k].mean()) for k in d.columns}


def main():
    t0 = time.time()
    # 1 基本：開き1、2〜5点、500人、1000通りのテスト
    tr_fm, ob_fm, tr_fo, ob_fm_true_fm, ob_mm_true_mm = [], [], [], [], []
    swap_dist = []
    ex = None
    for k in range(REPS):
        rng = np.random.default_rng([SEED, 1, k])
        t, s, tv, ov, x, th = run(rng, KS_BASE, 1.0, NP)
        c1 = compare(tv[0], tv[1]); tr_fm.append(c1)
        c2 = compare(ov[0], ov[1]); ob_fm.append(c2)
        tr_fo.append(compare(tv[0], tv[2]))
        ob_fm_true_fm.append(compare(ov[0], tv[0]))
        ob_mm_true_mm.append(compare(ov[1], tv[1]))
        swap_dist.append({"rep": k + 1, "true_swap_pairs": c1["swap_pairs"], "obs_swap_pairs": c2["swap_pairs"],
                          "true_top5_overlap": c1["top5_overlap"], "obs_top5_overlap": c2["top5_overlap"],
                          "true_max_rank_shift": c1["max_rank_shift"]})
        if k == 0:
            ex = (t, s, tv, ov, x, th)
    sd = pd.DataFrame(swap_dist)
    sd.to_csv(RES / "by_test.csv", index=False)

    t, s, tv, ov, x, th = ex
    ex_df = pd.DataFrame({"item": np.arange(1, NI + 1), "max_points": KS_BASE, "step_spread": np.round(s, 4),
                          "true_full_share": np.round(tv[0], 4), "true_mean_share": np.round(tv[1], 4), "true_one_plus_share": np.round(tv[2], 4),
                          "obs_full_share": np.round(ov[0], 4), "obs_mean_share": np.round(ov[1], 4), "obs_one_plus_share": np.round(ov[2], 4),
                          "rank_full": rank_hard(ov[0]), "rank_mean": rank_hard(ov[1])})
    ex_df.to_csv(RES / "example_test.csv", index=False)
    pd.DataFrame(x, columns=[f"q{j + 1}" for j in range(NI)]).assign(person=np.arange(1, NP + 1))[["person"] + [f"q{j + 1}" for j in range(NI)]].to_csv(DATA / "example_test_scores_500.csv", index=False)

    # 開きと、①②の差の関係（例のテストの20問と、1000通りの全部の問）
    gap_rows = []
    for k in range(200):
        rng = np.random.default_rng([SEED, 1, k])
        tt, ss, tvv, _, _, _ = run(rng, KS_BASE, 1.0, 10)
        for j in range(NI):
            gap_rows.append({"max_points": int(KS_BASE[j]), "step_spread": ss[j], "gap": tvv[1][j] - tvv[0][j]})
    gp = pd.DataFrame(gap_rows)
    gp["spread_bin"] = pd.cut(gp.step_spread, [0, 0.5, 1.0, 1.5], labels=["0.1〜0.5", "0.5〜1.0", "1.0〜1.5"])
    gap_tab = gp.groupby(["max_points", "spread_bin"], observed=True).gap.mean().mul(100).round(2).reset_index()
    gap_tab.columns = ["max_points", "step_spread_bin", "mean_minus_full_points"]
    gap_tab.to_csv(RES / "gap_by_spread.csv", index=False)

    base = {"true_full_vs_mean": {k: r(v) for k, v in agg(tr_fm).items()},
            "obs500_full_vs_mean": {k: r(v) for k, v in agg(ob_fm).items()},
            "true_full_vs_one_plus": {k: r(v) for k, v in agg(tr_fo).items()},
            "obs500_full_vs_true_full": {k: r(v) for k, v in agg(ob_fm_true_fm).items()},
            "obs500_mean_vs_true_mean": {k: r(v) for k, v in agg(ob_mm_true_mm).items()},
            "true_swap_pairs_p5_p95": [r(sd.true_swap_pairs.quantile(0.05)), r(sd.true_swap_pairs.quantile(0.95))],
            "true_swap_pairs_min_max": [r(sd.true_swap_pairs.min()), r(sd.true_swap_pairs.max())],
            "share_tests_same_hardest_true": r(np.mean([c["same_hardest"] for c in tr_fm])),
            "share_tests_top5_all_same_true": r(np.mean([c["top5_overlap"] == 5 for c in tr_fm])),
            "top5_overlap_dist_true": {int(k): r(v) for k, v in sd.true_top5_overlap.value_counts(normalize=True).sort_index().items()},
            "mean_full_share": r(np.mean([0])),
            }
    base.pop("mean_full_share")

    # 2 確かめ：48通り
    grid = []
    gi = 0
    for scale in [0.0, 0.5, 1.0, 2.0]:
        for kname, ks in KSETS.items():
            for n in [50, 500, 2000]:
                gi += 1
                tl, ol = [], []
                for k in range(GRID_REPS):
                    rng = np.random.default_rng([SEED, 2, gi, k])
                    _, _, tvv, ovv, _, _ = run(rng, ks, scale, n)
                    tl.append(compare(tvv[0], tvv[1])); ol.append(compare(ovv[0], ovv[1]))
                a, b = agg(tl), agg(ol)
                grid.append({"spread_scale": scale, "max_points_set": kname, "people": n,
                             "true_swap_pairs": r(a["swap_pairs"]), "true_rank_corr": r(a["rank_corr"]),
                             "true_top5_overlap": r(a["top5_overlap"], 3), "true_max_rank_shift": r(a["max_rank_shift"], 3),
                             "obs_swap_pairs": r(b["swap_pairs"]), "obs_rank_corr": r(b["rank_corr"]),
                             "obs_top5_overlap": r(b["top5_overlap"], 3)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g_true = grid[grid.people == 500]
    nz = grid[(grid.spread_scale > 0) & (grid.max_points_set != "すべて1点")]
    zero = grid[(grid.spread_scale == 0) | (grid.max_points_set == "すべて1点")]
    out = {
        "setting": {"items": NI, "people": NP, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED,
                    "max_points_base": "2・3・4・5点が5問ずつ", "b_sd": 0.8, "spread_uniform": [0.1, 1.5]},
        "base": base,
        "example_test": {"swap_pairs": r(compare(tv[0], tv[1])["swap_pairs"]),
                         "obs_swap_pairs": r(compare(ov[0], ov[1])["swap_pairs"]),
                         "obs_max_rank_shift": int(compare(ov[0], ov[1])["max_rank_shift"])},
        "grid_summary": {
            "true_swap_pairs_nonzero_cells_min_max": [r(nz[nz.people == 500].true_swap_pairs.min()), r(nz[nz.people == 500].true_swap_pairs.max())],
            "obs_swap_pairs_nonzero_cells_min_max": [r(nz.obs_swap_pairs.min()), r(nz.obs_swap_pairs.max())],
            "true_swap_pairs_zero_cells_max": r(zero.true_swap_pairs.max()),
            "obs_swap_pairs_zero_cells_by_people": zero.groupby("people").obs_swap_pairs.max().round(4).to_dict(),
            "true_swap_by_scale_mixed": g_true[g_true.max_points_set == "2〜5点"].set_index("spread_scale").true_swap_pairs.to_dict(),
            "true_swap_by_kset_scale1": g_true[g_true.spread_scale == 1.0].set_index("max_points_set").true_swap_pairs.to_dict(),
            "obs_swap_scale1_mixed_by_people": grid[(grid.spread_scale == 1.0) & (grid.max_points_set == "2〜5点")].set_index("people").obs_swap_pairs.to_dict(),
            "cells": int(len(grid)),
        },
    }
    with open(RES / "a1398_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：例のテストの20問
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cols = {2: LIGHT, 3: BLUE, 4: GREEN, 5: ORANGE}
    for kk in [2, 3, 4, 5]:
        m = ex_df.max_points == kk
        ax.scatter(ex_df.obs_mean_share[m] * 100, ex_df.obs_full_share[m] * 100, s=36, color=cols[kk], label=f"満点{kk}点", zorder=3)
    for _, row in ex_df.iterrows():
        ax.text(row.obs_mean_share * 100 + 0.8, row.obs_full_share * 100 - 0.4, f"{int(row["item"])}", fontsize=7, color=INK)
    ax.plot([0, 100], [0, 100], color=GRAY, lw=0.8, ls="--")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("②平均の得点÷満点（%）")
    ax.set_ylabel("①満点の人の割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"例のテスト（500人）：20問のうち2問の組の{ov_swap(ov):.2f}%で難しさの順が入れかわった", fontsize=10.5)
    save(fig, "a1398_example.png", SRC + "。数字は問題の番号。点線より下ほど満点だけが取りにくい")

    # 図2：1000通りのテストでの入れかわり
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    ax.hist(sd.true_swap_pairs * 100, bins=np.arange(0, 41, 2), color=BLUE, alpha=0.85, label="たくさんの人で数えた値")
    ax.hist(sd.obs_swap_pairs * 100, bins=np.arange(0, 41, 2), histtype="step", color=ORANGE, lw=1.4, label="500人で数えた値")
    ax.set_xlabel("難しさの順が入れかわった組の割合（%）")
    ax.set_ylabel("テストの数（1,000通り中）")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("2問の組の入れかわり", fontsize=10.5)
    ax = axes[1]
    vc = sd.true_top5_overlap.value_counts().reindex(range(6), fill_value=0)
    ax.bar(vc.index, vc.values / len(sd) * 100, color=BLUE)
    for i, v in zip(vc.index, vc.values / len(sd) * 100):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("いちばん難しい5問のうち、①と②で同じだった数")
    ax.set_ylabel("テストの割合（%）")
    ax.set_title("いちばん難しい5問の重なり（たくさんの人）", fontsize=10.5)
    save(fig, "a1398_swap_dist.png", SRC + "。満点2〜5点の20問、段の開き0.1〜1.5、1,000通りのテスト")

    # 図3：確かめ
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.6), sharey=True)
    for ax, n in zip(axes, [50, 500, 2000]):
        for (kname, c) in zip(KSETS, [GRAY, LIGHT, BLUE, ORANGE]):
            sub = grid[(grid.people == n) & (grid.max_points_set == kname)]
            ax.plot(sub.spread_scale, sub.obs_swap_pairs * 100, marker="o", ms=3.5, color=c, lw=1.2, label=kname)
            if n == 5000:
                pass
        ax.set_title(f"{n:,}人で数えた値", fontsize=10)
        ax.set_xticks([0, 0.5, 1, 2])
        ax.set_xlabel("段の開きの倍率", fontsize=9)
        ax.set_ylim(0, 40)
    axes[0].set_ylabel("入れかわった組の割合（%）")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper left", title="満点", title_fontsize=7.5)
    fig.suptitle("段の開きが大きく満点の高い問題ほど入れかわりが増えた。多くの置き方で、人数を変えても割合はほぼ同じ", fontsize=11, y=1.04)
    save(fig, "a1398_grid.png", SRC + "。48通り、各100通りのテスト", y=-0.03)

    # レビューで追加：満点すべて5点・開き2で、①が同じ値（とくに0%）の組がどれだけあるか（ほかの結果とは別の乱数）
    tie_rows = []
    for n in [50, 500, 2000]:
        zeros, ties, sw, sw_nt = [], [], [], []
        for k in range(GRID_REPS):
            rng = np.random.default_rng([SEED, 3, n, k])
            _, _, _, ovv, _, _ = run(rng, KSETS["すべて5点"], 2.0, n)
            of, om = ovv[0], ovv[1]
            i, j = np.triu_indices(NI, 1)
            da, db = np.sign(of[i] - of[j]), np.sign(om[i] - om[j])
            zeros.append(float((of == 0).sum())); ties.append(float(np.mean(da == 0)))
            sw.append(float(np.mean(da * db < 0)))
            m = da != 0
            sw_nt.append(float(np.mean(da[m] * db[m] < 0)))
        tie_rows.append({"people": n, "items_full_share_zero": r(np.mean(zeros), 2),
                         "pairs_tied_on_full_pct": r(np.mean(ties) * 100, 2),
                         "obs_swap_pairs_pct": r(np.mean(sw) * 100, 2),
                         "obs_swap_pairs_excl_ties_pct": r(np.mean(sw_nt) * 100, 2)})
    pd.DataFrame(tie_rows).to_csv(RES / "tie_check.csv", index=False)
    print("done", round(time.time() - t0, 1), "sec")


def ov_swap(ov):
    return compare(ov[0], ov[1])["swap_pairs"] * 100


if __name__ == "__main__":
    main()
