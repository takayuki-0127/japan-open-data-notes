"""1348 表をつなぐ順番を見込みの件数で決めると、見込みが外れたとき、途中にできる行の数は、いちばん少なくなる順番の何倍になるのか？（架空のデータ）

作成者が置いた架空の注文明細（100万行）に、4つの表（顧客・商品・店・日付）をつなぐ問い合わせ。
4つの表にはそれぞれ条件があり、条件に当てはまる割合（本当の割合）を問い合わせごとに 0.01〜1 の対数で一様な乱数で置く。
明細の1行は、それぞれの表のちょうど1行とつながり、条件どうしは関係なしと置く（本当の行の数は式で出す）。
明細から始めて4つの表を1つずつつなぐ順番（24通り）について、
  途中にできる行の数＝最後の1つを除く各段の、つないだあとの行の数の合計
  （k 段目のあとの行の数＝明細の行数×それまでにつないだ表の割合の積）。
見込みの割合＝本当の割合×外れ（対数で正規の乱数。中央の8割が本当の1/a〜a倍に入るように置く。1を超えたら1）。
見込みの割合が小さい表から順につなぐ（見込みでいちばん少なくなる順番）と、本当にいちばん少なくなる順番の、途中の行の数を比べる。
基本：表4つ・a＝4・割合0.01〜1、問い合わせ2万件。
確かめ：表の数 2〜6 × a 1.5・2・4・10・30・100 × 割合の幅（0.1〜1・0.01〜1・0.0001〜1）の90通り（各5,000件）。
実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1348
SRC = "架空の注文明細とつなぐ表（作成者が置いた条件の割合と見込みの外れからの乱数、seed 1348）"
F = 1_000_000
Z80 = 1.2815515655446004  # 中央の8割の端（正規分布の90%点）
BASE = dict(k=4, a=4.0, lo=0.01)
N_BASE, N_GRID = 20_000, 5_000
KS = [2, 3, 4, 5, 6]
AS = [1.5, 2.0, 4.0, 10.0, 30.0, 100.0]
LOS = [0.1, 0.01, 0.0001]
NAMES = ["顧客", "商品", "店", "日付", "担当", "区分"]


def r(x, d=4):
    return round(float(x), d)


def cost_of(order_sel):
    """順番に並べた割合（行ごと）から、途中にできる行の数（最後の段を除く）"""
    cp = np.cumprod(order_sel, axis=1)
    return F * cp[:, :-1].sum(axis=1)


def simulate(rng, n, k, a, lo):
    s = np.exp(rng.uniform(np.log(lo), 0, (n, k)))
    sig = np.log(a) / Z80
    est = np.minimum(1.0, s * np.exp(rng.normal(0, sig, (n, k))))
    best = cost_of(np.sort(s, axis=1))
    idx = np.argsort(est, axis=1, kind="stable")
    chosen = cost_of(np.take_along_axis(s, idx, axis=1))
    return s, est, chosen, best


def summ(chosen, best):
    ratio = chosen / best
    return {"same_as_best_pct": r((ratio <= 1 + 1e-9).mean() * 100, 2),
            "ratio_median": r(np.median(ratio)), "ratio_mean": r(ratio.mean()),
            "ratio_p90": r(np.quantile(ratio, .9)), "ratio_p99": r(np.quantile(ratio, .99)),
            "ratio_max": r(ratio.max(), 2), "over2x_pct": r((ratio >= 2).mean() * 100, 2),
            "over10x_pct": r((ratio >= 10).mean() * 100, 2),
            "total_ratio": r(chosen.sum() / best.sum())}


def main():
    t0 = time.time()
    # (1) 基本
    s, est, chosen, best = simulate(np.random.default_rng([SEED, 3, ([1.0] + AS).index(BASE["a"])]), N_BASE, **BASE)  # 下の外れの大きさごとの a=4 と同じ乱数
    base = summ(chosen, best)
    ratio = chosen / best
    pd.DataFrame({"query": np.arange(N_BASE), **{f"true_{i}": np.round(s[:, i], 6) for i in range(4)},
                  **{f"est_{i}": np.round(est[:, i], 6) for i in range(4)},
                  "rows_chosen": np.round(chosen, 1), "rows_best": np.round(best, 1),
                  "ratio": np.round(ratio, 4)}).head(2000).to_csv(DATA / "base_queries_first2000.csv", index=False)

    # 外れの大きさごと（表4つ・割合0.01〜1）
    by_a = []
    for ai, a in enumerate([1.0] + AS):
        _, _, c, b = simulate(np.random.default_rng([SEED, 3, ai]), N_BASE, 4, a, 0.01)
        by_a.append({"a": a, **summ(c, b)})
    by_a = pd.DataFrame(by_a)
    by_a.to_csv(RES / "by_error_size.csv", index=False)

    # (2) 例：1つの表だけ見込みが外れた問い合わせ
    ex_true = np.array([0.02, 0.1, 0.3, 0.6])
    ex_est = np.array([0.02, 0.1, 0.3, 0.006])  # 日付の条件の見込みだけが本当の100分の1
    rows = []
    for label, order in [("見込みで選んだ順番", np.argsort(ex_est)), ("いちばん少なくなる順番", np.argsort(ex_true))]:
        cp = np.cumprod(ex_true[order])
        for step in range(4):
            rows.append({"order": label, "step": step + 1, "table": NAMES[order[step]],
                         "true_share": ex_true[order[step]], "est_share": ex_est[order[step]],
                         "rows_after": r(F * cp[step], 1), "counted": step < 3})
    ex = pd.DataFrame(rows)
    ex.to_csv(DATA / "example_one_miss.csv", index=False)
    ex_sum = ex[ex.counted].groupby("order").rows_after.sum()
    example = {"rows_chosen": r(ex_sum["見込みで選んだ順番"], 1), "rows_best": r(ex_sum["いちばん少なくなる順番"], 1),
               "ratio": r(ex_sum["見込みで選んだ順番"] / ex_sum["いちばん少なくなる順番"]),
               "first_step_rows_chosen": r(F * 0.6, 1), "first_step_rows_best": r(F * 0.02, 1)}

    # (3) 確かめ
    grid = []
    for ki, k in enumerate(KS):
        for ai, a in enumerate(AS):
            for li, lo in enumerate(LOS):
                _, _, c, b = simulate(np.random.default_rng([SEED, 2, ki, ai, li]), N_GRID, k, a, lo)
                grid.append({"tables": k, "a": a, "share_low": lo, **summ(c, b)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    gs = {
        "median_range": [r(g.ratio_median.min()), r(g.ratio_median.max())],
        "p90_range": [r(g.ratio_p90.min()), r(g.ratio_p90.max())],
        "p99_range": [r(g.ratio_p99.min(), 2), r(g.ratio_p99.max(), 2)],
        "same_as_best_range": [r(g.same_as_best_pct.min(), 2), r(g.same_as_best_pct.max(), 2)],
    }
    for lo in LOS:
        sub = g[g.share_low == lo]
        gs[f"p90_range_low{lo}"] = [r(sub.ratio_p90.min()), r(sub.ratio_p90.max())]
        gs[f"p99_range_low{lo}"] = [r(sub.ratio_p99.min(), 2), r(sub.ratio_p99.max(), 2)]
    for k in KS:
        sub = g[(g.tables == k) & (g.a == 4.0) & (g.share_low == 0.01)].iloc[0]
        gs[f"k{k}_a4_p90"] = r(sub.ratio_p90)
        gs[f"k{k}_a4_same_as_best_pct"] = r(sub.same_as_best_pct, 2)
    sub = g[(g.a == 4.0) & (g.share_low == 0.01)]
    gs["a4_low001_p90_by_tables"] = [r(v) for v in sub.sort_values("tables").ratio_p90]
    out = {"base": base, "example_one_miss": example, "by_error_size": by_a.to_dict("records"), "grid_summary": gs}

    # 図1：例（1つだけ外れた問い合わせ）
    fig, ax = plt.subplots(figsize=(7.4, 4))
    w = 0.38
    for j, (label, col) in enumerate([("見込みで選んだ順番", ORANGE), ("いちばん少なくなる順番", BLUE)]):
        sub = ex[(ex.order == label) & ex.counted]
        x = np.arange(3) + (j - 0.5) * w
        bars = ax.bar(x, sub.rows_after / 1e4, w, color=col, label=f"{label}（{'→'.join(ex[ex.order == label].table)}）")
        for bb, (v, t) in zip(bars, zip(sub.rows_after, sub.table)):
            ax.text(bb.get_x() + bb.get_width() / 2, v / 1e4 + 1, f"{t}\n{v / 1e4:,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1段目のあと", "2段目のあと", "3段目のあと"])
    ax.set_ylabel("つないだあとの行の数（万行）")
    ax.set_ylim(0, 75)
    ax.set_title("日付の条件だけ見込みが100分の1に外れた例（明細100万行）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a1348_example.png", SRC)

    # 図2：外れの大きさごとの比（表4つ）
    fig, ax = plt.subplots(figsize=(7.4, 4))
    for col, key, lab in [(BLUE, "ratio_median", "中央値"), (ORANGE, "ratio_p90", "90%点"), (INK, "ratio_p99", "99%点")]:
        ax.plot(by_a.a, by_a[key], "o-", color=col, label=lab)
        for x, y in zip(by_a.a, by_a[key]):
            if x == 1.0 and key != "ratio_p99":
                continue
            dy = 0.86 if key == "ratio_median" else 1.12
            ax.text(x, y * dy, f"{y:.2f}", ha="center", va="top" if dy < 1 else "bottom", fontsize=7.5, color=col)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 1.5, 2, 4, 10, 30, 100]); ax.set_xticklabels(["1", "1.5", "2", "4", "10", "30", "100"])
    ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); ax.minorticks_off()
    ax.set_ylim(0.72, 80)
    ax.set_xlabel("見込みの外れの大きさ a（中央の8割が本当の1/a〜a倍）")
    ax.set_ylabel("途中の行の数の比（対数）")
    ax.set_title("表4つ・割合0.01〜1の2万件：選んだ順番÷いちばん少ない順番")
    ax.legend(frameon=False)
    save(fig, "a1348_by_error.png", SRC)

    # 図3：確かめ（90%点）
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    cols = [GRAY, GREEN, BLUE, ORANGE, INK]
    for ax, lo in zip(axes, LOS):
        for k, col in zip(KS, cols):
            sub = g[(g.tables == k) & (g.share_low == lo)].sort_values("a")
            ax.plot(sub.a, sub.ratio_p90, "o-", color=col, ms=4, label=f"表{k}つ")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([1.5, 4, 10, 30, 100]); ax.set_xticklabels(["1.5", "4", "10", "30", "100"])
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_title(f"条件の割合 {lo:g}〜1")
        ax.set_xlabel("見込みの外れの大きさ a")
    axes[0].set_ylabel("比の90%点（対数）")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("90通りで、比の90%点は外れの大きさと割合の幅で動く", y=1.02)
    save(fig, "a1348_grid.png", SRC, y=-0.04)

    (RES / "a1348_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    out["run_sec"] = r(time.time() - t0, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
