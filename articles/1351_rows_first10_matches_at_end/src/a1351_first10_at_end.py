"""1351 条件に当てはまる行が表の後ろの方に集まっていると、最初の10件を見つけるまでに読む行の見込みはどれだけ少なく出るのか？（架空のデータ）

作成者が置いた架空の通販の注文の表（100万行、登録した順に並ぶ）。条件「まだ発送していない」に当てはまる行は1万行（1%）。
新しい注文ほど発送前のものが多いので、当てはまる行のうち割合 c（基本0.9）を表の後ろ5%の区間に、残りを表全体に乱数で置く。
問い合わせ「まだ発送していない注文を10件だけ出す」を、表の頭から順に読んで10件見つけたところで止める手順で行う。
見込み：当てはまる行が表全体に一様に散らばっているとみて、10件目までに読む行＝10×(行数+1)÷(当てはまる行+1)（式どおり。基本で約1,000行）。
実際：10件目に当てはまる行の位置（頭から何行目か）。300回。
確かめ：c（0・0.5・0.9・0.99・1）× 当てはまる割合（0.1%・1%・3%）× 見つける件数（1・10・100件）の45通り（各100回）と、
後ろに集まる区間の幅（1%・5%・20%）、逆に表の前5%に集まる場合。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1351
SRC = "架空の通販の注文の表（作成者が置いた当てはまる行の置き場所からの乱数、seed 1351）"
N = 1_000_000
REPS, GRID_REPS = 300, 100


def r(x, d=4):
    return round(float(x), d)


def positions(rng, m, c, width, where="end"):
    """当てはまる行の位置（1始まり、重なりなし）。m 行のうち round(c*m) 行を区間に、残りを表全体に置く"""
    m_t = int(round(c * m))
    lo, hi = (int(N * (1 - width)), N) if where == "end" else (0, int(N * width))
    assert m_t <= hi - lo, "区間に入りきらない"
    pos = lo + rng.choice(hi - lo, m_t, replace=False) if m_t else np.array([], dtype=np.int64)
    while len(pos) < m:  # 残りは表全体に、重ならないように足す
        pos = np.unique(np.concatenate([pos, rng.integers(0, N, m - len(pos))]))
    return np.sort(pos).astype(np.int64) + 1


def estimate(m, k):
    return k * (N + 1) / (m + 1)


def run(m, c, width, k, reps, key, where="end"):
    read = np.array([positions(np.random.default_rng(key + [i]), m, c, width, where)[k - 1] for i in range(reps)])
    est = estimate(m, k)
    return {"est_rows": r(est, 1), "read_mean": r(read.mean(), 1), "read_median": r(np.median(read), 1),
            "read_p5": r(np.quantile(read, .05), 1), "read_p95": r(np.quantile(read, .95), 1),
            "read_div_est_mean": r(read.mean() / est, 4), "read_div_est_median": r(np.median(read) / est, 4)}, read


def main():
    t0 = time.time()
    m, c, w, k = 10_000, 0.9, 0.05, 10
    base, reads = run(m, c, w, k, REPS, [SEED, 1])
    formula = 1 / (1 - c)  # 一様な分だけで10件見つかるときの倍率の目安（式どおり）
    # 1回目の位置（data）
    pos1 = positions(np.random.default_rng([SEED, 1, 0]), m, c, w)
    pd.DataFrame({"row_no": pos1}).to_csv(DATA / "rep1_matching_rows.csv", index=False)
    pd.DataFrame({"rep": np.arange(REPS), "rows_read": reads}).to_csv(RES / "base_reads.csv", index=False)

    # c を変える（基本の m・w・k）
    by_c = []
    for i, cc in enumerate([0.0, 0.5, 0.9, 0.99, 1.0]):
        s, _ = run(m, cc, w, k, REPS, [SEED, 1] if cc == c else [SEED, 2, i])  # 0.9 は基本と同じ回
        by_c.append({"c_share_in_tail": cc, "formula_ratio": r(1 / (1 - cc), 4) if cc < 1 else None, **s})
    s, _ = run(m, 0.9, w, k, REPS, [SEED, 3], where="front")
    by_c.append({"c_share_in_tail": "front_0.9", "formula_ratio": None, **s})
    by_c = pd.DataFrame(by_c)
    by_c.to_csv(RES / "by_share_in_tail.csv", index=False)

    # 確かめ：45通り
    grid = []
    for i, cc in enumerate([0.0, 0.5, 0.9, 0.99, 1.0]):
        for j, sel in enumerate([0.001, 0.01, 0.03]):
            for kk in [1, 10, 100]:
                mm = int(N * sel)
                s, _ = run(mm, cc, w, kk, GRID_REPS, [SEED, 4, i, j, kk])
                grid.append({"c_share_in_tail": cc, "match_pct": sel * 100, "k_find": kk, "m_rows": mm, **s})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 確かめ：区間の幅
    by_w = []
    for i, ww in enumerate([0.01, 0.05, 0.20]):
        for cc in [0.9, 1.0]:
            s, _ = run(m, cc, ww, k, REPS, [SEED, 5, i, int(cc * 100)])
            by_w.append({"tail_width_pct": ww * 100, "c_share_in_tail": cc, **s})
    by_w = pd.DataFrame(by_w)
    by_w.to_csv(RES / "by_tail_width.csv", index=False)

    def rg(x):
        return [r(x.min(), 4), r(x.max(), 4)]

    g = grid
    out = {"base": {"n_rows": N, "m_rows": m, "share_in_tail": c, "tail_width_pct": w * 100, "k_find": k,
                    "formula_ratio_uniform_part": r(formula, 4), **base,
                    "rep1_first10_rows": pos1[:10].tolist(), "rep1_in_tail": int((pos1 > N * (1 - w)).sum())},
           "grid_summary": {
               "n_configs": int(len(g)),
               "ratio_mean_by_c": {str(cc): rg(g[g.c_share_in_tail == cc].read_div_est_mean) for cc in [0.0, 0.5, 0.9, 0.99, 1.0]},
               "ratio_mean_c1_by_match_pct": {str(p): rg(g[(g.c_share_in_tail == 1.0) & (g.match_pct == p)].read_div_est_mean) for p in [0.1, 1.0, 3.0]}},
           "by_tail_width": by_w.to_dict("records")}
    json.dump(out, open(RES / "a1351_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：1回目の当てはまる行の位置（2万行ごと）
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bins = np.arange(0, N + 1, 20_000)
    h, _ = np.histogram(pos1, bins)
    ax.bar(bins[:-1] / 10_000, h, width=1.8, color=BLUE, align="edge")
    ax.set_xlabel("表の中の位置（万行目、登録した順）")
    ax.set_ylabel("当てはまる行（2万行ごと、行）")
    ax.set_ylim(0, None)
    ax.set_title(f"当てはまる1万行のうち{int((pos1 > N * (1 - w)).sum()):,}行が、表の後ろ5%にある（1回目）")
    save(fig, "a1351_rep1_positions.png", SRC + "。1回目。表100万行、当てはまる行1万行（1%）")

    # 図2：c ごとの、10件目までに読む行（見込みと実際の中央値）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    lab = ["散らばる\n（0）", "0.5", "0.9（基本）", "0.99", "すべて\n（1）", "前5%に\n0.9"]
    x = np.arange(len(by_c))
    ax.scatter(x, by_c.read_median, s=48, color=BLUE, zorder=3, label="実際に読んだ行（中央値）")
    ax.vlines(x, by_c.read_p5, by_c.read_p95, color=LIGHT, lw=5, zorder=2, label="5〜95%点")
    ax.axhline(estimate(m, k), color=ORANGE, lw=1.4, label=f"見込み（{estimate(m, k):,.1f}行）")
    for xi, v in zip(x, by_c.read_median):
        ax.text(xi + 0.1, v * 1.15, f"{v:,.1f}", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, lab, fontsize=9)
    ax.set_xlabel("当てはまる行のうち、表の後ろ5%にある割合")
    ax.set_ylabel("10件目までに読んだ行（対数の目盛り）")
    ax.set_title("後ろに集まるほど、見込みの999.9行より多く読んだ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1351_by_share.png", SRC + "。各300回", y=-0.04)

    # 図3：45通りの倍率（実際の平均÷見込み）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    cols = {0.1: GREEN, 1.0: BLUE, 3.0: ORANGE}
    mk = {1: "o", 10: "s", 100: "^"}
    cs = [0.0, 0.5, 0.9, 0.99, 1.0]
    for p in [0.1, 1.0, 3.0]:
        for kk in [1, 10, 100]:
            sub = g[(g.match_pct == p) & (g.k_find == kk)].set_index("c_share_in_tail").loc[cs]
            ax.plot(range(len(cs)), sub.read_div_est_mean, marker=mk[kk], color=cols[p], lw=1, ms=5, alpha=0.85,
                    label=f"{p:g}%・{kk}件")
    ax.set_yscale("log")
    ax.set_xticks(range(len(cs)), ["0", "0.5", "0.9", "0.99", "1"])
    ax.set_xlabel("当てはまる行のうち、表の後ろ5%にある割合")
    ax.set_ylabel("実際に読んだ行（平均）÷見込み（対数）")
    ax.set_title("集まり方・当てはまる割合・見つける件数で、倍率は大きく変わった")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, title="当てはまる割合・見つける件数", title_fontsize=8, loc="upper left")
    save(fig, "a1351_grid.png", SRC + "。45通り、各100回", y=-0.04)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
