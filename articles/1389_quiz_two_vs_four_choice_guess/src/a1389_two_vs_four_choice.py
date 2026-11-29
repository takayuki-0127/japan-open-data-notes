"""1389 2択と4択の問題の正答率を並べると、当てずっぽうの分を除いたとき、どちらが難しいかはどれだけ入れかわるか（架空の社内の業務知識の確認問題）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1389
SRC = "出典：架空の社内の業務知識の確認問題（作成者が乱数で作成、seed 1389）"
N2, N4 = 20, 20               # 2択・4択の問題の数
ELIM = {"なし": (1.0, 0.0, 0.0), "少し": (0.5, 0.3, 0.2), "多い": (0.2, 0.4, 0.4)}  # 4択で知らない問で外せる誤りの数 0・1・2 の割合

# 本当の知っている割合を出すための、力の格子（平均0・標準偏差1）
TH = np.linspace(-6, 6, 2401)
W = np.exp(-TH ** 2 / 2); W /= W.sum()


def make_items(rng, sd_b):
    k = np.array([2] * N2 + [4] * N4)
    b = rng.normal(0, sd_b, N2 + N4)
    a = rng.uniform(1.0, 2.0, N2 + N4)
    true = (1 / (1 + np.exp(-a[None, :] * (TH[:, None] - b[None, :]))) * W[:, None]).sum(0)
    return k, a, b, true


def answer(rng, k, a, b, n, elim):
    th = rng.normal(0, 1, n)
    pk = 1 / (1 + np.exp(-a[None, :] * (th[:, None] - b[None, :])))
    know = rng.random(pk.shape) < pk
    # 知らない問：2択は2つから、4択は外せた数だけ減らした中から、でたらめに選ぶ
    e = rng.choice(3, size=pk.shape, p=ELIM[elim])
    left = np.where(k[None, :] == 4, 4 - e, 2)
    guess = rng.random(pk.shape) < 1 / left
    return (know | guess).astype(np.int8), th


def disagree(x, y, idx_i, idx_j):
    """組 (i, j) で、x の小さい方（難しい方）と y の小さい方が食い違う割合。x の同点は 0.5"""
    sx = np.sign(x[idx_i][:, None] - x[idx_j][None, :])
    sy = np.sign(y[idx_i][:, None] - y[idx_j][None, :])
    if idx_i is idx_j:
        m = np.triu(np.ones_like(sx, dtype=bool), 1)
    else:
        m = np.ones_like(sx, dtype=bool)
    d = np.where(sx == 0, 0.5, (sx != sy).astype(float))
    return float(d[m].mean())


def one_rep(rng, n, sd_b, elim, keep=False):
    k, a, b, true = make_items(rng, sd_b)
    X, th = answer(rng, k, a, b, n, elim)
    p = X.mean(0)
    q = (p - 1 / k) / (1 - 1 / k)
    i2, i4 = np.arange(N2), np.arange(N2, N2 + N4)
    out = {
        "cross_raw": disagree(p, true, i2, i4),
        "cross_corr": disagree(q, true, i2, i4),
        "four_four": disagree(p, true, i4, i4),
        "two_two": disagree(p, true, i2, i2),
        "p2": p[:N2].mean(), "p4": p[N2:].mean(),
        "q2": q[:N2].mean(), "q4": q[N2:].mean(),
        "t2": true[:N2].mean(), "t4": true[N2:].mean(),
    }
    # 生の正答率で食い違った2択・4択の組のうち、「4択の方が難しい」と見えた割合
    sx = np.sign(p[i2][:, None] - p[i4][None, :]); st = np.sign(true[i2][:, None] - true[i4][None, :])
    wrong = (sx != st) & (sx != 0)
    out["cross_raw_wrong_say4"] = float((sx[wrong] > 0).mean()) if wrong.any() else np.nan
    # いちばん難しい10問に入った4択の数（同点は問題の番号で決める）
    for name, v in [("raw", p), ("corr", q), ("true", true)]:
        order = np.lexsort((np.arange(len(v)), v))[:10]
        out[f"hard10_four_{name}"] = int((order >= N2).sum())
    out["neg_corr"] = int((q < 0).sum())
    if keep:
        return out, (k, a, b, true, p, q, X, th)
    return out


def summarize(rows):
    df = pd.DataFrame(rows)
    return df.mean(numeric_only=True), df


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    # 基本：1回目の問題と答えを残す
    rows = []
    first, keep = one_rep(rng, 300, 1.0, "なし", keep=True)
    rows.append(first)
    for _ in range(999):
        rows.append(one_rep(rng, 300, 1.0, "なし"))
    m, dfb = summarize(rows)
    k, a, b, true, p, q, X, th = keep
    items = pd.DataFrame({"item": [f"Q{i+1:02d}" for i in range(N2 + N4)], "choices": k,
                          "difficulty_b": b.round(4), "slope_a": a.round(4),
                          "true_know_share": true.round(4), "correct_rate": p.round(4),
                          "know_share_after_guess_removed": q.round(4)})
    items.to_csv(DATA / "items_first_run.csv", index=False)
    pd.DataFrame(X, columns=items["item"]).to_csv(DATA / "answers_first_run.csv", index_label="person")
    pct = lambda s: round(float(s) * 100, 2)
    base = {
        "reps": 1000, "people": 300, "items_two": N2, "items_four": N4, "sd_difficulty": 1.0, "eliminate": "なし",
        "mean_correct_rate_two_pct": pct(m.p2), "mean_correct_rate_four_pct": pct(m.p4),
        "correct_rate_gap_two_minus_four_pt": round(pct(m.p2) - pct(m.p4), 2),
        "formula_correct_rate_at_know50_two_pct": 75.0, "formula_correct_rate_at_know50_four_pct": 62.5,
        "mean_corrected_two_pct": pct(m.q2), "mean_corrected_four_pct": pct(m.q4),
        "mean_true_know_two_pct": pct(m.t2), "mean_true_know_four_pct": pct(m.t4),
        "cross_pairs_disagree_raw_pct": pct(m.cross_raw),
        "cross_pairs_disagree_raw_p10_p90": [pct(dfb.cross_raw.quantile(.1)), pct(dfb.cross_raw.quantile(.9))],
        "cross_pairs_disagree_corrected_pct": pct(m.cross_corr),
        "cross_pairs_disagree_corrected_p10_p90": [pct(dfb.cross_corr.quantile(.1)), pct(dfb.cross_corr.quantile(.9))],
        "four_four_pairs_disagree_pct": pct(m.four_four), "two_two_pairs_disagree_pct": pct(m.two_two),
        "raw_wrong_pairs_said_four_harder_pct": pct(dfb.cross_raw_wrong_say4.mean()),
        "hardest10_four_count_raw": round(float(m.hard10_four_raw), 2),
        "hardest10_four_count_corrected": round(float(m.hard10_four_corr), 2),
        "hardest10_four_count_true": round(float(m.hard10_four_true), 2),
        "hardest10_all_four_raw_pct": pct((dfb.hard10_four_raw == 10).mean()),
        "corrected_below_zero_items_mean": round(float(m.neg_corr), 3),
    }
    # 1回目の例：正答率では4択が難しく見えるのに、本当は2択が難しい組
    i2, i4 = np.arange(N2), np.arange(N2, N2 + N4)
    best = None
    for i in i2:
        for j in i4:
            if p[i] > p[j] and true[i] < true[j]:
                gap = (p[i] - p[j]) + (true[j] - true[i])
                if best is None or gap > best[0]:
                    best = (gap, i, j)
    _, i, j = best
    base["example_pair"] = {
        "two_item": items.item[i], "two_correct_pct": pct(p[i]), "two_corrected_pct": pct(q[i]), "two_true_pct": pct(true[i]),
        "four_item": items.item[j], "four_correct_pct": pct(p[j]), "four_corrected_pct": pct(q[j]), "four_true_pct": pct(true[j])}
    base["first_run_cross_disagree_raw_pct"] = pct(first["cross_raw"])
    base["first_run_cross_disagree_corrected_pct"] = pct(first["cross_corr"])
    base["first_run_hardest10_four_raw"] = first["hard10_four_raw"]
    base["first_run_hardest10_four_true"] = first["hard10_four_true"]

    # 確かめ：人数×難しさのばらつき×外せる誤りの選択肢（各300回）
    grid = []
    for n in (50, 300, 2000):
        for sd in (0.5, 1.0, 1.5):
            for el in ELIM:
                rr = [one_rep(rng, n, sd, el) for _ in range(300)]
                mm, dd = summarize(rr)
                grid.append({"people": n, "sd_difficulty": sd, "eliminate": el,
                             "cross_disagree_raw_pct": pct(mm.cross_raw), "cross_disagree_corrected_pct": pct(mm.cross_corr),
                             "four_four_disagree_pct": pct(mm.four_four),
                             "mean_corrected_minus_true_four_pt": round(float(mm.q4 - mm.t4) * 100, 2),
                             "mean_corrected_minus_true_two_pt": round(float(mm.q2 - mm.t2) * 100, 2),
                             "hardest10_four_raw": round(float(mm.hard10_four_raw), 2),
                             "hardest10_four_corrected": round(float(mm.hard10_four_corr), 2)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    gs = {
        "cases": len(g), "reps_each": 300,
        "raw_range_pct": [float(g.cross_disagree_raw_pct.min()), float(g.cross_disagree_raw_pct.max())],
        "corrected_range_pct": [float(g.cross_disagree_corrected_pct.min()), float(g.cross_disagree_corrected_pct.max())],
        "corrected_range_elim_none_pct": [float(g[g.eliminate == "なし"].cross_disagree_corrected_pct.min()),
                                          float(g[g.eliminate == "なし"].cross_disagree_corrected_pct.max())],
        "corrected_range_elim_many_pct": [float(g[g.eliminate == "多い"].cross_disagree_corrected_pct.min()),
                                          float(g[g.eliminate == "多い"].cross_disagree_corrected_pct.max())],
        "corrected_below_raw_cases": int((g.cross_disagree_corrected_pct < g.cross_disagree_raw_pct).sum()),
        "corrected_minus_true_four_pt_by_elim": {el: float(g[g.eliminate == el].mean_corrected_minus_true_four_pt.mean().round(2)) for el in ELIM},
        "hardest10_four_corrected_by_elim": {el: float(g[g.eliminate == el].hardest10_four_corrected.mean().round(2)) for el in ELIM},
    }
    res = {"base": base, "grid_summary": gs}
    with open(RES / "a1389_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    pd.DataFrame({"pair_kind": ["2択と4択（正答率そのまま）", "2択と4択（当てずっぽうの分を除く）", "4択どうし", "2択どうし"],
                  "disagree_pct": [base["cross_pairs_disagree_raw_pct"], base["cross_pairs_disagree_corrected_pct"],
                                   base["four_four_pairs_disagree_pct"], base["two_two_pairs_disagree_pct"]]}
                 ).to_csv(RES / "pair_disagree.csv", index=False)

    # 図1：1回目の40問
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, 0.5 + 0.5 * xs, color=BLUE, lw=1, ls="--")
    ax.plot(xs, 0.25 + 0.75 * xs, color=ORANGE, lw=1, ls="--")
    ax.scatter(true[:N2], p[:N2], color=BLUE, s=28, label="2択（20問）")
    ax.scatter(true[N2:], p[N2:], color=ORANGE, s=28, marker="s", label="4択（20問）")
    for idx in (i, j):
        ax.annotate(items.item[idx], (true[idx], p[idx]), xytext=(6, -12), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("本当の知っている割合（作成者が置いた値）"); ax.set_ylabel("正答率（300人）")
    ax.set_title("同じ知っている割合でも、2択の正答率は高く出る（1回分）")
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.98, 0.04, "点線：当てずっぽうだけで決まる正答率の見込み", transform=ax.transAxes, ha="right", fontsize=8, color=GRAY)
    save(fig, "a1389_scatter.png", SRC)

    # 図2：組の食い違い
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    labs = ["2択と4択の組\n（正答率そのまま）", "2択と4択の組\n（当てずっぽうの\n分を除く）", "4択どうし", "2択どうし"]
    vals = [base["cross_pairs_disagree_raw_pct"], base["cross_pairs_disagree_corrected_pct"],
            base["four_four_pairs_disagree_pct"], base["two_two_pairs_disagree_pct"]]
    bars = ax.bar(labs, vals, color=[ORANGE, BLUE, GRAY, GRAY])
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25); ax.set_ylabel("どちらが難しいかが本当と逆の組（%）")
    ax.set_title("どちらが難しいかが本当と逆になった組の割合（300人・1,000回）")
    save(fig, "a1389_pairs.png", SRC, y=-0.1)

    # 図3：確かめ
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    width = 0.2
    for ax, el in zip(axes, ELIM):
        sub = g[g.eliminate == el]
        xs = np.arange(3)
        r = sub[sub.people == 300].sort_values("sd_difficulty").cross_disagree_raw_pct.values
        ax.bar(xs - 1.5 * width, r, width, color=ORANGE, label="正答率そのまま（300人）")
        for kk, (n, c) in enumerate([(50, LIGHT), (300, BLUE), (2000, INK)]):
            v = sub[sub.people == n].sort_values("sd_difficulty").cross_disagree_corrected_pct.values
            ax.bar(xs + (kk - 0.5) * width, v, width, color=c, label=f"当てずっぽうの分を除く（{n:,}人）")
        ax.set_xticks(xs); ax.set_xticklabels(["0.5", "1.0", "1.5"])
        ax.set_xlabel("問題の難しさのばらつき"); ax.set_title(f"4択で外せる誤り：{el}")
    axes[0].set_ylabel("2択と4択の組で逆になった割合（%）")
    axes[0].set_ylim(0, g[["cross_disagree_raw_pct", "cross_disagree_corrected_pct"]].values.max() * 1.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("置き方を変えた27通り（各300回）", y=1.02)
    save(fig, "a1389_grid.png", SRC, y=-0.13)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
