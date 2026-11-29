"""1446 交換で選ばれた先の大きさに売上を付けると、大きさごとの返品率はどれだけずれ、どの大きさが合わないかの読みは入れかわるのか？（架空のデータ）

作成者が置いた架空の通販のシャツ1商品・5つの大きさ（S・M・L・XL・XXL）の3か月分の注文。
大きさごとに置いたもの：最初の注文の数、届いた品が小さすぎる確率、大きすぎる確率。
合わなかった人は割合 x で隣の大きさへの交換を選ぶ（小さすぎれば1つ上、大きすぎれば1つ下）。
いちばん小さい S が大きすぎた人と、いちばん大きい XXL が小さすぎた人は、隣がないので返品して返金。
交換で届いた品も確率 g で合わず、そのときは返品して返金（2回目の交換はない）。
数え方：
  本当：最初に頼んだ大きさごとの、合わなかった注文の割合（作成者だけが知る）
  ② 交換で送った品を、選ばれた先の大きさの売上に足す。返品は返ってきた品の大きさに付ける
  ③ 交換を1つの記録（返品1件と売上1件）にして、選ばれた先の大きさに付ける。もとの大きさには最初の売上だけが残る
基本は記録を200回作り直す。確かめ：x（0.3・0.6・0.9）× g（0.05・0.15・0.3）× 合わない向き（小さすぎる側の割合 0.5・0.75・0.95）の27通り、
それぞれ大きさごとの合わない確率を乱数で50回置き直す。seed 1446
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1446
SRC = "出典：架空の通販のシャツの注文・返品・交換（作成者が置いた大きさごとの合わない確率・交換を選ぶ割合からの乱数、seed 1446）"
SIZES = ["S", "M", "L", "XL", "XXL"]
K = len(SIZES)
SHARE = np.array([0.12, 0.26, 0.30, 0.20, 0.12])
N_ORD = 8000
BASE_SMALL = np.array([0.20, 0.12, 0.08, 0.06, 0.05])   # 小さすぎる確率
BASE_LARGE = np.array([0.02, 0.03, 0.04, 0.05, 0.06])   # 大きすぎる確率
BASE_X, BASE_G = 0.6, 0.15
REPS, STORES = 200, 50


def r(v, d=4):
    return round(float(v), d) + 0.0


def expected(n, ps, pl, x, g):
    """式どおりの3つの率（割合）"""
    up = ps * x * n; up[-1] = 0
    dn = pl * x * n; dn[0] = 0
    inflow = np.zeros(K); inflow[1:] += up[:-1]; inflow[:-1] += dn[1:]
    fail = g * inflow
    first_ret = (ps + pl) * n
    true = ps + pl
    r2 = (first_ret + fail) / (n + inflow)
    r3 = (first_ret - up - dn + inflow + fail) / (n + inflow)
    return true, r2, r3, inflow


def simulate(rng, n, ps, pl, x, g, keep=False):
    """記録を1回作る。大きさごとの数を返す"""
    out = {k: np.zeros(K) for k in ["first", "first_nofit", "ex_out", "inflow", "fail"]}
    rows = []
    for s in range(K):
        m = int(n[s])
        u = rng.random(m)
        small = u < ps[s]
        large = (~small) & (u < ps[s] + pl[s])
        choose = rng.random(m) < x
        ex_up = small & choose & (s < K - 1)
        ex_dn = large & choose & (s > 0)
        out["first"][s] += m
        out["first_nofit"][s] += small.sum() + large.sum()
        out["ex_out"][s] += ex_up.sum() + ex_dn.sum()
        if s < K - 1:
            out["inflow"][s + 1] += ex_up.sum()
        if s > 0:
            out["inflow"][s - 1] += ex_dn.sum()
        fail = rng.random(m) < g
        if s < K - 1:
            out["fail"][s + 1] += (ex_up & fail).sum()
        if s > 0:
            out["fail"][s - 1] += (ex_dn & fail).sum()
        if keep:
            for i in range(m):
                res = "合った"
                new = ""
                if small[i] or large[i]:
                    if ex_up[i] or ex_dn[i]:
                        new = SIZES[s + 1] if ex_up[i] else SIZES[s - 1]
                        res = "交換・交換先も合わず返金" if fail[i] else "交換"
                    else:
                        res = "返金"
                rows.append((s * 100000 + i, SIZES[s], "小さすぎ" if small[i] else ("大きすぎ" if large[i] else ""), res, new))
    true = out["first_nofit"] / out["first"]
    den = out["first"] + out["inflow"]
    r2 = (out["first_nofit"] + out["fail"]) / den
    r3 = (out["first_nofit"] - out["ex_out"] + out["inflow"] + out["fail"]) / den
    return true, r2, r3, out, rows


def rank_corr(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n = np.round(SHARE * N_ORD).astype(int)
    # 式どおり
    tr_e, r2_e, r3_e, infl_e = expected(n.astype(float), BASE_SMALL, BASE_LARGE, BASE_X, BASE_G)
    # 基本：200回
    T, R2, R3 = [], [], []
    rows = None
    for k in range(REPS):
        t, a, b, out, rw = simulate(rng, n, BASE_SMALL, BASE_LARGE, BASE_X, BASE_G, keep=(k == 0))
        if k == 0:
            rows = rw; first_out = out
        T.append(t); R2.append(a); R3.append(b)
    T, R2, R3 = map(np.array, (T, R2, R3))
    worst_t = T.argmax(1); worst2 = R2.argmax(1); worst3 = R3.argmax(1)
    tab = pd.DataFrame({
        "size": SIZES, "first_orders": n, "p_too_small": BASE_SMALL, "p_too_large": BASE_LARGE,
        "inflow_expected": np.round(infl_e, 1),
        "true_pct": np.round(tr_e * 100, 2), "rate2_pct": np.round(r2_e * 100, 2), "rate3_pct": np.round(r3_e * 100, 2),
        "rate2_minus_true_pt": np.round((r2_e - tr_e) * 100, 2), "rate3_minus_true_pt": np.round((r3_e - tr_e) * 100, 2),
        "sim_true_pct": np.round(T.mean(0) * 100, 2), "sim_rate2_pct": np.round(R2.mean(0) * 100, 2), "sim_rate3_pct": np.round(R3.mean(0) * 100, 2),
        "share_worst_true": [r((worst_t == s).mean()) for s in range(K)],
        "share_worst_rate2": [r((worst2 == s).mean()) for s in range(K)],
        "share_worst_rate3": [r((worst3 == s).mean()) for s in range(K)],
    })
    tab["rank_true"] = (-tab["true_pct"]).rank(method="min").astype(int)
    tab["rank_rate2"] = (-tab["rate2_pct"]).rank(method="min").astype(int)
    tab["rank_rate3"] = (-tab["rate3_pct"]).rank(method="min").astype(int)
    tab.to_csv(RES / "base_by_size.csv", index=False)

    # 交換を選ぶ割合ごと（式どおり、基本の大きさの置き方）
    xs = []
    for x in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        t, a, b, inf = expected(n.astype(float), BASE_SMALL, BASE_LARGE, x, BASE_G)
        for s in range(K):
            xs.append(dict(exchange_share=x, size=SIZES[s], true_pct=r(t[s] * 100, 2), rate2_pct=r(a[s] * 100, 2), rate3_pct=r(b[s] * 100, 2)))
    by_x = pd.DataFrame(xs); by_x.to_csv(RES / "by_exchange_share.csv", index=False)

    # 確かめ：27通り
    grid = []
    for x in [0.3, 0.6, 0.9]:
        for g in [0.05, 0.15, 0.3]:
            for q in [0.5, 0.75, 0.95]:
                d2, d3, c2, c3, w2, w3, sp_t, sp_2, sp_3, mx2, mx3 = ([] for _ in range(11))
                for _ in range(STORES):
                    m = rng.uniform(0.08, 0.25, K)
                    qs = np.clip(q + rng.uniform(-0.05, 0.05, K), 0, 1)
                    ps, pl = m * qs, m * (1 - qs)
                    t, a, b, _, _ = simulate(rng, n, ps, pl, x, g)
                    d2.append(np.abs(a - t).mean() * 100); d3.append(np.abs(b - t).mean() * 100)
                    mx2.append(np.abs(a - t).max() * 100); mx3.append(np.abs(b - t).max() * 100)
                    c2.append(rank_corr(t, a)); c3.append(rank_corr(t, b))
                    w2.append(a.argmax() == t.argmax()); w3.append(b.argmax() == t.argmax())
                    sp_t.append((t.max() - t.min()) * 100); sp_2.append((a.max() - a.min()) * 100); sp_3.append((b.max() - b.min()) * 100)
                grid.append(dict(exchange_share=x, replacement_nofit=g, too_small_share=q,
                                 mean_abs_diff2_pt=r(np.mean(d2), 3), mean_abs_diff3_pt=r(np.mean(d3), 3),
                                 max_abs_diff2_pt=r(np.max(mx2), 3), max_abs_diff3_pt=r(np.max(mx3), 3),
                                 rank_corr2=r(np.mean(c2)), rank_corr3=r(np.mean(c3)),
                                 share_same_worst2=r(np.mean(w2)), share_same_worst3=r(np.mean(w3)),
                                 spread_true_pt=r(np.mean(sp_t), 2), spread2_pt=r(np.mean(sp_2), 2), spread3_pt=r(np.mean(sp_3), 2)))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid27.csv", index=False)

    # data
    pd.DataFrame(rows, columns=["order_id", "first_size", "nofit", "result", "exchange_to"]).to_csv(DATA / "orders_one_run.csv", index=False)

    main_json = dict(
        base=dict(exchange_share=BASE_X, replacement_nofit=BASE_G, first_orders=int(n.sum()),
                  first_run_exchanges=int(first_out["ex_out"].sum()), first_run_first_nofit=int(first_out["first_nofit"].sum()),
                  true_pct=dict(zip(SIZES, tab["true_pct"])), rate2_pct=dict(zip(SIZES, tab["rate2_pct"])), rate3_pct=dict(zip(SIZES, tab["rate3_pct"])),
                  spread_true_pt=r((tr_e.max() - tr_e.min()) * 100, 2), spread2_pt=r((r2_e.max() - r2_e.min()) * 100, 2), spread3_pt=r((r3_e.max() - r3_e.min()) * 100, 2),
                  max_abs_diff2_pt=r(np.abs(r2_e - tr_e).max() * 100, 2), max_abs_diff3_pt=r(np.abs(r3_e - tr_e).max() * 100, 2),
                  rank_corr2_formula=r(rank_corr(tr_e, r2_e)), rank_corr3_formula=r(rank_corr(tr_e, r3_e)),
                  reps200_share_worst_is_S=dict(true=r((worst_t == 0).mean()), rate2=r((worst2 == 0).mean()), rate3=r((worst3 == 0).mean())),
                  reps200_share_worst_is_M_rate3=r((worst3 == 1).mean()),
                  max_abs_diff_sim_vs_formula_pt=r(max(np.abs(T.mean(0) - tr_e).max(), np.abs(R2.mean(0) - r2_e).max(), np.abs(R3.mean(0) - r3_e).max()) * 100, 3)),
        grid27=dict(mean_abs_diff2_pt_range=[r(grid.mean_abs_diff2_pt.min(), 3), r(grid.mean_abs_diff2_pt.max(), 3)],
                    mean_abs_diff3_pt_range=[r(grid.mean_abs_diff3_pt.min(), 3), r(grid.mean_abs_diff3_pt.max(), 3)],
                    max_abs_diff2_pt=r(grid.max_abs_diff2_pt.max(), 3), max_abs_diff3_pt=r(grid.max_abs_diff3_pt.max(), 3),
                    share_same_worst2_range=[r(grid.share_same_worst2.min()), r(grid.share_same_worst2.max())],
                    share_same_worst3_range=[r(grid.share_same_worst3.min()), r(grid.share_same_worst3.max())],
                    rank_corr2_range=[r(grid.rank_corr2.min()), r(grid.rank_corr2.max())],
                    rank_corr3_range=[r(grid.rank_corr3.min()), r(grid.rank_corr3.max())],
                    spread_ratio3_range=[r((grid.spread3_pt / grid.spread_true_pt).min()), r((grid.spread3_pt / grid.spread_true_pt).max())]),
    )
    main_json["grid27_by_replacement_nofit"] = {str(g): dict(mean_abs_diff2_pt_range=[r(d.mean_abs_diff2_pt.min(), 3), r(d.mean_abs_diff2_pt.max(), 3)])
                                                for g, d in grid.groupby("replacement_nofit")}
    main_json["grid27_by_exchange_share"] = {str(x): dict(mean_abs_diff3_pt_range=[r(d.mean_abs_diff3_pt.min(), 3), r(d.mean_abs_diff3_pt.max(), 3)],
                                                          share_same_worst3_range=[r(d.share_same_worst3.min()), r(d.share_same_worst3.max())])
                                             for x, d in grid.groupby("exchange_share")}
    (RES / "a1446_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1))

    # 図1：大きさごとの3つの率
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = 0.26; xx = np.arange(K)
    for j, (col, lab, c) in enumerate([("true_pct", "本当（最初に頼んだ大きさ）", INK), ("rate2_pct", "② 交換の品を先の大きさの売上に足す", BLUE), ("rate3_pct", "③ 交換の記録ごと先の大きさに付ける", ORANGE)]):
        b = ax.bar(xx + (j - 1) * w, tab[col], w, color=c, label=lab)
        for rect, v in zip(b, tab[col]):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx); ax.set_xticklabels(SIZES); ax.set_ylim(0, 27); ax.set_ylabel("返品率（%）")
    ax.set_title("大きさごとの返品率（式どおり、交換を選ぶ割合0.6）")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1446_by_size.png", SRC)

    # 図2：交換を選ぶ割合ごと（S と M）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for s, c in [("S", BLUE), ("M", ORANGE)]:
        d = by_x[by_x["size"] == s]
        ax.plot(d.exchange_share, d.true_pct, color=c, lw=1.2, ls=":", label=f"{s} 本当")
        ax.plot(d.exchange_share, d.rate2_pct, color=c, lw=1.2, ls="--", marker="s", ms=3, label=f"{s} ②")
        ax.plot(d.exchange_share, d.rate3_pct, color=c, lw=2, marker="o", ms=4, label=f"{s} ③")
    ax.set_xlabel("合わなかった人のうち交換を選ぶ割合"); ax.set_ylabel("返品率（%）"); ax.set_ylim(0, 25)
    ax.set_title("交換を選ぶ人が増えるほど、③の S は下がり、0.6前後で M を下回る（式どおり）", fontsize=11.5)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left")
    save(fig, "a1446_by_exchange_share.png", SRC)

    # 図3：27通りの「いちばん合わない大きさが本当と同じ」割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    lab = [f"x{a}・g{b}・小{c}" for a, b, c in zip(grid.exchange_share, grid.replacement_nofit, grid.too_small_share)]
    yy = np.arange(len(grid))
    ax.barh(yy + 0.2, grid.share_same_worst2 * 100, 0.4, color=BLUE, label="②")
    ax.barh(yy - 0.2, grid.share_same_worst3 * 100, 0.4, color=ORANGE, label="③")
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=6.5); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("いちばん返品率の高い大きさが本当と同じだった割合（%、各50回）")
    ax.set_title("27通り（x：交換を選ぶ割合、g：交換先も合わない、小：小さすぎる側の割合）", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "a1446_grid.png", SRC, y=-0.01)

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
