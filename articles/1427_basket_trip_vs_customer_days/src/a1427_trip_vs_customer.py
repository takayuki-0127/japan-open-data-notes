"""1427 1回の買い物で数えるか、1人の30日分の買い物をまとめて数えるかで、組の強さはどれだけ変わり、
日数を広げると結びつきのない組もどれだけ持ち上がるのか？（架空のデータ）

作成者が置いた架空のスーパーの客3,000人・90日。客ごとの1日に来る確率は、平均（基本 週1.5回÷7）×（平均1の散らばりのある乱数、形 k＝1）で、0.95で切る。
1回の買い物のかごは 1425 と同じ作り（200品、k 番目の品は 1÷k に比例、品を 1＋（平均3の数の乱数）回選ぶ、本当の12組は確率0.2で後の品を足す）。
本当の組の結びつきは1回の買い物の中だけに置き、客ごとの好みは置かない。
数える単位：1回の買い物（かご）、1人の7・14・30・60・90日分をまとめたもの（その日数に1回以上来た客ごとに、買った品の有無）。
持ち上げの度合い＝一緒の数×数える単位の数÷（それぞれの数の積）。来た回数でそろえた度合い＝一緒の数÷（来た回数の層ごとの見込みの和）。
基本は12回作り直す。確かめ：散らばり（なし・k＝2・1・0.5）× 来る回数の平均（週0.75・1.5・3回）の12通りを30日分で各4回。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1427_basket_model import NAMES, K, PAIRS, make_baskets, counts

SEED = 1427
SRC = "架空のスーパーの客と買い物のかご（作成者が置いた来る回数・売れやすさ・結びついた組からの乱数、seed 1427）"
M, DAYS, REPS = 3000, 90, 12
WINDOWS = [0, 7, 14, 30, 60, 90]  # 0 は1回の買い物
IU = np.triu_indices(K, 1)
TRUE = set((min(a, b) - 1, max(a, b) - 1) for a, b in PAIRS)
IS_TRUE = np.array([(i, j) in TRUE for i, j in zip(*IU)])
TOP, MIN_CO = 20, 5


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_trips(rng, per_week=1.5, shape=1.0):
    base = per_week / 7
    g = np.ones(M) if shape is None else rng.gamma(shape, 1 / shape, M)
    rate = np.minimum(base * g, 0.95)
    visit = rng.random((M, DAYS)) < rate[:, None]
    cust, day = np.nonzero(visit)  # 客の順・日の順に並ぶ
    X = make_baskets(rng, len(cust))
    return cust, day, X, rate


def unit_matrix(cust, day, X, D):
    """D＝0 なら1回の買い物、そうでなければ D 日分を客ごとにまとめる。来た回数も返す。"""
    if D == 0:
        return X, np.ones(len(X), int)
    m = day < D
    c, Xm = cust[m], X[m]
    starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
    U = np.maximum.reduceat(Xm, starts, axis=0)
    trips = np.diff(np.r_[starts, len(c)])
    return U, trips


def measure(U, trips):
    co, n = counts(U)
    N = len(U)
    c = co[IU].astype(float)
    na, nb = n[IU[0]].astype(float), n[IU[1]].astype(float)
    exp = na * nb / N
    boost = np.where(exp > 0, c / np.maximum(exp, 1e-12), 0.0)
    # 来た回数の層（1・2・3・4・5〜6・7〜9・10〜14・15以上）でそろえた見込み
    edges = [1, 2, 3, 4, 5, 7, 10, 15, 10 ** 6]
    exp_s = np.zeros(len(c))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (trips >= lo) & (trips < hi)
        if m.sum() == 0:
            continue
        ns = U[m].sum(0).astype(float)
        exp_s += ns[IU[0]] * ns[IU[1]] / m.sum()
    adj = np.where(exp_s > 0, c / np.maximum(exp_s, 1e-12), 0.0)
    un = (~IS_TRUE) & (exp >= 5)
    sc = np.where(c >= MIN_CO, boost, -np.inf)
    top = np.lexsort((np.arange(len(sc)), -sc))[:TOP]
    sca = np.where(c >= MIN_CO, adj, -np.inf)
    topa = np.lexsort((np.arange(len(sca)), -sca))[:TOP]
    return {"units": int(N), "mean_items": float(U.sum(1).mean()), "mean_trips": float(trips.mean()),
            "true_boost_median": float(np.median(boost[IS_TRUE])), "true_boost_min": float(boost[IS_TRUE].min()),
            "unlinked_n": int(un.sum()), "unlinked_share_gt1": float((boost[un] > 1).mean()),
            "unlinked_median": float(np.median(boost[un])), "unlinked_share_gt1_2": float((boost[un] > 1.2).mean()),
            "unlinked_p95": float(np.percentile(boost[un], 95)),
            "top20_true": int(IS_TRUE[top].sum()),
            "adj_true_median": float(np.median(adj[IS_TRUE])), "adj_unlinked_median": float(np.median(adj[un])),
            "adj_unlinked_share_gt1": float((adj[un] > 1).mean()), "adj_top20_true": int(IS_TRUE[topa].sum()),
            "true_boost_each": boost[IS_TRUE].tolist(), "true_adj_each": adj[IS_TRUE].tolist()}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "customers": M, "days": DAYS, "reps": REPS, "top": TOP, "min_together": MIN_CO}
    keys = None
    acc = {D: [] for D in WINDOWS}
    first = None
    for rep in range(REPS):
        cust, day, X, rate = make_trips(rng)
        for D in WINDOWS:
            U, trips = unit_matrix(cust, day, X, D)
            acc[D].append(measure(U, trips))
        if rep == 0:
            first = (cust, day, X, rate)
    rows = []
    for D in WINDOWS:
        a = acc[D]
        row = {"unit": "trip" if D == 0 else f"customer_{D}d", "days": D}
        for k in a[0]:
            if k.endswith("_each"):
                continue
            row[k] = r(np.mean([x[k] for x in a]), 4 if "share" in k else 3)
        row["top20_true_min"] = int(min(x["top20_true"] for x in a)); row["top20_true_max"] = int(max(x["top20_true"] for x in a))
        rows.append(row)
    win = pd.DataFrame(rows)
    win.to_csv(RES / "by_window.csv", index=False)
    res["by_window"] = win.set_index("unit").to_dict(orient="index")
    # 本当の12組（12回の平均）
    pr = []
    tl = [(min(a, b) - 1, max(a, b) - 1) for a, b in PAIRS]
    order = [list(zip(*IU)).index(t) for t in tl]
    idx_true = np.where(IS_TRUE)[0]
    for (a, b), t in zip(PAIRS, tl):
        k = list(idx_true).index(list(zip(*IU)).index(t))
        row = {"item_a": NAMES[a - 1], "item_b": NAMES[b - 1]}
        for D in WINDOWS:
            nm = "trip" if D == 0 else f"{D}d"
            row[f"boost_{nm}"] = r(np.mean([x["true_boost_each"][k] for x in acc[D]]), 3)
        row["adj_30d"] = r(np.mean([x["true_adj_each"][k] for x in acc[30]]), 3)
        pr.append(row)
    tp = pd.DataFrame(pr)
    tp.to_csv(RES / "true_pairs_by_window.csv", index=False)

    # データ：1回目の客と買い物
    cust, day, X, rate = first
    pd.DataFrame({"customer_id": np.arange(1, M + 1), "visit_prob_per_day": np.round(rate, 5),
                  "trips_30d": np.bincount(cust[day < 30], minlength=M), "trips_90d": np.bincount(cust, minlength=M)}
                 ).to_csv(DATA / "customers_first.csv", index=False)
    m30 = day < 30
    pd.DataFrame({"customer_id": cust[m30] + 1, "day": day[m30] + 1,
                  "items": [" ".join(NAMES[j] for j in np.where(x)[0]) for x in X[m30]]}).to_csv(DATA / "trips_first_30d.csv", index=False)

    # 確かめ：12通り（30日分）
    grows = []
    for shape in [None, 2.0, 1.0, 0.5]:
        for pw in [0.75, 1.5, 3.0]:
            a2 = {"trip": [], "c30": []}
            for _ in range(4):
                cust, day, X, _r = make_trips(rng, pw, shape)
                a2["trip"].append(measure(*unit_matrix(cust, day, X, 0)))
                a2["c30"].append(measure(*unit_matrix(cust, day, X, 30)))
            row = {"visit_spread": "none" if shape is None else f"shape_{shape}", "visits_per_week": pw}
            for u in ["trip", "c30"]:
                for k in ["true_boost_median", "unlinked_median", "unlinked_share_gt1", "top20_true", "adj_unlinked_median",
                          "adj_unlinked_share_gt1", "adj_top20_true", "mean_trips"]:
                    row[f"{u}_{k}"] = r(np.mean([x[k] for x in a2[u]]), 4)
            grows.append(row)
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid12.csv", index=False)
    res["grid12"] = {c + "_range": [r(grid[c].min(), 4), r(grid[c].max(), 4)] for c in
                     ["trip_true_boost_median", "c30_true_boost_median", "c30_unlinked_median", "c30_unlinked_share_gt1",
                      "c30_top20_true", "c30_adj_unlinked_median", "c30_adj_unlinked_share_gt1", "trip_unlinked_share_gt1"]}
    g0 = grid[grid.visit_spread == "none"]
    res["grid12"]["no_spread_c30_unlinked_share_gt1_range"] = [r(g0.c30_unlinked_share_gt1.min(), 4), r(g0.c30_unlinked_share_gt1.max(), 4)]
    gs = grid[grid.visit_spread != "none"]
    res["grid12"]["spread_c30_unlinked_share_gt1_range"] = [r(gs.c30_unlinked_share_gt1.min(), 4), r(gs.c30_unlinked_share_gt1.max(), 4)]

    # 図1：日数ごとの持ち上げの度合い
    xl = ["1回の\n買い物"] + [f"{D}日分" for D in WINDOWS[1:]]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(WINDOWS))
    ax.plot(x, win.true_boost_median, "o-", color=ORANGE, label="本当の12組（中央値）")
    ax.plot(x, win.unlinked_median, "o-", color=GRAY, label="結びつきを置いていない組（中央値）")
    ax.plot(x, win.adj_unlinked_median, "o--", color=BLUE, label="結びつきを置いていない組を来た回数でそろえた度合い（中央値）")
    for xi, v in zip(x, win.true_boost_median):
        ax.text(xi + 0.08, v * 1.05, f"{v:.3f}", ha="left", va="bottom", fontsize=8.5, color=ORANGE)
    for xi, v in zip(x, win.unlinked_median):
        ax.text(xi + 0.12, v * (0.97 if xi == 0 else 1.04), f"{v:.3f}", ha="left", va="top" if xi == 0 else "bottom", fontsize=8.5, color=GRAY)
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.7, 14)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("持ち上げの度合い（対数、1＝結びつきなし並み）")
    ax.set_title("数える単位と日数で、持ち上げの度合いはどう動くか（12回の平均）")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "a1427_boost_by_window.png", SRC)

    # 図2：結びつきを置いていない組で1を超えた割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = 0.38
    b1 = ax.bar(x - w / 2, win.unlinked_share_gt1 * 100, w, color=GRAY, label="そのままの持ち上げの度合い")
    b2 = ax.bar(x + w / 2, win.adj_unlinked_share_gt1 * 100, w, color=BLUE, label="来た回数でそろえた度合い")
    for bb in [b1, b2]:
        for bi in bb:
            ax.text(bi.get_x() + bi.get_width() / 2, bi.get_height() + 1, f"{bi.get_height():.4g}%", ha="center", fontsize=7.2)
    ax.set_ylim(0, 105)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("1を超えた組の割合（%）")
    ax.set_title("結びつきを置いていない組で、度合いが1を超えた割合（12回の平均）")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "a1427_unlinked_gt1.png", SRC + "。見込みの数が5以上の組")

    # 図3：12通り（30日分）
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labs = {"none": "散らばりなし", "shape_2.0": "散らばり小", "shape_1.0": "散らばり中（基本）", "shape_0.5": "散らばり大"}
    cols = {0.75: LIGHT, 1.5: BLUE, 3.0: INK}
    xs = np.arange(4); w = 0.26
    for i, pw in enumerate([0.75, 1.5, 3.0]):
        g = grid[grid.visits_per_week == pw]
        ax.bar(xs + (i - 1) * w, g.c30_unlinked_share_gt1 * 100, w, color=cols[pw], label=f"来る回数 週{pw}回")
    ax.set_xticks(xs); ax.set_xticklabels([labs[v] for v in grid.visit_spread.unique()])
    ax.set_xlabel("客ごとの来る回数の散らばり", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("1を超えた組の割合（%）")
    ax.set_title("30日分でまとめたとき、結びつきを置いていない組で1を超えた割合（各4回）", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "a1427_grid.png", SRC)

    rs = r(time.time() - t0, 1)
    with open(RES / "a1427_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(win.T.to_string()); print(tp.to_string()); print(grid.T.to_string()); print(json.dumps(res["grid12"], ensure_ascii=False)); print("sec", rs)


if __name__ == "__main__":
    main()
