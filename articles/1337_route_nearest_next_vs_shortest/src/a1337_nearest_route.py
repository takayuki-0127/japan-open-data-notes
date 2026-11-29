"""1337 配送の回る順を、いまいる所からいちばん近い所へ順にたどる決め方で作ると、いちばん短い回る順より距離は何%長くなるのか？（架空のデータ）

作成者が置いた架空の配送。10km四方の区域に、拠点1か所と届け先 n 軒を置く。車は拠点を出て、全部の届け先を1回ずつ回り、拠点に戻る。
回る順の決め方：
 ①近い所から順に：いまいる所から、まだ行っていない届け先のうちいちばん近い所へ行く。全部回ったら拠点に戻る
 ②いちばん短い回る順：すべての回る順の中で、合計の距離がいちばん短いもの（届け先の組ごとに短い道のりを表にして厳密に求める）
(1) 基本：届け先12軒、区域の中に等しい確率で散らばる、距離はまっすぐの距離、拠点は区域の真ん中。300日
(2) 確かめ：届け先 5・8・12・14軒 × 散らばり方（等しく／3つの固まり）× 距離（まっすぐ／碁盤の目の道のり）× 拠点（真ん中／角）の32通り（各100日）
"""
import json
import time
from itertools import permutations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1337
SRC = "架空の配送の届け先（作成者が置いた区域・軒数からの乱数、seed 1337）"
SIDE = 10.0


def r(x, d=4):
    return None if x is None else round(float(x), d)


def make(rng, n, layout, depot):
    if layout == "even":
        P = rng.uniform(0, SIDE, size=(n, 2))
    else:
        C = rng.uniform(2, 8, size=(3, 2))
        g = rng.integers(0, 3, size=n)
        P = np.clip(C[g] + rng.normal(0, 0.8, size=(n, 2)), 0, SIDE)
    H = np.array([SIDE / 2, SIDE / 2]) if depot == "center" else np.array([0.0, 0.0])
    return H, P


def dist(X, Y, kind):
    d = X[:, None, :] - Y[None, :, :]
    return np.sqrt((d ** 2).sum(-1)) if kind == "straight" else np.abs(d).sum(-1)


def nearest_route(D0, D):
    n = len(D0)
    left = set(range(n))
    cur = int(np.argmin(D0))
    order, legs = [cur], [D0[cur]]
    left.remove(cur)
    while left:
        cand = sorted(left)
        nxt = cand[int(np.argmin(D[cur, cand]))]
        legs.append(D[cur, nxt])
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    legs.append(D0[cur])
    return order, np.array(legs)


_LAYERS = {}


def layers(n):
    """回り終えた届け先の組を、組の大きさごとに、最後の届け先 k とその前の組に分けておく"""
    if n not in _LAYERS:
        masks = np.arange(1 << n)
        pc = np.zeros(1 << n, dtype=np.int64)
        for b in range(n):
            pc += (masks >> b) & 1
        out = {}
        for size in range(2, n + 1):
            T = masks[pc == size]
            out[size] = [(k, T[(T >> k) & 1 == 1], T[(T >> k) & 1 == 1] ^ (1 << k)) for k in range(n)]
        _LAYERS[n] = out
    return _LAYERS[n]


def shortest_route(D0, D):
    """届け先の組（どこを回り終えたか）と最後にいる届け先ごとに、短い道のりを表にする"""
    n = len(D0)
    N = 1 << n
    dp = np.full((N, n), np.inf)
    par = np.full((N, n), -1, dtype=np.int64)
    for j in range(n):
        dp[1 << j, j] = D0[j]
    for size in range(2, n + 1):
        for k, sel, prev in layers(n)[size]:
            cand = dp[prev, :] + D[:, k]
            dp[sel, k] = cand.min(1)
            par[sel, k] = cand.argmin(1)
    full = N - 1
    tot = dp[full, :] + D0
    last = int(np.argmin(tot))
    # 順をたどり直す
    order, m, j = [], full, last
    while j >= 0:
        order.append(j)
        pj = par[m, j]
        m ^= (1 << j)
        j = int(pj) if m else -1
    order = order[::-1]
    legs = [D0[order[0]]] + [D[order[i], order[i + 1]] for i in range(n - 1)] + [D0[order[-1]]]
    return order, np.array(legs), float(tot[last])


def brute(D0, D):
    n = len(D0)
    best = np.inf
    for p in permutations(range(n)):
        L = D0[p[0]] + D0[p[-1]] + sum(D[p[i], p[i + 1]] for i in range(n - 1))
        best = min(best, L)
    return best


def run(rng, days, n, layout, kind, depot):
    rows = []
    for d in range(days):
        H, P = make(rng, n, layout, depot)
        D0 = dist(H[None, :], P, kind)[0]
        D = dist(P, P, kind)
        _, legs_near = nearest_route(D0, D)
        _, legs_short, Ls = shortest_route(D0, D)
        Ln = legs_near.sum()
        rows.append({"day": d + 1, "nearest_km": Ln, "shortest_km": Ls, "longer_pct": (Ln / Ls - 1) * 100,
                     "nearest_last_leg_km": legs_near[-1], "shortest_last_leg_km": legs_short[-1],
                     "nearest_longest_leg_km": legs_near.max(), "shortest_longest_leg_km": legs_short.max(),
                     "same": bool(abs(Ln - Ls) < 1e-9)})
    return pd.DataFrame(rows)


def summarize(df):
    lp = df["longer_pct"]
    return {
        "days": int(len(df)),
        "nearest_km_mean": r(df["nearest_km"].mean(), 3), "shortest_km_mean": r(df["shortest_km"].mean(), 3),
        "longer_pct_of_means": r((df["nearest_km"].mean() / df["shortest_km"].mean() - 1) * 100, 2),
        "longer_pct_mean": r(lp.mean(), 2), "longer_pct_median": r(lp.median(), 2),
        "longer_pct_p90": r(np.percentile(lp, 90), 2), "longer_pct_max": r(lp.max(), 2),
        "same_as_shortest_pct": r(df["same"].mean() * 100, 2),
        "over_20pct_days_pct": r((lp > 20).mean() * 100, 2),
        "nearest_last_leg_km_mean": r(df["nearest_last_leg_km"].mean(), 3), "shortest_last_leg_km_mean": r(df["shortest_last_leg_km"].mean(), 3),
        "nearest_last_leg_share_pct": r((df["nearest_last_leg_km"] / df["nearest_km"]).mean() * 100, 2),
        "shortest_last_leg_share_pct": r((df["shortest_last_leg_km"] / df["shortest_km"]).mean() * 100, 2),
        "nearest_over_shortest_last_leg_ratio": r(df["nearest_last_leg_km"].mean() / df["shortest_last_leg_km"].mean(), 3),
        "nearest_longest_leg_km_mean": r(df["nearest_longest_leg_km"].mean(), 3), "shortest_longest_leg_km_mean": r(df["shortest_longest_leg_km"].mean(), 3),
    }


LAYOUT = {"even": "等しく散らばる", "cluster": "3つの固まり"}
KIND = {"straight": "まっすぐの距離", "grid": "碁盤の目の道のり"}
DEPOT = {"center": "真ん中", "corner": "角"}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base = run(rng, 300, 12, "even", "straight", "center")
    base.to_csv(DATA / "days_base.csv", index=False)
    bsum = summarize(base)

    # 確かめ：表の答えを、すべての順を並べて調べた値と照らす（届け先7軒、50日）
    chk = []
    for _ in range(50):
        H, P = make(rng, 7, "even", "center")
        D0 = dist(H[None, :], P, "straight")[0]
        D = dist(P, P, "straight")
        chk.append(abs(shortest_route(D0, D)[2] - brute(D0, D)) < 1e-9)
    check_brute = bool(all(chk))

    grid = []
    for n in [5, 8, 12, 14]:
        for layout in ["even", "cluster"]:
            for kind in ["straight", "grid"]:
                for depot in ["center", "corner"]:
                    g = run(rng, 100, n, layout, kind, depot)
                    grid.append({"n": n, "layout": layout, "distance": kind, "depot": depot, **summarize(g)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_of(df, col):
        return [r(df[col].min(), 2), r(df[col].max(), 2)]

    by_n = grid.groupby("n")
    main_json = {
        "setting": {"area_km": "10×10", "base_stops": 12, "base_layout": "等しく散らばる", "base_distance": "まっすぐの距離",
                    "base_depot": "真ん中", "base_days": 300, "grid_days": 100, "seed": SEED},
        "base": bsum,
        "check_shortest_equals_all_orders_7stops_50days": check_brute,
        "grid_all": {"longer_pct_mean_range": rng_of(grid, "longer_pct_mean"),
                     "longer_pct_p90_range": rng_of(grid, "longer_pct_p90"),
                     "longer_pct_max_range": rng_of(grid, "longer_pct_max"),
                     "same_as_shortest_pct_range": rng_of(grid, "same_as_shortest_pct")},
        "grid_last_leg_share": {"nearest_range": rng_of(grid, "nearest_last_leg_share_pct"),
                                "shortest_range": rng_of(grid, "shortest_last_leg_share_pct"),
                                "nearest_larger_all": bool((grid["nearest_last_leg_share_pct"] > grid["shortest_last_leg_share_pct"]).all())},
        "grid_by_n": {int(k): {"longer_pct_mean_range": rng_of(v, "longer_pct_mean"),
                               "same_as_shortest_pct_range": rng_of(v, "same_as_shortest_pct")} for k, v in by_n},
        "grid_by_layout": {k: {"longer_pct_mean_range": rng_of(v, "longer_pct_mean")} for k, v in grid.groupby("layout")},
        "grid_by_distance": {k: {"longer_pct_mean_range": rng_of(v, "longer_pct_mean")} for k, v in grid.groupby("distance")},
        "grid_by_depot": {k: {"longer_pct_mean_range": rng_of(v, "longer_pct_mean")} for k, v in grid.groupby("depot")},
    }
    # 図1：基本の300日の「何%長いか」の分かれ方
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(0, np.ceil(base["longer_pct"].max() / 5) * 5 + 5, 5)
    ax.hist(base["longer_pct"], bins=bins, color=BLUE, edgecolor="white")
    ax.axvline(bsum["longer_pct_mean"], color=ORANGE, lw=2)
    ax.text(bsum["longer_pct_mean"] + 0.8, ax.get_ylim()[1] * 0.9, f"平均 {bsum['longer_pct_mean']:.2f}%", color=ORANGE, fontsize=10)
    ax.set_xlabel("近い所から順にたどった距離が、いちばん短い回る順より何%長いか")
    ax.set_ylabel("日数")
    ax.set_ylim(0, None)
    ax.set_title("届け先12軒・300日（区域に等しく散らばる、まっすぐの距離）")
    save(fig, "a1337_base_hist.png", SRC)

    # 図2：例の1日の回る順（中央値に近い日）
    k = int((base["longer_pct"] - base["longer_pct"].median()).abs().idxmin())
    rng_ex = np.random.default_rng(SEED)
    for _ in range(k + 1):
        H, P = make(rng_ex, 12, "even", "center")
    D0 = dist(H[None, :], P, "straight")[0]
    D = dist(P, P, "straight")
    o1, l1 = nearest_route(D0, D)
    o2, l2, L2 = shortest_route(D0, D)
    main_json["example_day"] = {"day": k + 1, "nearest_km": r(l1.sum(), 3), "shortest_km": r(L2, 3),
                                "longer_pct": r((l1.sum() / L2 - 1) * 100, 2),
                                "nearest_last_leg_km": r(l1[-1], 3), "shortest_last_leg_km": r(l2[-1], 3)}
    with open(RES / "a1337_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    for ax, o, legs, col, ttl in [(axes[0], o1, l1, ORANGE, "①近い所から順に"), (axes[1], o2, l2, BLUE, "②いちばん短い回る順")]:
        path = np.vstack([H, P[o], H])
        ax.plot(path[:, 0], path[:, 1], color=col, lw=1.8)
        ax.plot(path[-2:, 0], path[-2:, 1], color=col, lw=3.2)
        ax.scatter(P[:, 0], P[:, 1], s=28, color=INK, zorder=3)
        ax.scatter([H[0]], [H[1]], s=90, marker="s", color=GREEN, zorder=4)
        ax.set_xlim(-0.3, SIDE + 0.3)
        ax.set_ylim(-0.3, SIDE + 0.3)
        ax.set_aspect("equal")
        ax.set_xlabel("km")
        ax.set_title(f"{ttl}：{legs.sum():.3f}km（拠点へ戻る道 {legs[-1]:.3f}km）", fontsize=10.5)
    fig.suptitle(f"例の1日（{k + 1}日目、届け先12軒、■は拠点、太い線は拠点へ戻る道）", y=1.0)
    save(fig, "a1337_example_day.png", SRC)

    # 図3：軒数ごとの平均（散らばり方×距離、拠点は真ん中）
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    ns = [5, 8, 12, 14]
    xx = np.arange(len(ns))
    combos = [("even", "straight", BLUE), ("even", "grid", GREEN), ("cluster", "straight", ORANGE), ("cluster", "grid", GRAY)]
    for i, (lay, kind, col) in enumerate(combos):
        sub = grid[(grid["layout"] == lay) & (grid["distance"] == kind) & (grid["depot"] == "center")].set_index("n").loc[ns]
        bars = ax.bar(xx + (i - 1.5) * 0.2, sub["longer_pct_mean"], 0.2, color=col, label=f"{LAYOUT[lay]}・{KIND[kind]}")
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.3, f"{bb.get_height():.2f}", ha="center", fontsize=6.3, color=INK)
    ax.set_xticks(xx, [f"{n}軒" for n in ns])
    ax.set_xlabel("届け先の軒数（拠点は真ん中、各100日）")
    ax.set_ylabel("いちばん短い回る順より長い分（平均、%）")
    ax.set_ylim(0, grid["longer_pct_mean"].max() * 1.25)
    ax.set_title("近い所から順にたどった距離の、いちばん短い回る順に対する長さ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1337_grid.png", SRC)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
