"""1693 区画どうしの距離をまっすぐの距離で見積もると、棚をよけて歩く道のりをどれだけ少なく見るのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。
  まっすぐの距離：2点の座標（x＝3(通路−1)、y＝区画の位置）のユークリッド距離
  道のり：同じ通路は |y1−y2|、違う通路は |x1−x2|＋min(y1＋y2, 40−y1−y2)
①出口と400区画のすべての2点の組（401×400÷2＝80,200組）で 道のり÷まっすぐ
②1件ずつ取るとき（k＝1、置き方は品番の順）、いちばん短い回る順（1694 と同じ決め方）のまま、
  区間ごとにまっすぐで測った合計と道のりの合計の比
確かめ：通路の間隔2m・4m（①と②）、置き方を出る割合の順（②）。場面の乱数は使わない（種1693 は使う所がない）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    layout_by_number, layout_by_score, AISLE_LEN, N_ORDERS, N_AISLES, CELLS)

SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689）"
GAPS = [2.0, 3.0, 4.0]


def r4(x):
    return float(round(float(x), 4))


def walk_matrix(a, y, gap, length=AISLE_LEN):
    a = np.asarray(a); y = np.asarray(y, dtype=float)
    same = a[:, None] == a[None, :]
    dy = np.abs(y[:, None] - y[None, :])
    ys = y[:, None] + y[None, :]
    other = gap * np.abs(a[:, None] - a[None, :]) + np.minimum(ys, 2 * length - ys)
    return np.where(same, dy, other)


def straight_matrix(a, y, gap):
    x = gap * (np.asarray(a) - 1.0)
    y = np.asarray(y, dtype=float)
    return np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])


def shortest_tour(D):
    """1694 と同じ：0 が出口、1..n が品（品番の小さい順）。いちばん短い回る順（同じ長さなら、品番を回る順に並べた列が辞書順でいちばん先）"""
    n = D.shape[0] - 1
    if n == 1:
        return [1], float(D[0, 1] + D[1, 0])
    full = (1 << n) - 1
    g = np.full((1 << n, n), np.inf)
    g[full] = D[1:, 0]
    bits = 1 << np.arange(n)
    for mask in range(full - 1, 0, -1):
        inm = (mask & bits) > 0
        rem = np.nonzero(~inm)[0]
        nxt = g[mask | bits[rem], rem]
        js = np.nonzero(inm)[0]
        g[mask, js] = (D[1 + js][:, 1 + rem] + nxt[None, :]).min(axis=1)
    best = float((D[0, 1:] + g[bits, np.arange(n)]).min())
    order, cur, mask, left = [], 0, 0, best
    for _ in range(n):
        for k in range(n):
            if mask & (1 << k):
                continue
            c = D[cur, 1 + k] + g[mask | (1 << k), k]
            if abs(c - left) < 1e-9:
                order.append(1 + k)
                left -= D[cur, 1 + k]
                cur, mask = 1 + k, mask | (1 << k)
                break
    return order, best


def all_points():
    """出口（通路1・y＝0）と400区画（通路・側・区画の順）"""
    a, side, j = [1], [-1], [0]
    for ai in range(1, N_AISLES + 1):
        for sd in (0, 1):
            for jj in range(1, CELLS + 1):
                a.append(ai); side.append(sd); j.append(jj)
    a = np.array(a); side = np.array(side); j = np.array(j)
    y = np.where(j == 0, 0.0, j - 0.5)
    return a, side, j, y


def pairs_stats(gap):
    a, side, j, y = all_points()
    W = walk_matrix(a, y, gap)
    S = straight_matrix(a, y, gap)
    iu = np.triu_indices(len(a), 1)
    w, s = W[iu], S[iu]
    zero = s == 0
    ratio = w[~zero] / s[~zero]
    da = np.abs(a[iu[0]] - a[iu[1]])[~zero]
    exit_pair = (iu[0] == 0)[~zero]
    out = {"gap_m": gap, "pairs_all": int(len(w)), "pairs_zero_both": int(zero.sum()), "pairs_used": int(len(ratio)),
           "ratio_mean": r4(ratio.mean()), "ratio_median": r4(np.median(ratio)), "ratio_q90": r4(np.quantile(ratio, 0.9)),
           "ratio_max": r4(ratio.max()), "share_ratio_eq1_pct": r4(100 * (ratio < 1 + 1e-12).mean()),
           "share_ratio_ge2_pct": r4(100 * (ratio >= 2).mean()), "share_ratio_ge3_pct": r4(100 * (ratio >= 3).mean()),
           "sum_straight_over_sum_walk": r4(s[~zero].sum() / w[~zero].sum()),
           "underestimate_total_pct": r4(100 * (1 - s[~zero].sum() / w[~zero].sum())),
           "underestimate_mean_pct": r4(100 * (1 - 1 / ratio).mean()),
           "exit_pairs_ratio_mean": r4(ratio[exit_pair].mean()), "exit_pairs_ratio_max": r4(ratio[exit_pair].max())}
    by_da = []
    for d in range(N_AISLES):
        sel = da == d
        by_da.append({"gap_m": gap, "aisles_apart": d, "pairs": int(sel.sum()), "ratio_mean": r4(ratio[sel].mean()),
                      "ratio_median": r4(np.median(ratio[sel])), "ratio_max": r4(ratio[sel].max()),
                      "ratio_min": r4(ratio[sel].min())})
    # いちばん大きい比の組
    k = int(np.argmax(ratio))
    ii, jj = iu[0][~zero][k], iu[1][~zero][k]
    out["max_pair"] = {"aisle_1": int(a[ii]), "y_1": float(y[ii]), "aisle_2": int(a[jj]), "y_2": float(y[jj]),
                       "walk_m": float(W[ii, jj]), "straight_m": r4(S[ii, jj])}
    return out, by_da, ratio


def order_stats(f, aisle_of, y_of, gap):
    ptr, items = f["ptr"], f["items"]
    rows = []
    for i in range(N_ORDERS):
        it = np.sort(items[ptr[i]:ptr[i + 1]])
        aa = np.r_[1, aisle_of[it - 1]]; yy = np.r_[0.0, y_of[it - 1]]
        D = walk_matrix(aa, yy, gap)
        S = straight_matrix(aa, yy, gap)
        o, L = shortest_tour(D)
        path = [0] + o + [0]
        st = float(sum(S[path[q], path[q + 1]] for q in range(len(path) - 1)))
        rows.append({"order": i + 1, "lines": len(it), "aisles": len(set(aisle_of[it - 1].tolist())),
                     "walk_m": L, "straight_same_route_m": st})
    df = pd.DataFrame(rows)
    df["ratio"] = df.walk_m / df.straight_same_route_m
    df["under_pct"] = 100 * (1 - df.straight_same_route_m / df.walk_m)
    tw, ts = df.walk_m.sum(), df.straight_same_route_m.sum()
    by = []
    for n, g in df.groupby("lines"):
        by.append({"lines": int(n), "orders": int(len(g)), "per_order_walk": r4(g.walk_m.mean()),
                   "per_order_straight": r4(g.straight_same_route_m.mean()),
                   "under_total_pct": r4(100 * (1 - g.straight_same_route_m.sum() / g.walk_m.sum())),
                   "under_mean_pct": r4(g.under_pct.mean())})
    by_m = []
    for m, g in df.groupby("aisles"):
        by_m.append({"aisles": int(m), "orders": int(len(g)),
                     "under_total_pct": r4(100 * (1 - g.straight_same_route_m.sum() / g.walk_m.sum()))})
    out = {"per_order_walk": r4(tw / N_ORDERS), "per_order_straight_same_route": r4(ts / N_ORDERS),
           "walk_over_straight_total": r4(tw / ts), "underestimate_total_pct": r4(100 * (1 - ts / tw)),
           "under_mean_pct": r4(df.under_pct.mean()), "under_median_pct": r4(df.under_pct.median()),
           "under_q10_pct": r4(np.quantile(df.under_pct, 0.1)), "under_q90_pct": r4(np.quantile(df.under_pct, 0.9)),
           "under_max_pct": r4(df.under_pct.max()), "share_no_under_pct": r4(100 * (df.under_pct < 1e-9).mean()),
           "by_lines": by, "by_aisles": by_m}
    return out, df


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)

    pair_res, by_da_all, ratios = {}, [], {}
    for gp in GAPS:
        o, b, r = pairs_stats(gp)
        pair_res[str(gp)] = o
        by_da_all += b
        ratios[gp] = r
    pd.DataFrame(by_da_all).to_csv(RES / "pairs_by_aisles_apart.csv", index=False)

    ord_res, dfs = {}, {}
    lay_num = layout_by_number()
    lay_pop = layout_by_score(f["p"])
    for name, (aa, yy), gp in (("number_gap3", lay_num, 3.0), ("popular_gap3", lay_pop, 3.0),
                               ("number_gap2", lay_num, 2.0), ("number_gap4", lay_num, 4.0)):
        o, df = order_stats(f, aa, yy, gp)
        ord_res[name] = o
        dfs[name] = df
    dfs["number_gap3"].to_csv(DATA / "orders_number_gap3.csv", index=False, float_format="%.4f")
    rows = []
    for name, o in ord_res.items():
        for b in o["by_lines"]:
            rows.append({"case": name, **b})
    pd.DataFrame(rows).to_csv(RES / "orders_by_lines.csv", index=False)

    # 比の分布（間隔3m）を results にも置く
    r3 = ratios[3.0]
    edges = np.arange(1.0, 8.0, 0.5)
    h, _ = np.histogram(r3, bins=edges)
    hist = pd.DataFrame({"ratio_from": edges[:-1], "ratio_to": edges[1:], "pairs": h,
                         "share_pct": np.round(100 * h / len(r3), 4)})
    hist.to_csv(RES / "pairs_ratio_hist_gap3.csv", index=False)

    out = {"field_check": got, "field_check_ok": ok, "pairs": pair_res, "orders": ord_res, "seed_field": 1689}
    with open(RES / "a1693_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：ある区画から見た 道のり÷まっすぐ（通路5の区画10＝x12m・y9.5m から）
    a, side, j, y = all_points()
    W = walk_matrix(a, y, 3.0); S = straight_matrix(a, y, 3.0)
    ref = int(np.nonzero((a == 5) & (side == 0) & (j == 10))[0][0])
    grid = np.full((CELLS, N_AISLES), np.nan)
    for q in range(1, len(a)):
        if side[q] != 0 or q == ref:
            continue
        grid[j[q] - 1, a[q] - 1] = W[ref, q] / S[ref, q]
    gdf = pd.DataFrame(np.round(grid, 4), columns=[f"aisle_{c}" for c in range(1, N_AISLES + 1)])
    gdf.insert(0, "cell", range(1, CELLS + 1))
    gdf.to_csv(RES / "ratio_map_from_aisle5_cell10.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    im = ax.imshow(grid, origin="lower", cmap="Blues", vmin=1, vmax=np.nanmax(grid), aspect="auto",
                   extent=(0.5, N_AISLES + 0.5, 0.5, CELLS + 0.5))
    ax.scatter([5], [10], marker="*", color=ORANGE, s=180, zorder=3)
    for col in range(N_AISLES):
        for row in (0, 4, 9, 14, 19):
            v = grid[row, col]
            if not np.isnan(v):
                ax.text(col + 1, row + 1, f"{v:.4f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 4 else INK)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("道のり÷まっすぐの距離")
    ax.set_xticks(range(1, N_AISLES + 1))
    ax.set_xlabel("通路の番号（間隔3m）")
    ax.set_ylabel("区画の番号（手前1・奥20）")
    ax.set_title("通路5の区画10（★）から各区画への 道のり÷まっすぐ\n（同じ通路は1倍、隣の通路の同じ高さがいちばん大きい）", fontsize=11.5)
    save(fig, "a1693_ratio_map_from_one_slot.png", SRC, y=-0.03)

    # 図2：何通路離れているかごとの比の平均（間隔2・3・4m）
    bd = pd.DataFrame(by_da_all)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.27
    for i, (gp, col) in enumerate(zip(GAPS, (LIGHT, BLUE, ORANGE))):
        b = bd[bd.gap_m == gp]
        ax.bar(b.aisles_apart + (i - 1) * w, b.ratio_mean, w, color=col, label=f"通路の間隔{gp:g}m")
    b3 = bd[bd.gap_m == 3.0]
    for x in b3.itertuples():
        ax.text(x.aisles_apart, x.ratio_mean + 0.08, f"{x.ratio_mean:.4f}", ha="center", fontsize=7)
    ax.set_xticks(range(N_AISLES))
    ax.set_xlabel("2点が何通路離れているか（0は同じ通路、出口は通路1として数える）")
    ax.set_ylabel("道のり÷まっすぐの距離（組の平均）")
    ax.set_ylim(0, None)
    ax.set_title("区画どうしの 道のり÷まっすぐ（数字は間隔3m）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1693_ratio_by_aisles_apart.png", SRC)

    # 図3：1件ずつ取るときに少なく見る割合（品数ごと）
    ob = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.38
    for i, (name, col, lab) in enumerate((("number_gap3", BLUE, "品番の順"), ("popular_gap3", ORANGE, "出る割合の順"))):
        b = ob[ob.case == name]
        ax.bar(b.lines + (i - 0.5) * w, b.under_total_pct, w, color=col, label=f"置き方：{lab}")
        for x in b.itertuples():
            ax.text(x.lines + (i - 0.5) * w, x.under_total_pct + 0.4, f"{x.under_total_pct:.4f}", ha="center",
                    fontsize=6.5, rotation=90, va="bottom")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("1件の品数（品数9・10は注文が少ない）")
    ax.set_ylabel("少なく見る割合（%）")
    ax.set_ylim(0, 58)
    ax.set_title("同じ回る順をまっすぐの距離で測ると、道のりより何%短く出るか（1件ずつ、間隔3m）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1693_order_under_by_lines.png", SRC)

    print(json.dumps({"check": got, "ok": ok}, ensure_ascii=False))
    print(json.dumps(pair_res, ensure_ascii=False, indent=0))
    for k, v in ord_res.items():
        v = dict(v); bl = v.pop("by_lines"); bm = v.pop("by_aisles")
        print(k, json.dumps(v, ensure_ascii=False)); print(bl); print(bm)
    print(b3.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
