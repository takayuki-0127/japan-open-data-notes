"""1694 いちばん近い区画へ順に回る決め方は、1件ずつ取るとき、いちばん短い回り方よりどれだけ長いのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。k＝1（1件ずつ）、置き方は品番の順（既定）。
  ①いちばん近い区画へ順に回る：出口から、まだ取っていない品のうち道のりのいちばん短い品へ（同じなら品番の小さい品）、最後に出口へ
  ②いちばん短い回り方：出口から全部の品を回って出口へ戻る順のうち道のりのいちばん短いもの
    （部分集合ごとに残りの最短を表にして正しく出す。同じ長さの順が複数あるときは、品番を回る順に並べた列が辞書順でいちばん先のもの）
くらべに、共通の場の既定の回り方（通路を全部通り抜ける）と奥まで入って戻る回り方の値も並べる。
確かめ：置き方を出る割合の順にする。①の同じ距離の決め方を「品番の大きい品」にする。
場面の乱数は使わない（場の注文1組だけを使う。種1694 は使う所がない）。
"""
import json
import time
from itertools import permutations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, AISLE_GAP, AISLE_LEN,
                    N_ORDERS)

SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689）"
LAYOUTS = {"number": "品番の順", "popular": "出る割合の順"}


def r4(x):
    return float(round(float(x), 4))


def dist_matrix(a, y, gap=AISLE_GAP, length=AISLE_LEN):
    """点の通路番号 a・位置 y から道のりの表（同じ通路は |y1−y2|、違う通路は |x1−x2|＋min(y1＋y2, 2L−y1−y2)）"""
    a = np.asarray(a); y = np.asarray(y, dtype=float)
    same = a[:, None] == a[None, :]
    dy = np.abs(y[:, None] - y[None, :])
    ys = y[:, None] + y[None, :]
    other = gap * np.abs(a[:, None] - a[None, :]) + np.minimum(ys, 2 * length - ys)
    return np.where(same, dy, other)


def shortest_tour(D):
    """D：0 が出口、1..n が品（品番の小さい順）。いちばん短い回る順（辞書順でいちばん先）と長さ"""
    n = D.shape[0] - 1
    if n == 1:
        return [1], float(D[0, 1] + D[1, 0])
    full = (1 << n) - 1
    g = np.full((1 << n, n), np.inf)               # g[mask, j]：mask を取り終えて品 j にいるとき、残りを回って出口までの最短
    g[full] = D[1:, 0]
    bits = 1 << np.arange(n)
    for mask in range(full - 1, 0, -1):
        inm = (mask & bits) > 0
        rem = np.nonzero(~inm)[0]
        nxt = g[mask | bits[rem], rem]            # 次に k へ行ったあとの残り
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


def nearest_tour(D, tie="small"):
    """いちばん近い品へ順に。同じ道のりなら品番の小さい品（tie="large" なら大きい品）。tie が起きたかも返す"""
    n = D.shape[0] - 1
    left = list(range(1, n + 1))
    cur, order, had_tie = 0, [], False
    while left:
        d = D[cur, left]
        mn = d.min()
        cands = [left[i] for i in np.nonzero(d == mn)[0]]
        if len(cands) > 1:
            had_tie = True
        nxt = cands[0] if tie == "small" else cands[-1]
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    return order, had_tie


def tour_len(D, order):
    path = [0] + list(order) + [0]
    return float(sum(D[path[i], path[i + 1]] for i in range(len(path) - 1)))


def run_layout(f, aisle_of, y_of):
    ptr, items = f["ptr"], f["items"]
    rows = []
    for i in range(N_ORDERS):
        it = np.sort(items[ptr[i]:ptr[i + 1]])
        D = dist_matrix(np.r_[1, aisle_of[it - 1]], np.r_[0.0, y_of[it - 1]])
        opt_order, opt = shortest_tour(D)
        nn_order, tie = nearest_tour(D, "small")
        nn = tour_len(D, nn_order)
        nn_l_order, _ = nearest_tour(D, "large")
        nn_l = tour_len(D, nn_l_order)
        rows.append({"order": i + 1, "lines": len(it), "aisles": len(set(aisle_of[it - 1].tolist())),
                     "nearest_m": nn, "shortest_m": opt, "nearest_last_leg_m": float(D[nn_order[-1], 0]),
                     "shortest_last_leg_m": float(D[opt_order[-1], 0]),
                     "shortest_first_leg_m": float(D[0, opt_order[0]]),
                     "nearest_longest_leg_m": float(max(D[p, q] for p, q in zip([0] + nn_order, nn_order + [0]))),
                     "shortest_longest_leg_m": float(max(D[p, q] for p, q in zip([0] + opt_order, opt_order + [0]))),
                     "nearest_first_leg_m": float(D[0, nn_order[0]]),
                     "nearest_had_tie": tie, "nearest_tie_large_m": nn_l})
    df = pd.DataFrame(rows)
    bid = batch_fifo(ptr, 1)
    _, s_tl = per_order_distance(ptr, items, aisle_of, y_of, bid, route="s")
    _, r_tl = per_order_distance(ptr, items, aisle_of, y_of, bid, route="return")
    df["s_shape_m"] = s_tl
    df["return_m"] = r_tl
    df["longer_pct"] = 100 * (df.nearest_m / df.shortest_m - 1)
    df["longer_tie_large_pct"] = 100 * (df.nearest_tie_large_m / df.shortest_m - 1)
    return df


def summarize(df):
    lp = df.longer_pct.values
    tot_nn, tot_opt = df.nearest_m.sum(), df.shortest_m.sum()
    by = []
    for n, g in df.groupby("lines"):
        by.append({"lines": int(n), "orders": int(len(g)), "mean_longer_pct": r4(g.longer_pct.mean()),
                   "share_equal_pct": r4(100 * (g.longer_pct < 1e-9).mean()),
                   "per_order_nearest": r4(g.nearest_m.mean()), "per_order_shortest": r4(g.shortest_m.mean()),
                   "last_leg_nearest": r4(g.nearest_last_leg_m.mean()),
                   "last_leg_shortest": r4(g.shortest_last_leg_m.mean())})
    pos = lp[lp > 1e-9]
    out = {"per_order_nearest": r4(tot_nn / N_ORDERS), "per_order_shortest": r4(tot_opt / N_ORDERS),
           "per_order_s_shape": r4(df.s_shape_m.sum() / N_ORDERS), "per_order_return": r4(df.return_m.sum() / N_ORDERS),
           "total_longer_pct": r4(100 * (tot_nn / tot_opt - 1)),
           "mean_longer_pct": r4(lp.mean()), "median_longer_pct": r4(np.median(lp)),
           "q90_longer_pct": r4(np.quantile(lp, 0.9)), "max_longer_pct": r4(lp.max()),
           "share_equal_pct": r4(100 * (lp < 1e-9).mean()), "share_over10_pct": r4(100 * (lp > 10).mean()),
           "share_over20_pct": r4(100 * (lp > 20).mean()),
           "longer_only_unequal_mean_pct": r4(pos.mean()) if len(pos) else None,
           "longer_only_unequal_median_pct": r4(np.median(pos)) if len(pos) else None,
           "extra_m_per_order": r4((tot_nn - tot_opt) / N_ORDERS),
           "last_leg_nearest_mean": r4(df.nearest_last_leg_m.mean()),
           "last_leg_shortest_mean": r4(df.shortest_last_leg_m.mean()),
           "shortest_end_leg_shorter_mean": r4(np.minimum(df.shortest_first_leg_m, df.shortest_last_leg_m).mean()),
           "shortest_end_leg_longer_mean": r4(np.maximum(df.shortest_first_leg_m, df.shortest_last_leg_m).mean()),
           "nearest_first_leg_mean": r4(df.nearest_first_leg_m.mean()),
           "last_leg_share_nearest_pct": r4(100 * df.nearest_last_leg_m.sum() / tot_nn),
           "last_leg_share_shortest_pct": r4(100 * df.shortest_last_leg_m.sum() / tot_opt),
           "longest_leg_nearest_mean": r4(df.nearest_longest_leg_m.mean()),
           "longest_leg_shortest_mean": r4(df.shortest_longest_leg_m.mean()),
           "orders_nearest_had_tie_pct": r4(100 * df.nearest_had_tie.mean()),
           "tie_large_per_order_nearest": r4(df.nearest_tie_large_m.sum() / N_ORDERS),
           "tie_large_total_longer_pct": r4(100 * (df.nearest_tie_large_m.sum() / tot_opt - 1)),
           "tie_large_mean_longer_pct": r4(df.longer_tie_large_pct.mean()),
           "shortest_le_s_shape_all": bool((df.shortest_m <= df.s_shape_m + 1e-9).all()),
           "shortest_le_return_all": bool((df.shortest_m <= df.return_m + 1e-9).all()),
           "nearest_ge_shortest_all": bool((df.nearest_m >= df.shortest_m - 1e-9).all()),
           "nearest_vs_s_shape_pct": r4(100 * (tot_nn / df.s_shape_m.sum() - 1)),
           "by_lines": by}
    return out


def brute_check(f, aisle_of, y_of, n_check=600):
    """品数7以下の注文の先頭 n_check 件で、全部の順を並べた最短と、表で出した最短（長さと辞書順の先の順）が同じか"""
    ptr, items = f["ptr"], f["items"]
    ok_len = ok_ord = cnt = 0
    for i in range(N_ORDERS):
        it = np.sort(items[ptr[i]:ptr[i + 1]])
        if len(it) > 7:
            continue
        D = dist_matrix(np.r_[1, aisle_of[it - 1]], np.r_[0.0, y_of[it - 1]])
        o, L = shortest_tour(D)
        best, best_o = None, None
        for perm in permutations(range(1, len(it) + 1)):
            l = tour_len(D, perm)
            if best is None or l < best - 1e-9:
                best, best_o = l, list(perm)
        ok_len += abs(best - L) < 1e-9
        ok_ord += best_o == o
        cnt += 1
        if cnt >= n_check:
            break
    return {"orders_checked": cnt, "same_length": int(ok_len), "same_order": int(ok_ord)}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    lay = {"number": layout_by_number(), "popular": layout_by_score(f["p"])}
    res = {}
    dfs = {}
    for ln, (a, y) in lay.items():
        df = run_layout(f, a, y)
        dfs[ln] = df
        res[ln] = summarize(df)
    chk = brute_check(f, *lay["number"])
    dfs["number"].to_csv(DATA / "orders_number_layout.csv", index=False, float_format="%.4f")
    dfs["popular"].to_csv(DATA / "orders_popular_layout.csv", index=False, float_format="%.4f")
    by = []
    for ln in lay:
        for b in res[ln]["by_lines"]:
            by.append({"layout": ln, **b})
    pd.DataFrame(by).to_csv(RES / "by_lines.csv", index=False)

    # 例の注文：品番の順で、品数5・長い分が0より大きい注文のうち、長い分が「長かった注文の中央値」にいちばん近い注文（同じなら先の注文）
    df = dfs["number"]
    m = res["number"]["longer_only_unequal_median_pct"]
    cand = df[(df.lines == 5) & (df.longer_pct > 1e-9)]
    ex = cand.iloc[(cand.longer_pct - m).abs().to_numpy().argsort(kind="stable")[0]]
    ex_i = int(ex.order) - 1
    it = np.sort(f["items"][f["ptr"][ex_i]:f["ptr"][ex_i + 1]])
    a, y = lay["number"]
    D = dist_matrix(np.r_[1, a[it - 1]], np.r_[0.0, y[it - 1]])
    o_opt, L_opt = shortest_tour(D)
    o_nn, _ = nearest_tour(D)
    example = {"order": int(ex.order), "items": it.tolist(), "aisles": a[it - 1].tolist(), "y": y[it - 1].tolist(),
               "nearest_order_items": [int(it[k - 1]) for k in o_nn], "nearest_m": r4(tour_len(D, o_nn)),
               "shortest_order_items": [int(it[k - 1]) for k in o_opt], "shortest_m": r4(L_opt),
               "longer_pct": r4(ex.longer_pct), "nearest_last_leg_m": r4(D[o_nn[-1], 0]),
               "shortest_last_leg_m": r4(D[o_opt[-1], 0]),
               "rule": "品番の順の置き方で、品数5・長い分が0より大きい注文のうち、長い分が長かった注文の中央値にいちばん近い注文（同じなら先の注文）"}

    out = {"field_check": got, "field_check_ok": ok, "check_shortest_vs_all_orders": chk,
           "main_number_layout": res["number"], "popular_layout": res["popular"], "example": example,
           "seed_field": 1689}
    with open(RES / "a1694_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：長い分の分布（品番の順）
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    lp = df.longer_pct.values
    bins = np.arange(0, np.ceil(lp.max() / 5) * 5 + 5, 5)
    eq = (lp < 1e-9).mean() * 100
    h, _ = np.histogram(lp[lp > 1e-9], bins=bins)
    ax.bar([-2.5], [eq], width=4.2, color=GRAY, label="同じ長さ（0%）")
    ax.bar(bins[:-1] + 2.5, 100 * h / len(lp), width=4.2, color=BLUE, label="長かった注文（5%刻み）")
    ax.text(-2.5, eq + 1, f"{res['number']['share_equal_pct']:.4f}%", ha="center", fontsize=8)
    ax.set_xticks([-2.5] + list(bins))
    ax.set_xticklabels(["同じ"] + [f"{int(b)}" for b in bins])
    pd.DataFrame({"bin_from_pct": np.r_[np.nan, bins[:-1]], "bin_to_pct": np.r_[np.nan, bins[1:]],
                  "kind": ["equal"] + ["longer"] * len(h), "orders": np.r_[int((lp < 1e-9).sum()), h],
                  "share_pct": np.r_[res["number"]["share_equal_pct"], np.round(100 * h / len(lp), 4)]}).to_csv(RES / "longer_hist.csv", index=False)
    ax.set_xlabel("①近い順が②いちばん短い回り方より長い分（%、0より大きい分は5%刻み）")
    ax.set_ylabel("注文の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("1件ずつ取るときの長い分（置き方：品番の順、16,000件）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1694_longer_dist.png", SRC)

    # 図2：品数ごとの長い分の平均と同じだった割合
    bl = pd.DataFrame(by)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    w = 0.38
    for i, (ln, col) in enumerate((("number", BLUE), ("popular", ORANGE))):
        b = bl[bl.layout == ln]
        axes[0].bar(b.lines + (i - 0.5) * w, b.mean_longer_pct, w, color=col, label=LAYOUTS[ln])
        axes[1].bar(b.lines + (i - 0.5) * w, b.share_equal_pct, w, color=col, label=LAYOUTS[ln])
    for ax in axes:
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("1件の品数")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("長い分の平均（%）")
    axes[0].set_title("①が②より長い分の平均")
    axes[1].set_ylabel("注文の割合（%）")
    axes[1].set_title("①と②が同じ長さだった注文")
    axes[1].set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("品数ごとの比べ（品数9・10は注文が少ない）", y=1.02)
    save(fig, "a1694_by_lines.png", SRC)

    # 図3：例の注文の回り方
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    pts = {0: (0.0, 0.0)}
    for k, n_ in enumerate(it):
        pts[k + 1] = (AISLE_GAP * (a[n_ - 1] - 1), y[n_ - 1])

    def path_xy(p, q):
        (x1, y1), (x2, y2) = pts[p], pts[q]
        if x1 == x2:
            return [x1, x2], [y1, y2]
        yy = 0.0 if (y1 + y2) <= (2 * AISLE_LEN - y1 - y2) else AISLE_LEN
        return [x1, x1, x2, x2], [y1, yy, yy, y2]

    for ax, (name, o, L) in zip(axes, (("①いちばん近い区画へ順に", o_nn, tour_len(D, o_nn)),
                                       ("②いちばん短い回り方", o_opt, L_opt))):
        for xa in range(10):
            ax.plot([AISLE_GAP * xa] * 2, [0, AISLE_LEN], color=LIGHT, lw=6, solid_capstyle="butt", zorder=0)
        seq = [0] + list(o) + [0]
        for s_ in range(len(seq) - 1):
            xs, ys = path_xy(seq[s_], seq[s_ + 1])
            last = s_ == len(seq) - 2
            ax.plot(xs, ys, color=ORANGE if last else BLUE, lw=2, zorder=2)
        for k in range(1, len(it) + 1):
            ax.scatter(*pts[k], color=INK, s=25, zorder=3)
            ax.annotate(f"{o.index(k) + 1}", pts[k], textcoords="offset points", xytext=(5, 3), fontsize=9)
        ax.scatter(0, 0, marker="s", color=GREEN, s=60, zorder=3)
        ax.set_title(f"{name}：{L:.1f}m（出口へ戻る道 {D[o[-1], 0]:.1f}m）", fontsize=11)
        ax.set_xlabel("横の位置（m、通路1〜10）")
        ax.set_xlim(-1.5, 28.5)
        ax.set_ylim(-0.8, 21)
    axes[0].set_ylabel("通路の中の位置（m、手前0・奥20）")
    fig.suptitle(f"例の注文（{ex_i + 1}件目、品数5。数字は取る順、緑の四角は出口、橙は出口へ戻る道）", y=1.02)
    save(fig, "a1694_example_route.png", SRC)

    print(json.dumps({"check": got, "ok": ok, "brute": chk}, ensure_ascii=False))
    for ln in lay:
        r = dict(res[ln]); r.pop("by_lines")
        print(ln, json.dumps(r, ensure_ascii=False))
    print(bl.to_string())
    print(json.dumps(example, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
