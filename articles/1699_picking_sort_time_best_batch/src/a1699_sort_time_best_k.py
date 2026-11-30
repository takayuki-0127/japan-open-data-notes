"""1699 まとめて取った品を後で注文ごとに分ける手間を入れると、何件まとめるのがいちばん短い時間になるのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。置き方は品番の順、回り方は通路を全部通り抜ける回り方。
まとめ方は来た順に k 件まで（k＝1〜13）、1回40品まで、回は日をまたがない。
時間＝歩く時間（1.0m/秒）＋取る時間（1行10秒）＋分ける時間（2件以上まとめた回だけ、1行あたり 2秒＋1秒×その回の件数）。
確かめ：①分ける時間の2つの係数（1行あたりの決まった分 1・2・4秒、件数1件あたり 0.5・1・2秒）②出る割合の順の置き方
③取る時間 5・20秒（いちばん短い k が動かないことの確かめ） ④場面の乱数（seed 1699）で同じ作り方の20日分を10組作り直す。
"""
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, N_ORDERS)

SEED = 1699
N_SETS = 10
KS = list(range(1, 14))
SPEED, PICK, SORT_BASE, SORT_PER = 1.0, 10.0, 2.0, 1.0
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直した注文は seed 1699）"


def r4(x):
    return float(round(float(x), 4))


def times(ptr, items, aisle, y, k, speed=SPEED, pick=PICK, sort_base=SORT_BASE, sort_per=SORT_PER):
    """1件あたりの 歩く・取る・分ける 時間（秒）と道のり"""
    bid = batch_fifo(ptr, k)
    per, tl = per_order_distance(ptr, items, aisle, y, bid)
    n_trips = int(bid.max()) + 1
    lines = np.diff(ptr)
    orders_in = np.bincount(bid, minlength=n_trips)
    lines_in = np.bincount(bid, weights=lines, minlength=n_trips)
    sort = np.where(orders_in >= 2, lines_in * (sort_base + sort_per * orders_in), 0.0)
    walk_s = tl.sum() / speed / N_ORDERS
    pick_s = pick * lines.sum() / N_ORDERS
    sort_s = sort.sum() / N_ORDERS
    return {"k": k, "per_order_m": r4(per), "trips": n_trips, "orders_per_trip": r4(N_ORDERS / n_trips),
            "walk_s": r4(walk_s), "pick_s": r4(pick_s), "sort_s": r4(sort_s), "total_s": r4(walk_s + pick_s + sort_s),
            "total_no_sort_s": r4(walk_s + pick_s)}


def best_k(rows, key="total_s"):
    v = [r[key] for r in rows]
    return rows[int(np.argmin(v))]["k"]


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    ptr, items, p = f["ptr"], f["items"], f["p"]
    a_num, y_num = layout_by_number()
    a_sh, y_sh = layout_by_score(p)

    main_rows = [times(ptr, items, a_num, y_num, k) for k in KS]
    for prev, r in zip([None] + main_rows[:-1], main_rows):
        r["walk_drop_from_prev_k_s"] = 0.0 if prev is None else r4(prev["walk_s"] - r["walk_s"])
    bk = best_k(main_rows)
    tot = {r["k"]: r["total_s"] for r in main_rows}
    near = [k for k in KS if tot[k] <= tot[bk] * 1.01]          # いちばん短い時間の1%以内に入る k

    # 確かめ①②③：係数・置き方・取る時間を変える
    grid = []
    ties = 0
    for lay, (aa, yy) in (("number", (a_num, y_num)), ("share", (a_sh, y_sh))):
        for sb in (1.0, 2.0, 4.0):
            for sp in (0.5, 1.0, 2.0):
                rr = [times(ptr, items, aa, yy, k, sort_base=sb, sort_per=sp) for k in KS]
                b = best_k(rr)
                ties += sum(1 for r in rr if r["total_s"] == rr[b - 1]["total_s"]) - 1
                grid.append({"layout": lay, "sort_base_s": sb, "sort_per_order_s": sp,
                             "best_k": b, "best_total_s": rr[b - 1]["total_s"], "k1_total_s": rr[0]["total_s"],
                             "k10_total_s": rr[9]["total_s"], "k13_total_s": rr[12]["total_s"]})
    # 取る時間を変えても、どの k でも1件あたり同じ量（1行の秒数×平均の品数）が足されるだけなので、いちばん短い k は変わらない
    pick_check = {}
    for pick in (5.0, 20.0):
        rr = [times(ptr, items, a_num, y_num, k, pick=pick) for k in KS]
        pick_check[str(pick)] = {"best_k": best_k(rr), "best_total_s": rr[best_k(rr) - 1]["total_s"]}
    share_rows = [times(ptr, items, a_sh, y_sh, k) for k in KS]
    for prev, r in zip([None] + share_rows[:-1], share_rows):
        r["walk_drop_from_prev_k_s"] = 0.0 if prev is None else r4(prev["walk_s"] - r["walk_s"])

    # 確かめ④：作り直した注文
    rng = np.random.default_rng(SEED)
    sets = []
    for s in range(N_SETS):
        sp_, si_, _ = gen_orders(rng, p, f["lam"], fast=True)
        rr = [times(sp_, si_, a_num, y_num, k) for k in KS]
        sets.append({"set": s + 1, "best_k": best_k(rr), **{f"total_k{k}": rr[k - 1]["total_s"] for k in KS}})

    # 書き出し
    keys = list(main_rows[0].keys())
    with open(RES / "by_k.csv", "w", encoding="utf-8") as fh:
        fh.write("layout," + ",".join(keys) + "\n")
        for lay, rows in (("number", main_rows), ("share", share_rows)):
            for r in rows:
                fh.write(lay + "," + ",".join(str(r[c]) for c in keys) + "\n")
    gk = list(grid[0].keys())
    with open(RES / "check_grid.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(gk) + "\n")
        for r in grid:
            fh.write(",".join(str(r[c]) for c in gk) + "\n")
    sk = list(sets[0].keys())
    with open(RES / "resample_sets.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(sk) + "\n")
        for r in sets:
            fh.write(",".join(str(r[c]) for c in sk) + "\n")
    lines = np.diff(ptr)
    with open(DATA / "field_order_lines.csv", "w", encoding="utf-8") as fh:
        fh.write("order,day,lines\n")
        for i in range(N_ORDERS):
            fh.write(f"{i + 1},{i // 800 + 1},{int(lines[i])}\n")

    gbest = [g["best_k"] for g in grid]
    main_json = {
        "field_check": got, "field_check_ok": bool(ok),
        "setting": {"walk_m_per_s": SPEED, "pick_s_per_line": PICK, "sort_base_s_per_line": SORT_BASE,
                    "sort_s_per_line_per_order": SORT_PER, "ks": KS},
        "main": {"best_k": bk, "best_total_s": tot[bk], "k1_total_s": tot[1], "k10_total_s": tot[10],
                 "k13_total_s": tot[13], "within_1pct_of_best": near,
                 "best_k_without_sort": best_k(main_rows, "total_no_sort_s"),
                 "best_over_k1": r4(tot[bk] / tot[1]), "k10_over_best": r4(tot[10] / tot[bk]),
                 "k13_over_best": r4(tot[13] / tot[bk]),
                 "no_sort_over_sort_at_best": r4(main_rows[bk - 1]["total_no_sort_s"] / tot[bk]),
                 "ties_at_best_in_any_condition": bool(ties), "by_k": main_rows},
        "share_layout": {"best_k": best_k(share_rows), "by_k": share_rows},
        "check_grid": {"n": len(grid), "best_k_min": int(min(gbest)), "best_k_max": int(max(gbest)),
                       "best_k_counts": {str(k): gbest.count(k) for k in sorted(set(gbest))},
                       "pick_check": pick_check, "best_k_by_layout": {lay: sorted(set(g["best_k"] for g in grid if g["layout"] == lay))
                                            for lay in ("number", "share")}},
        "resample": {"sets": N_SETS, "seed": SEED, "best_k": [s["best_k"] for s in sets],
                     "best_total_min": r4(min(s[f"total_k{s['best_k']}"] for s in sets)),
                     "best_total_max": r4(max(s[f"total_k{s['best_k']}"] for s in sets))},
    }
    with open(RES / "a1699_main.json", "w", encoding="utf-8") as fh:
        json.dump(main_json, fh, ensure_ascii=False, indent=1)

    # 図1：k ごとの1件あたりの時間（積み上げ）
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    w_ = np.array([r["walk_s"] for r in main_rows]); p_ = np.array([r["pick_s"] for r in main_rows])
    s_ = np.array([r["sort_s"] for r in main_rows])
    ax.bar(KS, w_, 0.7, color=BLUE, label="歩く時間")
    ax.bar(KS, p_, 0.7, bottom=w_, color=LIGHT, label="取る時間")
    ax.bar(KS, s_, 0.7, bottom=w_ + p_, color=ORANGE, label="分ける時間")
    for k, t in zip(KS, w_ + p_ + s_):
        ax.text(k, t + 1.5, f"{t:.1f}", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold" if k == bk else "normal")
    ax.set_xticks(KS)
    ax.set_xlabel("1回にまとめる件数 k")
    ax.set_ylabel("1件あたりの時間（秒）")
    ax.set_ylim(0, (w_ + p_ + s_).max() * 1.15)
    ax.set_title(f"1件あたりの時間は k＝{bk} でいちばん短い（作りどおり）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1699_time_by_k.png", SRC + "。歩く1.0m/秒、取る1行10秒、分ける1行あたり2秒＋1秒×件数。数字は小数第1位までの表示")

    # 図2：分ける時間あり・なしの合計
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(KS, [r["total_s"] for r in main_rows], "-o", color=ORANGE, label="分ける時間を入れる")
    ax.plot(KS, [r["total_no_sort_s"] for r in main_rows], "-o", color=BLUE, label="分ける時間を入れない")
    ax.plot(KS, [r["total_s"] for r in share_rows], "--s", color=GREEN, ms=4, label="分ける時間を入れる（出る割合の順の置き方）")
    ax.set_xticks(KS)
    ax.set_ylim(0, max(r["total_s"] for r in main_rows) * 1.1)
    ax.set_xlabel("1回にまとめる件数 k")
    ax.set_ylabel("1件あたりの時間（秒）")
    ax.set_title("分ける時間を入れないと、まとめるほど短く見える")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1699_with_without_sort.png", SRC + "。品番の順の置き方（緑の破線だけ出る割合の順）")

    # 図3：確かめの18通りで、いちばん短い k
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    combos = [(sb, sp) for sb in (1.0, 2.0, 4.0) for sp in (0.5, 1.0, 2.0)]
    xs = np.arange(len(combos)); w = 0.38
    for j, (lay, col, lab) in enumerate((("number", BLUE, "品番の順の置き方"), ("share", GREEN, "出る割合の順の置き方"))):
        v = [next(g["best_k"] for g in grid if g["layout"] == lay and g["sort_base_s"] == sb and g["sort_per_order_s"] == sp)
             for sb, sp in combos]
        ax.bar(xs + (j - 0.5) * w, v, w, color=col, label=lab)
        for xx, vv in zip(xs + (j - 0.5) * w, v):
            ax.text(xx, vv + 0.2, str(vv), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs, [f"{sb:g}秒\n{sp:g}秒" for sb, sp in combos], fontsize=9)
    ax.set_yticks(range(0, 15, 2))
    ax.set_ylim(0, 15.5)
    ax.set_ylabel("いちばん短い時間になる k")
    ax.set_xlabel("分ける時間：上＝1行あたりの決まった分、下＝その回の件数1件あたりの分（本文は2秒・1秒）")
    ax.set_title(f"分ける時間の係数と置き方を変えた{len(grid)}通りで、いちばん短い k（k＝1〜13 の中で）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    save(fig, "a1699_best_k_check.png", SRC + "。取る時間は1行10秒のまま", y=-0.07)
    print("done", round(time.time() - t0, 1), "s", "field ok" if ok else "FIELD MISMATCH")


if __name__ == "__main__":
    main()
