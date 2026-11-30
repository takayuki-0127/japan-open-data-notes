"""1698 同じ400区画を、20mの通路10本にするか、40mの5本・10mの20本にするかで、
1件ずつ取るときと10件まとめるときの道のりはどう変わるのか（ピッキングの道のり）

企画75の共通の場（種1689）：品400、出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。
倉庫の形を3通り（通路10本×20m（既定）・5本×40m・20本×10m。どれも間隔3m・両側に棚・400区画、出口は手前の左の端）。
置き方は品番の順（通路ごとの区画の数に合わせる）。回り方は通路を全部通り抜ける回り方。k＝1 と k＝10（来た順、1回40品まで）。
確かめ：①出る割合の順の置き方 ②奥まで入って戻る回り方 ③場面の乱数（seed 1698）で同じ作り方の20日分を10組作り直す。
"""
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, N_ORDERS, N_ITEMS,
                    AISLE_GAP)

SEED = 1698
N_SETS = 10
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直した注文は seed 1698）"
SHAPES = [("10x20", 10, 20), ("5x40", 5, 40), ("20x10", 20, 10)]   # 名前、通路の本数、通路の長さ（＝片側の区画の数）
SHAPE_JP = {"10x20": "10本×20m（既定）", "5x40": "5本×40m", "20x10": "20本×10m"}
KS = [1, 10]


def r4(x):
    return float(round(float(x), 4))


def layout(shape, how, p):
    _, n_a, L = shape
    if how == "number":
        return layout_by_number(n_aisles=n_a, cells=L)
    return layout_by_score(p, n_aisles=n_a, cells=L, gap=AISLE_GAP)


def run(ptr, items, aisle, y, n_a, L, k, route="s"):
    bid = batch_fifo(ptr, k)
    per, tl = per_order_distance(ptr, items, aisle, y, bid, route=route, n_aisles=n_a, length=float(L))
    n_trips = int(bid.max()) + 1
    bl = np.repeat(bid, np.diff(ptr))
    a = aisle[items - 1]
    has = np.zeros((n_trips, n_a), dtype=bool)
    has[bl, a - 1] = True
    m = has.sum(axis=1)
    last = n_a - np.argmax(has[:, ::-1], axis=1)            # いちばん右の通路（1始まり）
    side = 2 * AISLE_GAP * (last - 1)                         # 横に動く分（行きと帰り）
    return {"per_order_m": r4(per), "trips": n_trips, "aisles_per_trip": r4(m.mean()),
            "rightmost_aisle_mean": r4(last.mean()), "rightmost_x_mean_m": r4(AISLE_GAP * (last - 1).mean()),
            "side_per_order_m": r4(side.sum() / N_ORDERS), "inside_per_order_m": r4((tl - side).sum() / N_ORDERS),
            "per_trip_m": r4(tl.mean())}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    ptr, items, p = f["ptr"], f["items"], f["p"]

    rows = []
    for how in ("number", "share"):
        for route in ("s", "return"):
            for sh in SHAPES:
                a, y = layout(sh, how, p)
                for k in KS:
                    r = run(ptr, items, a, y, sh[1], sh[2], k, route)
                    rows.append({"layout": how, "route": route, "shape": sh[0], "aisles": sh[1], "length_m": sh[2],
                                 "k": k, **r})

    def get(how, route, shape, k):
        return next(r for r in rows if r["layout"] == how and r["route"] == route and r["shape"] == shape and r["k"] == k)

    def ratios(how, route):
        out = {}
        for sh in SHAPES:
            out[sh[0]] = {f"k{k}": r4(get(how, route, sh[0], k)["per_order_m"] /
                                      get(how, route, "10x20", k)["per_order_m"]) for k in KS}
            out[sh[0]]["k10_over_k1"] = r4(get(how, route, sh[0], 10)["per_order_m"] /
                                           get(how, route, sh[0], 1)["per_order_m"])
        return out

    def best(how, route, k):
        return min(SHAPES, key=lambda s: get(how, route, s[0], k)["per_order_m"])[0]

    variants = {}
    for how in ("number", "share"):
        for route in ("s", "return"):
            key = f"{how}_{route}"
            variants[key] = {"ratio_to_10x20": ratios(how, route), "best_k1": best(how, route, 1),
                             "best_k10": best(how, route, 10),
                             "per_order_m": {sh[0]: {f"k{k}": get(how, route, sh[0], k)["per_order_m"] for k in KS}
                                             for sh in SHAPES}}

    # 確かめ③：同じ作り方の20日分を10組作り直す（品の順位と λ は場の値のまま）
    rng = np.random.default_rng(SEED)
    sets = []
    for s in range(N_SETS):
        sp, si, _ = gen_orders(rng, p, f["lam"], fast=True)
        row = {"set": s + 1}
        for sh in SHAPES:
            a, y = layout(sh, "number", p)
            for k in KS:
                row[f"{sh[0]}_k{k}"] = run(sp, si, a, y, sh[1], sh[2], k)["per_order_m"]
        sets.append(row)
    rs = {}
    for sh in SHAPES:
        for k in KS:
            v = np.array([r[f"{sh[0]}_k{k}"] for r in sets])
            base = np.array([r[f"10x20_k{k}"] for r in sets])
            rs[f"{sh[0]}_k{k}"] = {"min": r4(v.min()), "max": r4(v.max()), "ratio_min": r4((v / base).min()),
                                   "ratio_max": r4((v / base).max()),
                                   "minus_10x20_min_m": r4((v - base).min()), "minus_10x20_max_m": r4((v - base).max())}
    order_same = {k: all(sorted(SHAPES, key=lambda s: r[f"{s[0]}_k{k}"]) ==
                         sorted(SHAPES, key=lambda s: get("number", "s", s[0], k)["per_order_m"]) for r in sets)
                  for k in KS}

    # 書き出し
    keys = list(rows[0].keys())
    with open(RES / "shapes.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in keys) + "\n")
    with open(RES / "resample_sets.csv", "w", encoding="utf-8") as fh:
        ks = list(sets[0].keys())
        fh.write(",".join(ks) + "\n")
        for r in sets:
            fh.write(",".join(str(r[c]) for c in ks) + "\n")
    with open(DATA / "shape_layouts.csv", "w", encoding="utf-8") as fh:
        fh.write("item,rank,share," + ",".join(f"{sh[0]}_{how}_aisle,{sh[0]}_{how}_y_m"
                                               for sh in SHAPES for how in ("number", "share")) + "\n")
        lays = {(sh[0], how): layout(sh, how, p) for sh in SHAPES for how in ("number", "share")}
        for n in range(N_ITEMS):
            vals = []
            for sh in SHAPES:
                for how in ("number", "share"):
                    a, y = lays[(sh[0], how)]
                    vals += [str(int(a[n])), f"{y[n]:.1f}"]
            fh.write(f"{n + 1},{int(f['rank'][n])},{p[n]:.6f}," + ",".join(vals) + "\n")

    main_json = {"field_check": got, "field_check_ok": bool(ok),
                 "shapes": {sh[0]: {"aisles": sh[1], "length_m": sh[2], "cells_per_side": sh[2],
                                    "width_m": AISLE_GAP * (sh[1] - 1), "slots": sh[1] * 2 * sh[2]} for sh in SHAPES},
                 "main": {sh[0]: {f"k{k}": get("number", "s", sh[0], k) for k in KS} for sh in SHAPES},
                 "variants": variants, "resample": {"sets": N_SETS, "seed": SEED, "range": rs,
                                                    "shape_order_same_as_field": {f"k{k}": v for k, v in order_same.items()}}}
    with open(RES / "a1698_main.json", "w", encoding="utf-8") as fh:
        json.dump(main_json, fh, ensure_ascii=False, indent=1)

    # 図1：3つの形の1件あたりの道のり（k＝1 と k＝10）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(len(SHAPES)); w = 0.36
    for j, (k, col) in enumerate(zip(KS, (BLUE, ORANGE))):
        v = [get("number", "s", sh[0], k)["per_order_m"] for sh in SHAPES]
        b = ax.bar(xs + (j - 0.5) * w, v, w, color=col, label="1件ずつ（k＝1）" if k == 1 else "10件まとめ（k＝10）")
        for xx, vv in zip(xs + (j - 0.5) * w, v):
            ax.text(xx, vv + 1, f"{vv:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs, [SHAPE_JP[sh[0]] for sh in SHAPES])
    ax.set_ylim(0, max(r["per_order_m"] for r in rows if r["layout"] == "number" and r["route"] == "s") * 1.15)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("同じ400区画で、通路の本数と長さを変えたときの1件あたりの道のり")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1698_per_order_shapes.png", SRC + "。品番の順の置き方、通路を全部通り抜ける回り方、1回40品まで")

    # 図2：横に動く分と通路の中を動く分
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=False)
    for ax, k in zip(axes, KS):
        side = [get("number", "s", sh[0], k)["side_per_order_m"] for sh in SHAPES]
        ins = [get("number", "s", sh[0], k)["inside_per_order_m"] for sh in SHAPES]
        ax.bar(xs, side, 0.6, color=BLUE, label="横に動く分")
        ax.bar(xs, ins, 0.6, bottom=side, color=LIGHT, label="通路の中を動く分")
        tot = [get("number", "s", sh[0], k)["per_order_m"] for sh in SHAPES]
        for xx, t_ in zip(xs, tot):
            ax.text(xx, t_ * 1.01, f"{t_:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(xs, [SHAPE_JP[sh[0]].replace("（既定）", "\n（既定）") for sh in SHAPES], fontsize=9)
        ax.set_ylim(0, max(tot) * 1.35)
        ax.set_title("1件ずつ（k＝1）" if k == 1 else "10件まとめ（k＝10）")
        ax.set_ylabel("1件あたりの道のり（m）")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, ncol=2)
    fig.suptitle("道のりを、横に動く分と通路の中を動く分に分けると", y=1.02)
    save(fig, "a1698_side_inside.png", SRC + "。横に動く分＝2×いちばん右の品のある通路の位置")

    # 図3：確かめ（置き方・回り方を変えたときの、既定の形との比）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    labels = [("number_s", "品番の順・通り抜け（本文）"), ("share_s", "出る割合の順・通り抜け"),
              ("number_return", "品番の順・奥まで入って戻る"), ("share_return", "出る割合の順・奥まで入って戻る")]
    cols = [BLUE, GREEN, ORANGE, GRAY]
    for ax, k in zip(axes, KS):
        w2 = 0.2
        for j, ((key, lab), c) in enumerate(zip(labels, cols)):
            v = [variants[key]["ratio_to_10x20"][sh[0]][f"k{k}"] for sh in SHAPES[1:]]
            ax.bar(np.arange(2) + (j - 1.5) * w2, v, w2, color=c, label=lab)
            for xx, vv in zip(np.arange(2) + (j - 1.5) * w2, v):
                ax.text(xx, vv + 0.02, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xticks(np.arange(2), [SHAPE_JP[sh[0]] for sh in SHAPES[1:]])
        ax.set_ylim(0, 2.0)
        ax.set_ylabel("10本×20m の道のりに対する比（倍）")
        ax.set_title("1件ずつ（k＝1）" if k == 1 else "10件まとめ（k＝10）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("置き方と回り方を変えた確かめ（1.0より下なら既定の形より短い）", y=1.02)
    save(fig, "a1698_check.png", SRC + "。比は小数第2位までの表示（値は results の variants）")
    print("done", round(time.time() - t0, 1), "s", "field ok" if ok else "FIELD MISMATCH")


if __name__ == "__main__":
    main()
