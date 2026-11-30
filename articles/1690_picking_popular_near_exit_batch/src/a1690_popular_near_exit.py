"""1690 よく出る品を出口に近い区画から置くと、品番の順に置くより歩く道のりは何割減り、
その減り方は1件ずつ取るときと10件まとめて取るときでどれだけ違うのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。回り方は通路を全部通り抜ける回り方。
置き方は、品番の順（既定）と出る割合の順（区画を出口からの x＋y の短い順に並べ、出る割合の大きい品から置く）。
k＝1 と k＝10（来た順、1回40品まで）。
確かめ：出る割合の偏りを −0.6乗・−1.0乗にして、場面の乱数（seed 1690）で注文を作り直す（比べに −0.8乗も作り直す）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    shares, layout_by_number, layout_by_score, batch_fifo, per_order_distance, N_ORDERS,
                    N_AISLES, AISLE_GAP)

SEED = 1690
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、偏りを変えた注文は seed 1690）"
LAYOUTS = {"number": "品番の順", "share": "出る割合の順"}


def r4(x):
    return float(round(float(x), 4))


def run(ptr, items, aisle, y, k):
    bid = batch_fifo(ptr, k)
    per, tl = per_order_distance(ptr, items, aisle, y, bid)
    n_trips = int(bid.max()) + 1
    bl = np.repeat(bid, np.diff(ptr))
    a = aisle[items - 1]
    has = np.zeros((n_trips, N_AISLES), dtype=bool)
    has[bl, a - 1] = True
    m = has.sum(axis=1)
    last = N_AISLES - np.argmax(has[:, ::-1], axis=1)       # いちばん右の通路（1始まり）
    deep = np.zeros((n_trips, N_AISLES))
    np.maximum.at(deep, (bl, a - 1), y[items - 1])
    # 回の道のりを「横に動く分（2×いちばん右の通路の x）」と「通路の中を動く分」に分ける
    side = 2 * AISLE_GAP * (last - 1)
    return {"per_order_m": r4(per), "trips": n_trips, "aisles_per_trip": r4(m.mean()),
            "rightmost_aisle_mean": r4(last.mean()), "side_per_order_m": r4(side.sum() / N_ORDERS),
            "inside_per_order_m": r4((tl - side).sum() / N_ORDERS),
            "line_y_mean_m": r4(y[items - 1].mean()), "line_aisle_mean": r4(a.mean())}


def compare(ptr, items, lay):
    res = {}
    for k in (1, 10):
        for name, (a, y) in lay.items():
            res[f"k{k}_{name}"] = run(ptr, items, a, y, k)
        res[f"k{k}_cut_pct"] = r4(100 * (1 - res[f"k{k}_share"]["per_order_m"] / res[f"k{k}_number"]["per_order_m"]))
        res[f"k{k}_cut_m"] = r4(res[f"k{k}_number"]["per_order_m"] - res[f"k{k}_share"]["per_order_m"])
    res["k10_cut_over_k1_cut"] = r4(res["k10_cut_pct"] / res["k1_cut_pct"])
    return res


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    lay = {"number": layout_by_number(), "share": layout_by_score(f["p"])}

    base = compare(f["ptr"], f["items"], lay)
    lines_items = f["items"]
    top80 = np.argsort(-f["p"])[:80] + 1
    top20_line_share = float(np.isin(lines_items, top80).mean())
    top20_p_share = float(np.sort(f["p"])[::-1][:80].sum())

    # 確かめ：偏りを変えて注文を作り直す（seed 1690、−0.6 → −0.8 → −1.0 の順に16,000件ずつ）
    rng = np.random.default_rng(SEED)
    skew = {}
    rows = []
    for e in (0.6, 0.8, 1.0):
        p = shares(f["rank"], e)
        ptr, items, qty = gen_orders(rng, p, f["lam"], fast=True)
        # 置き方の順位は品の順位と同じなので、出る割合の順の置き方は偏りによらず同じ
        lay_e = {"number": lay["number"], "share": layout_by_score(p)}
        r = compare(ptr, items, lay_e)
        r["top20pct_share_of_p"] = r4(np.sort(p)[::-1][:80].sum())
        r["lines_mean"] = r4(np.diff(ptr).mean())
        r["same_share_layout_as_field"] = bool(np.array_equal(lay_e["share"][0], lay["share"][0])
                                               and np.array_equal(lay_e["share"][1], lay["share"][1]))
        skew[f"exp_{e}"] = r
        for k in (1, 10):
            for name in LAYOUTS:
                rows.append({"orders": f"作り直し（−{e}乗）", "k": k, "layout": name,
                             **r[f"k{k}_{name}"], "cut_pct": r[f"k{k}_cut_pct"]})
    base_rows = [{"orders": "場の注文", "k": k, "layout": name, **base[f"k{k}_{name}"], "cut_pct": base[f"k{k}_cut_pct"]}
                 for k in (1, 10) for name in LAYOUTS]
    pd.DataFrame(base_rows + rows).to_csv(RES / "conditions.csv", index=False)

    a0, y0 = lay["number"]; a1, y1 = lay["share"]
    pd.DataFrame({"item": np.arange(1, 401), "rank": f["rank"], "share": np.round(f["p"], 8), "lam": f["lam"],
                  "aisle_number_order": a0, "y_number_order": y0, "aisle_share_order": a1,
                  "y_share_order": y1}).to_csv(DATA / "layouts.csv", index=False)
    pd.DataFrame({"order": np.arange(1, N_ORDERS + 1), "lines": np.diff(f["ptr"])}).to_csv(DATA / "field_order_lines.csv", index=False)

    out = {"field_check": {"got": got, "all_match": ok}, "field": base,
           "cut_gap_k1_minus_k10_pt": r4(base["k1_cut_pct"] - base["k10_cut_pct"]),
           "top20pct_items_share_of_p": r4(top20_p_share), "top20pct_items_share_of_lines": r4(top20_line_share),
           "skew": skew, "seeds": {"field": 1689, "scene": SEED}}
    with open(RES / "a1690_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：場の注文で4通り
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(2)
    w = 0.36
    for i, (name, col) in enumerate((("number", GRAY), ("share", BLUE))):
        v = [base[f"k{k}_{name}"]["per_order_m"] for k in (1, 10)]
        bars = ax.bar(xs + (i - 0.5) * w, v, w, color=col, label=LAYOUTS[name])
        for b, vv in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, vv + 1.2, f"{vv:.4f}m", ha="center", fontsize=9)
    for j, k in enumerate((1, 10)):
        ax.text(xs[j], base[f"k{k}_number"]["per_order_m"] + 9, f"{base[f'k{k}_cut_pct']:.4f}%減",
                ha="center", color=ORANGE, fontsize=11)
    ax.set_xticks(xs, ["1件ずつ（k＝1）", "10件まとめ（k＝10）"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("置き方とまとめ方：1件あたりの道のり（場の注文）")
    ax.legend(frameon=False)
    save(fig, "a1690_per_order_4ways.png", SRC)

    # 図2：減った割合（偏りを変えた作り直し）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = ["−0.6乗", "−0.8乗", "−1.0乗"]
    for i, (k, col) in enumerate(((1, GRAY), (10, BLUE))):
        v = [skew[f"exp_{e}"][f"k{k}_cut_pct"] for e in (0.6, 0.8, 1.0)]
        bars = ax.bar(np.arange(3) + (i - 0.5) * w, v, w, color=col, label=f"k＝{k}")
        for b, vv in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, vv + 0.8, f"{vv:.4f}%", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylim(0, max(skew["exp_1.0"]["k1_cut_pct"], 40) + 10)
    ax.set_xlabel("出る割合の偏り（順位の何乗に比例するか。作り直した注文）")
    ax.set_ylabel("出る割合の順に置いて減った割合（%）")
    ax.set_title("偏りを変えた確かめ：減り方（品番の順との比べ）")
    ax.legend(frameon=False)
    save(fig, "a1690_cut_by_skew.png", SRC)

    # 図3：2つの置き方で、区画ごとの出る割合（倉庫を上から見た図）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    vmax = float(np.log10(f["p"].max()))
    vmin = float(np.log10(f["p"].min()))
    for ax, name in zip(axes, ("number", "share")):
        a, y = lay[name]
        # 同じ通路の左右は同じ位置と数えるが、図では左右に少しずらして描く
        side = np.zeros(400)
        for aa in range(1, N_AISLES + 1):
            for yy in np.unique(y[a == aa]):
                idx = np.where((a == aa) & (y == yy))[0]
                side[idx[0]] = -0.55
                if len(idx) > 1:
                    side[idx[1]] = 0.55
        sc = ax.scatter(AISLE_GAP * (a - 1) + side, y, c=np.log10(f["p"]), cmap="Blues", vmin=vmin, vmax=vmax,
                        s=26, marker="s", edgecolors="none")
        ax.plot([0], [0], marker="^", color=ORANGE, ms=10, clip_on=False)
        ax.text(0.6, -1.6, "出口", color=ORANGE, fontsize=9)
        ax.set_title(LAYOUTS[name], fontsize=12)
        ax.set_xlabel("横の位置（m、通路の真ん中の線）")
        ax.set_xlim(-2, 29); ax.set_ylim(-2.5, 21)
    axes[0].set_ylabel("通路の中の位置（m、手前が0）")
    cb = fig.colorbar(sc, ax=axes, shrink=0.85)
    ticks = [0.001, 0.003, 0.01, 0.03]
    cb.set_ticks([np.log10(t) for t in ticks], labels=["0.1%", "0.3%", "1%", "3%"])
    cb.set_label("品の出る割合（濃いほどよく出る。対数の目盛り）")
    fig.suptitle("400区画に置いた品の出る割合", y=1.0)
    save(fig, "a1690_layout_map.png", SRC)

    print(json.dumps({k: out[k] for k in ("field_check", "field", "cut_gap_k1_minus_k10_pt",
                                           "top20pct_items_share_of_lines")}, ensure_ascii=False)[:3000])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
