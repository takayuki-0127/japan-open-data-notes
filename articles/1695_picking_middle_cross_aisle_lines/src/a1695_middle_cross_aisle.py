"""1695 棚の真ん中に横の通路を1本足すと（通路は2m延びる）、歩く道のりはどれだけ変わり、1回に取る品の数でどう違うのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文1組。置き方は品番の順、まとめ方は来た順に k 件まで（1回40品まで）。
場面7：真ん中に横の通路（幅2m）を足し、通路の長さを22mにする（区画は400のまま。前の区画1〜10 は y＝0.5〜9.5、
真ん中の横の通路の線は y＝11、奥の区画11〜20 は y＝12.5〜21.5、奥の横の通路は y＝22）。
回り方は場面7の1つの決まり（前の半分を通り抜け → 真ん中へ → 奥の半分を通り抜け → 手前へ戻る）。
くらべる相手は既定の20mの倉庫と既定の回り方。分けて見るために、22mの倉庫で既定の回り方（真ん中の通路を使わない）も並べる。
場面の乱数は使わない（場の注文1組を決まりどおりに数えるだけ。場面の種 1695 は使う所がない）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    layout_by_number, slot_order, layout_by_score, batch_fifo, per_order_distance,
                    N_ITEMS, N_AISLES, AISLE_GAP, CELLS, N_ORDERS)

SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689）"
MID, TOP = 11.0, 22.0          # 真ん中の横の通路の線、奥の横の通路の線（22mの倉庫）
KS = (1, 2, 3, 5, 10, 13)


def r4(x):
    return float(round(float(x), 4))


def y22(y20):
    """20mの倉庫の区画の位置 y（j−0.5）を22mの倉庫の位置へ：区画1〜10 はそのまま、区画11〜20 は +2m"""
    y20 = np.asarray(y20, dtype=float)
    return np.where(y20 < 10, y20, y20 + 2.0)


def slot_order22():
    """22mの倉庫で、区画を出口からの道のり x＋y の短い順に（同じなら通路の番号の小さい順、同じ通路なら左側が先）"""
    rows = []
    for a in range(1, N_AISLES + 1):
        for side in (0, 1):
            for j in range(1, CELLS + 1):
                yy = j - 0.5 if j <= 10 else j + 1.5
                rows.append((AISLE_GAP * (a - 1) + yy, a, side, j, yy))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    return np.array([r[1] for r in rows]), np.array([r[4] for r in rows])


def layout_by_share22(p):
    sa, sy = slot_order22()
    order = np.lexsort((np.arange(N_ITEMS), -np.asarray(p, dtype=float)))
    aisle = np.empty(N_ITEMS, dtype=np.int64); y = np.empty(N_ITEMS)
    aisle[order] = sa; y[order] = sy
    return aisle, y


def route_mid(front, back, gap=AISLE_GAP):
    """場面7の回り方の道のり。front・back は前の半分・奥の半分に品のある通路の番号の集合"""
    d, x, yc = 0.0, 0.0, 0.0
    F, B = sorted(front), sorted(back)
    if F:
        for a in F:                               # 左から右へ、手前と真ん中を交互に使って通り抜ける
            xa = gap * (a - 1)
            d += abs(xa - x); x = xa
            d += MID; yc = MID if yc == 0.0 else 0.0
        if B and yc != MID:                       # 真ん中にいなければ今の通路を真ん中まで
            d += MID; yc = MID
    elif B:                                       # 前の半分に品がなければ、出口から通路1を真ん中まで
        d += MID; yc = MID
    if B:
        xs = [gap * (a - 1) for a in B]
        order = B[::-1] if x >= (min(xs) + max(xs)) / 2 else B
        for a in order:                           # 真ん中と奥を交互に使って通り抜ける
            xa = gap * (a - 1)
            d += abs(xa - x); x = xa
            d += TOP - MID; yc = TOP if yc == MID else MID
    d += yc + x                                   # 今の通路を手前まで、手前の横の通路を左へ出口まで
    return d


def mid_trip_lengths(ptr, items, aisle_of, y_of, bid):
    lines = np.diff(ptr)
    bl = np.repeat(bid, lines)
    a = aisle_of[items - 1]; yy = y_of[items - 1]
    n_trips = int(bid.max()) + 1
    starts = np.searchsorted(bl, np.arange(n_trips))
    ends = np.append(starts[1:], len(bl))
    out = np.empty(n_trips)
    for t in range(n_trips):
        aa = a[starts[t]:ends[t]]; y_ = yy[starts[t]:ends[t]]
        out[t] = route_mid(set(aa[y_ < MID].tolist()), set(aa[y_ > MID].tolist()))
    trip_lines = np.bincount(bl, minlength=n_trips)
    return out, trip_lines


def three_ways(f, a20, y20, a22, yy22, k):
    """20m・既定の回り方、22m・既定の回り方、22m・真ん中の通路を使う回り方の、回ごとの道のり"""
    bid = batch_fifo(f["ptr"], k)
    _, t20 = per_order_distance(f["ptr"], f["items"], a20, y20, bid)
    _, t22s = per_order_distance(f["ptr"], f["items"], a22, yy22, bid, length=22.0)
    t22m, tlines = mid_trip_lengths(f["ptr"], f["items"], a22, yy22, bid)
    lines = np.diff(f["ptr"]); bl = np.repeat(bid, lines)
    pairs = np.unique(bl * 100 + a20[f["items"] - 1])
    m = np.bincount(pairs // 100, minlength=len(t20))
    return {"t20": t20, "t22s": t22s, "t22m": t22m, "t22b": np.minimum(t22s, t22m), "lines": tlines, "aisles": m}


def summ(r):
    n = N_ORDERS
    p20, p22s, p22m, p22b = r["t20"].sum() / n, r["t22s"].sum() / n, r["t22m"].sum() / n, r["t22b"].sum() / n
    return {"per_order_20m_default": r4(p20), "per_order_22m_default": r4(p22s), "per_order_22m_middle": r4(p22m),
            "per_order_22m_shorter_of_two": r4(p22b), "change_22m_shorter_of_two_vs_20m_pct": r4(100 * (p22b / p20 - 1)),
            "change_22m_middle_vs_20m_pct": r4(100 * (p22m / p20 - 1)),
            "change_22m_default_vs_20m_pct": r4(100 * (p22s / p20 - 1)),
            "change_22m_middle_vs_22m_default_pct": r4(100 * (p22m / p22s - 1)),
            "trips": int(len(r["t20"])), "lines_per_trip": r4(r["lines"].mean()),
            "aisles_per_trip": r4(r["aisles"].mean()),
            "share_trips_middle_shorter_pct": r4(100 * np.mean(r["t22m"] < r["t20"] - 1e-9)),
            "share_trips_middle_longer_pct": r4(100 * np.mean(r["t22m"] > r["t20"] + 1e-9)),
            "share_trips_same_pct": r4(100 * np.mean(np.abs(r["t22m"] - r["t20"]) <= 1e-9))}


def by_lines(r, bins, labels, k):
    rows = []
    for (lo, hi), lab in zip(bins, labels):
        sel = (r["lines"] >= lo) & (r["lines"] <= hi)
        if sel.sum() == 0:
            continue
        a, b, c, e = r["t20"][sel].mean(), r["t22s"][sel].mean(), r["t22m"][sel].mean(), r["t22b"][sel].mean()
        rows.append({"k": k, "lines": lab, "trips": int(sel.sum()), "aisles_per_trip": r4(r["aisles"][sel].mean()),
                     "trip_20m_default_m": r4(a), "trip_22m_default_m": r4(b), "trip_22m_middle_m": r4(c),
                     "trip_22m_shorter_of_two_m": r4(e),
                     "change_22m_middle_vs_20m_pct": r4(100 * (c / a - 1)),
                     "change_22m_shorter_of_two_vs_20m_pct": r4(100 * (e / a - 1)),
                     "share_trips_middle_shorter_pct": r4(100 * np.mean(r["t22m"][sel] < r["t20"][sel] - 1e-9))})
    return rows


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)

    # 置き方：品番の順（主な結果）と出る割合の順（確かめ）。22mの倉庫も同じ区画の番号に置き、位置だけ延ばす
    a20, y20 = layout_by_number()
    a22, yy22 = a20, y22(y20)
    sa20, sy20 = layout_by_score(f["p"])
    sa22, syy22 = layout_by_share22(f["p"])

    res = {}
    k_rows = []
    keep = {}
    for lay, (A20, Y20, A22, Y22) in (("number", (a20, y20, a22, yy22)), ("share", (sa20, sy20, sa22, syy22))):
        res[lay] = {}
        for k in KS:
            r = three_ways(f, A20, Y20, A22, Y22, k)
            s = summ(r)
            res[lay][f"k{k}"] = s
            k_rows.append({"layout": lay, "k": k, **s})
            if lay == "number" and k in (1, 10):
                keep[k] = r
    pd.DataFrame(k_rows).to_csv(RES / "by_k.csv", index=False)

    # 1回の品の数ごと（品番の順）
    rows = by_lines(keep[1], [(i, i) for i in range(1, 11)], [str(i) for i in range(1, 11)], 1)
    b10 = [(1, 20), (21, 25), (26, 30), (31, 35), (36, 40)]
    rows += by_lines(keep[10], b10, ["1-20", "21-25", "26-30", "31-35", "36-40"], 10)
    bl = pd.DataFrame(rows)
    bl.to_csv(RES / "by_trip_lines.csv", index=False)

    # 通る通路の数ごと（品番の順、k=1 と k=10 の回を合わせて）
    m_rows = []
    for k in (1, 10):
        r = keep[k]
        for m in range(1, 11):
            sel = r["aisles"] == m
            if sel.sum() == 0:
                continue
            m_rows.append({"k": k, "aisles": m, "trips": int(sel.sum()),
                           "trip_20m_default_m": r4(r["t20"][sel].mean()), "trip_22m_middle_m": r4(r["t22m"][sel].mean()),
                           "change_pct": r4(100 * (r["t22m"][sel].mean() / r["t20"][sel].mean() - 1))})
    pd.DataFrame(m_rows).to_csv(RES / "by_aisles.csv", index=False)

    # data：k=1 と k=10 の回ごとの道のり
    trip_rows = []
    for k in (1, 10):
        r = keep[k]
        trip_rows.append(pd.DataFrame({"k": k, "trip": np.arange(1, len(r["t20"]) + 1), "lines": r["lines"],
                                       "aisles": r["aisles"], "m_20m_default": np.round(r["t20"], 4),
                                       "m_22m_default": np.round(r["t22s"], 4), "m_22m_middle": np.round(r["t22m"], 4)}))
    pd.concat(trip_rows).to_csv(DATA / "trips_k1_k10.csv", index=False)
    pd.DataFrame({"item": np.arange(1, 401), "aisle": a20, "y_20m": y20, "y_22m": yy22,
                  "share_layout_aisle_20m": sa20, "share_layout_y_20m": sy20,
                  "share_layout_aisle_22m": sa22, "share_layout_y_22m": syy22}).to_csv(DATA / "item_positions.csv", index=False)

    # 確かめ：1品だけの回の道のりを手で数えた値と照らす（通路1の区画1・通路10の区画20）
    hand = {"aisle1_cell1_mid": r4(route_mid({1}, set())), "aisle1_cell1_20m_default": 1.0, "aisle10_cell20_mid": r4(route_mid(set(), {10})),
            "aisle10_cell20_20m_default": r4(2 * 27 + 2 * 19.5),
            "all_aisles_both_halves_mid": r4(route_mid(set(range(1, 11)), set(range(1, 11)))),
            "all_aisles_20m_default": r4(2 * 27 + 20 * 10), "all_aisles_22m_default": r4(2 * 27 + 22 * 10)}
    out = {"field_check": {"got": got, "all_match": ok}, "layouts": res,
           "by_trip_lines": rows, "hand_check": hand,
           "k1_trips_1_to_3_lines": int(np.sum(keep[1]["lines"] <= 3)),
           "k1_share_trips_1_to_3_lines_pct": r4(100 * np.mean(keep[1]["lines"] <= 3)),
           "seeds": {"field": 1689, "scene": 1695, "scene_rng_used": False}}
    with open(RES / "a1695_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：1件あたりの道のり（k=1・k=10、3通り）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["20m・既定の回り方", "22m・既定の回り方\n（真ん中を使わない）", "22m・真ん中の通路を使う"]
    cols = [GRAY, LIGHT, BLUE]
    w = 0.26
    for i, k in enumerate((1, 10)):
        s = res["number"][f"k{k}"]
        vals = [s["per_order_20m_default"], s["per_order_22m_default"], s["per_order_22m_middle"]]
        for j, v in enumerate(vals):
            xx = i + (j - 1) * w
            ax.bar(xx, v, width=w, color=cols[j], label=labs[j] if i == 0 else None)
            ax.text(xx, v + 1.2, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["1件ずつ（k＝1）", "10件まとめ（k＝10）"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("真ん中の横の通路を足した22mの倉庫（品番の順の置き方）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a1695_per_order.png", SRC)

    # 図2：1回の品の数ごとの増減（%）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    d1 = bl[bl.k == 1]; d10 = bl[bl.k == 10]
    xs1 = np.arange(len(d1)); xs10 = np.arange(len(d1) + 1, len(d1) + 1 + len(d10))
    ax.bar(xs1, d1.change_22m_middle_vs_20m_pct, color=GRAY, width=0.7, label="k＝1 の回（品の数ごと）")
    ax.bar(xs10, d10.change_22m_middle_vs_20m_pct, color=BLUE, width=0.7, label="k＝10 の回（品の数の区切りごと）")
    for xx, v in zip(np.concatenate([xs1, xs10]), np.concatenate([d1.change_22m_middle_vs_20m_pct, d10.change_22m_middle_vs_20m_pct])):
        ax.text(xx, v + (0.8 if v >= 0 else -0.8), f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7,
                rotation=90)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.concatenate([xs1, xs10])); ax.set_xticklabels(list(d1.lines) + list(d10.lines), fontsize=8)
    ax.set_xlabel("1回に取る品の数（行の数）")
    ax.set_ylabel("20m・既定の回り方からの増減（%）")
    lo = min(bl.change_22m_middle_vs_20m_pct.min(), 0) - 9; hi = max(bl.change_22m_middle_vs_20m_pct.max(), 0) + 9
    ax.set_ylim(lo, hi)
    ax.set_title("1回の道のりの平均の増減：22m・真ん中の通路を使う回り方")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    save(fig, "a1695_by_trip_lines.png", SRC)

    # 図3：まとめる件数ごとの増減（%）、置き方2通り
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    kd = pd.DataFrame(k_rows)
    for lay, col, lab, off in (("number", BLUE, "品番の順の置き方", -0.8), ("share", ORANGE, "出る割合の順の置き方", 0.6)):
        d = kd[kd.layout == lay]
        ax.plot(d.k, d.change_22m_middle_vs_20m_pct, "o-", color=col, label=lab)
        for kk, v in zip(d.k, d.change_22m_middle_vs_20m_pct):
            ax.text(kk + 0.15, v + off, f"{v:+.4f}", ha="left", va="center", fontsize=7.5, color=col)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(KS); ax.set_xlim(0.5, 14.8); ax.set_ylim(-12, 3)
    ax.set_xlabel("まとめる件数 k")
    ax.set_ylabel("1件あたりの道のりの増減（%）")
    ax.set_title("22m・真ん中の通路を使う回り方 対 20m・既定の回り方")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1695_by_k.png", SRC)

    print(json.dumps({"field_ok": ok, "number": res["number"], "share_k1_k10": {k: res["share"][k] for k in ("k1", "k10")},
                      "hand": hand, "sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=1))
    print(bl.to_string())


if __name__ == "__main__":
    main()
