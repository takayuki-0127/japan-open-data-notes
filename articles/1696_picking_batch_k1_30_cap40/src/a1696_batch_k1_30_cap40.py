"""1696 1回に持てる量（40品）の上限があると、まとめる件数を増やしても、道のりはどこで減らなくなるのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文1組。置き方は品番の順、回り方は通路を全部通り抜ける回り方。
場面8：来た順に k 件まで（k＝1〜30、1刻み）まとめ、1回の品数（行の数）の上限は40品。確かめに上限20品・60品。
参考に上限なし（件数だけで閉じる）と、出る割合の順の置き方も並べる。
場面の乱数は使わない（場の注文1組を決まりどおりに数えるだけ。場面の種 1696 は使う所がない）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, N_ORDERS, PER_DAY)

SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689）"
KS = list(range(1, 31))
CAPS = (20, 40, 60, None)       # None は上限なし（参考）
BIG = 10 ** 9


def r4(x):
    return float(round(float(x), 4))


def run(f, aisle, y, k, cap):
    ptr = f["ptr"]
    bid = batch_fifo(ptr, k, cap=BIG if cap is None else cap)
    per, tl = per_order_distance(ptr, f["items"], aisle, y, bid)
    n_trips = int(bid.max()) + 1
    cnt = np.bincount(bid, minlength=n_trips)
    lines = np.diff(ptr)
    tlines = np.bincount(bid, weights=lines, minlength=n_trips).astype(int)
    # 上限で閉じた回：次の注文が同じ日にあり、回が k 件に満たないのに閉じた回（日の終わりで閉じた回は除く）
    last = np.cumsum(cnt) - 1                       # 回の最後の注文の添字
    nxt = last + 1
    same_day = (nxt < N_ORDERS) & (nxt // PER_DAY == last // PER_DAY)
    closed_by_cap = same_day & (cnt < k)
    aisles_of = aisle[f["items"] - 1]
    pairs = np.unique(np.repeat(bid, lines) * 100 + aisles_of)
    m = np.bincount(pairs // 100, minlength=n_trips)
    return {"per_order": per, "tl": tl, "bid": bid, "cnt": cnt, "tlines": tlines, "cap_closed": closed_by_cap,
            "aisles": m}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    a, y = layout_by_number()
    sa, sy = layout_by_score(f["p"])

    rows, trip_rows = [], []
    bids = {}
    for lay, (A, Y) in (("number", (a, y)), ("share", (sa, sy))):
        for cap in CAPS:
            if lay == "share" and cap != 40:
                continue
            for k in KS:
                r = run(f, A, Y, k, cap)
                rows.append({"layout": lay, "cap": "none" if cap is None else cap, "k": k,
                             "per_order_m": r4(r["per_order"]), "trips": int(len(r["tl"])),
                             "orders_per_trip": r4(r["cnt"].mean()), "lines_per_trip": r4(r["tlines"].mean()),
                             "aisles_per_trip": r4(r["aisles"].mean()),
                             "trip_mean_m": r4(r["tl"].mean()),
                             "trips_closed_by_cap": int(r["cap_closed"].sum()),
                             "share_trips_closed_by_cap_pct": r4(100 * r["cap_closed"].mean()),
                             "share_trips_all_10_aisles_pct": r4(100 * np.mean(r["aisles"] == 10))})
                if lay == "number":
                    bids[(cap, k)] = r["bid"]
                if lay == "number" and cap == 40:
                    trip_rows.append(pd.DataFrame({"k": k, "trip": np.arange(1, len(r["tl"]) + 1), "orders": r["cnt"],
                                                   "lines": r["tlines"], "aisles": r["aisles"],
                                                   "m": np.round(r["tl"], 4), "closed_by_cap": r["cap_closed"].astype(int)}))
    df = pd.DataFrame(rows)
    # 1つ増やしたときの減り方（m と %）
    df["drop_from_prev_m"] = np.nan; df["drop_from_prev_pct"] = np.nan
    for key, g in df.groupby(["layout", "cap"], sort=False):
        v = g.per_order_m.to_numpy()
        d = np.r_[np.nan, v[:-1] - v[1:]]
        df.loc[g.index, "drop_from_prev_m"] = np.round(d, 4)
        df.loc[g.index, "drop_from_prev_pct"] = np.round(np.r_[np.nan, 100 * (v[:-1] - v[1:]) / v[:-1]], 4)
    df.to_csv(RES / "by_k_cap.csv", index=False)
    pd.concat(trip_rows).to_csv(DATA / "trips_cap40_k1_30.csv", index=False)

    def summary(lay, cap):
        g = df[(df.layout == lay) & (df.cap == ("none" if cap is None else cap))].reset_index(drop=True)
        v = g.per_order_m.to_numpy()
        v30 = v[-1]
        # 「減らなくなる所」：その k から30までずっと、k＝30 の値との差が1%以内に入る最初の k
        within = np.abs(v - v30) / v30 <= 0.01
        k_within1 = next(KS[i] for i in range(len(KS)) if within[i:].all())
        # 1つ増やしても0.5%未満しか減らなくなる最初の k（その k 以降ずっと）
        dp = g.drop_from_prev_pct.to_numpy()
        small = np.r_[False, dp[1:] < 0.5]
        k_small = next((KS[i] for i in range(1, len(KS)) if small[i:].all()), None)
        i_min = int(np.argmin(v))
        out = {"per_order_k1": r4(v[0]), "per_order_k10": r4(v[9]), "per_order_k30": r4(v30),
               "k_min": KS[i_min], "per_order_min": r4(v[i_min]),
               "k_within_1pct_of_k30": k_within1, "per_order_at_k_within": r4(v[k_within1 - 1]),
               "k_step_drop_below_0_5pct": k_small,
               "orders_per_trip_k30": r4(g.orders_per_trip.iloc[-1]), "lines_per_trip_k30": r4(g.lines_per_trip.iloc[-1]),
               "share_trips_closed_by_cap_k30_pct": r4(g.share_trips_closed_by_cap_pct.iloc[-1]),
               "cut_k30_vs_k1_pct": r4(100 * (1 - v30 / v[0]))}
        # 初めて上限で閉じる回が全部の回の半分を超える k
        hp = g.share_trips_closed_by_cap_pct.to_numpy()
        out["k_cap_closed_over_half"] = next((KS[i] for i in range(len(KS)) if hp[i] > 50), None)
        if cap is not None and lay == "number":
            # その k 以上で、回の組み方が k＝30 と同じになる最初の k
            b30 = bids[(cap, 30)]
            out["k_same_batches_as_k30"] = next(KS[i] for i in range(len(KS))
                                                if all(np.array_equal(bids[(cap, kk)], b30) for kk in KS[i:]))
        return out

    summ = {"cap40": summary("number", 40), "cap20": summary("number", 20), "cap60": summary("number", 60),
            "no_cap": summary("number", None), "cap40_share_layout": summary("share", 40)}
    lines_mean = float(np.diff(f["ptr"]).mean())
    guide = {"lines_mean": r4(lines_mean), "cap_over_lines_mean": {c: r4(c / lines_mean) for c in (20, 40, 60)}}
    main_rows = df[(df.layout == "number") & (df.cap == 40)][["k", "per_order_m", "trips", "orders_per_trip",
                                                              "lines_per_trip", "share_trips_closed_by_cap_pct",
                                                              "drop_from_prev_m", "drop_from_prev_pct"]]
    out = {"field_check": {"got": got, "all_match": ok}, "summary": summ, "guide": guide,
           "cap40_by_k": json.loads(main_rows.to_json(orient="records")),
           "seeds": {"field": 1689, "scene": 1696, "scene_rng_used": False}}
    with open(RES / "a1696_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：まとめる件数と1件あたりの道のり（上限ごと）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for cap, col, lab, ls in ((20, ORANGE, "上限20品（確かめ）", "-"), (40, BLUE, "上限40品（共通の場）", "-"),
                              (60, GREEN, "上限60品（確かめ）", "-"), (None, GRAY, "上限なし（参考）", "--")):
        g = df[(df.layout == "number") & (df.cap == ("none" if cap is None else cap))]
        ax.plot(g.k, g.per_order_m, ls, marker="o", ms=3, color=col, label=lab, lw=1.6)
    s40 = summ["cap40"]
    ax.annotate(f"k＝{s40['k_within_1pct_of_k30']} から k＝30 との差1%以内\n（{s40['per_order_at_k_within']:.4f}m）",
                xy=(s40["k_within_1pct_of_k30"], s40["per_order_at_k_within"]), xytext=(16, 45),
                fontsize=9, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 31)
    ax.set_xlabel("まとめる件数 k（来た順）")
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("1回に持てる量の上限と、まとめる件数ごとの道のり")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1696_per_order_by_k.png", SRC)

    # 図2：上限40品で、1回にまとまった件数の平均と、上限で閉じた回の割合
    g = df[(df.layout == "number") & (df.cap == 40)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(g.k, g.k, ":", color=GRAY, lw=1, label="k 件ちょうど（上限が働かないとき）")
    ax.plot(g.k, g.orders_per_trip, "o-", ms=3, color=BLUE, label="1回にまとまった件数の平均")
    ax.set_ylim(0, 31); ax.set_xlim(0, 31)
    ax.set_xlabel("まとめる件数 k（来た順）")
    ax.set_ylabel("1回の件数（件）")
    ax2 = ax.twinx()
    ax2.bar(g.k, g.share_trips_closed_by_cap_pct, color=ORANGE, alpha=0.35, width=0.7, label="上限で閉じた回の割合（右の目盛り）")
    ax2.set_ylim(0, 100); ax2.set_ylabel("上限40品で閉じた回の割合（%）")
    ax2.spines["right"].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"上限40品：k を増やしても1回の件数の平均は{g.orders_per_trip.iloc[-1]:.4f}件で止まる")
    save(fig, "a1696_orders_per_trip.png", SRC)

    # 図3：1つ増やしたときに減った道のり（m、上限40品）
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    d = g[g.k >= 2]
    ax.bar(d.k, d.drop_from_prev_m, color=BLUE, width=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    for kk, v in zip(d.k, d.drop_from_prev_m):
        if kk <= 20:
            ax.text(kk, max(v, 0) + 0.3, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xlim(0, 31)
    ax.set_ylim(min(0, d.drop_from_prev_m.min()) - 0.5, d.drop_from_prev_m.max() + 5)
    ax.set_xlabel("まとめる件数 k（k−1 から k に増やしたとき）")
    ax.set_ylabel("1件あたりの道のりの減り（m）")
    ax.set_title("上限40品：1件増やすごとの減り")
    save(fig, "a1696_step_drop.png", SRC)

    print(json.dumps({"ok": ok, "summ": summ, "guide": guide, "sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=1))
    print(main_rows.to_string())


if __name__ == "__main__":
    main()
