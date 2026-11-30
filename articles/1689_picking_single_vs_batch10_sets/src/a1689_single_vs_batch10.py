"""1689 1件ずつ取るか、10件まとめて取るかで、1件あたりの歩く道のりはどれだけ違い、20日分ごとにどれだけ振れるのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。置き方は品番の順、回り方は通路を全部通り抜ける回り方。
k＝1（1件ずつ）と k＝10（来た順に10件まで、1回40品まで）の1件あたりの道のりを、場の注文1組で出す。
振れは、場面の乱数（seed 1689、場とは別の生成器）で同じ作り方の20日分を200組作り直して見る（品の順位と λ は場の値のまま）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, save, make_field, check_field, gen_orders,
                    layout_by_number, batch_fifo, per_order_distance, DAYS, PER_DAY, N_ORDERS)

SEED = 1689
SETS = 200
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直しの200組は seed 1689 の別の生成器）"


def r4(x):
    return float(round(float(x), 4))


def run(ptr, items, aisle, y, k):
    """1件あたりの道のり、回の数、日ごとの1件あたりの道のり、回ごとの通る通路の数の平均"""
    bid = batch_fifo(ptr, k)
    per, tl = per_order_distance(ptr, items, aisle, y, bid)
    first = bid[np.arange(0, N_ORDERS, PER_DAY)]
    day_of_trip = np.searchsorted(first, np.arange(int(bid.max()) + 1), side="right") - 1
    day_total = np.bincount(day_of_trip, weights=tl, minlength=DAYS)
    lines = np.diff(ptr)
    bl = np.repeat(bid, lines)
    pairs = np.unique(bl * 100 + aisle[items - 1])
    m_mean = len(pairs) / (int(bid.max()) + 1)
    m_per_trip = np.bincount(pairs // 100, minlength=int(bid.max()) + 1)
    return {"per_order": per, "trips": int(bid.max()) + 1, "day_per_order": day_total / PER_DAY,
            "trip_mean": float(tl.mean()), "aisles_per_trip": float(m_mean),
            "orders_per_trip": N_ORDERS / (int(bid.max()) + 1),
            "share_trips_all_aisles": float((m_per_trip == 10).mean())}


def summ(v):
    v = np.asarray(v, dtype=float)
    return {"mean": r4(v.mean()), "sd": r4(v.std(ddof=1)), "min": r4(v.min()), "max": r4(v.max()),
            "q05": r4(np.quantile(v, 0.05)), "q95": r4(np.quantile(v, 0.95)), "range": r4(v.max() - v.min()),
            "cv_pct": r4(100 * v.std(ddof=1) / v.mean())}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    aisle, y = layout_by_number()

    field = {k: run(f["ptr"], f["items"], aisle, y, k) for k in (1, 10)}
    # k=10 で上限40品が働いて10件に満たずに閉じた回（日の終わりで閉じた回は除く）
    bid10 = batch_fifo(f["ptr"], 10)
    cnt10 = np.bincount(bid10)
    day_end = np.zeros(len(cnt10), dtype=bool)
    day_end[bid10[np.arange(PER_DAY - 1, N_ORDERS, PER_DAY)]] = True
    cap_cut = int(np.sum((cnt10 < 10) & ~day_end))
    day_end_short = int(np.sum((cnt10 < 10) & day_end))
    day_rows = []
    for k in (1, 10):
        for d in range(DAYS):
            day_rows.append({"set": 0, "k": k, "day": d + 1, "per_order_m": r4(field[k]["day_per_order"][d])})

    # 200組を作り直す
    rng = np.random.default_rng(SEED)
    set_rows = []
    days_all = {1: [], 10: []}
    for s in range(SETS):
        ptr, items, qty = gen_orders(rng, f["p"], f["lam"], fast=True)
        row = {"set": s + 1, "lines_mean": r4(np.diff(ptr).mean())}
        for k in (1, 10):
            r = run(ptr, items, aisle, y, k)
            row[f"per_order_k{k}"] = r4(r["per_order"])
            row[f"trips_k{k}"] = r["trips"]
            days_all[k].append(r["day_per_order"])
        row["ratio_k10_k1"] = r4(row["per_order_k10"] / row["per_order_k1"])
        set_rows.append(row)
    sets = pd.DataFrame(set_rows)
    sets.to_csv(RES / "sets200.csv", index=False)
    for k in (1, 10):
        arr = np.concatenate(days_all[k])
        for i, v in enumerate(arr):
            day_rows.append({"set": i // DAYS + 1, "k": k, "day": i % DAYS + 1, "per_order_m": r4(v)})
    days = pd.DataFrame(day_rows)
    days.to_csv(DATA / "day_per_order.csv", index=False)

    lines = np.diff(f["ptr"])
    pd.DataFrame({"order": np.arange(1, N_ORDERS + 1), "day": np.arange(N_ORDERS) // PER_DAY + 1, "lines": lines,
                  "trip_k1": batch_fifo(f["ptr"], 1) + 1, "trip_k10": bid10 + 1}).to_csv(DATA / "field_orders.csv", index=False)
    pd.DataFrame({"item": np.arange(1, 401), "rank": f["rank"], "share": np.round(f["p"], 8), "lam": f["lam"],
                  "aisle": aisle, "y_m": y}).to_csv(DATA / "field_items.csv", index=False)

    s1, s10, sr = summ(sets.per_order_k1), summ(sets.per_order_k10), summ(sets.ratio_k10_k1)
    d1 = summ(days[(days.set > 0) & (days.k == 1)].per_order_m)
    d10 = summ(days[(days.set > 0) & (days.k == 10)].per_order_m)
    fd1, fd10 = summ(field[1]["day_per_order"]), summ(field[10]["day_per_order"])
    pos1 = float((sets.per_order_k1 < field[1]["per_order"]).mean())
    pos10 = float((sets.per_order_k10 < field[10]["per_order"]).mean())
    out = {
        "field_check": {"got": got, "all_match": ok},
        "field": {f"k{k}": {"per_order_m": r4(v["per_order"]), "trips": v["trips"], "trip_mean_m": r4(v["trip_mean"]),
                            "aisles_per_trip": r4(v["aisles_per_trip"]), "orders_per_trip": r4(v["orders_per_trip"]),
                            "share_trips_all_aisles": r4(v["share_trips_all_aisles"])}
                  for k, v in field.items()},
        "field_ratio_k10_k1": r4(field[10]["per_order"] / field[1]["per_order"]),
        "field_cut_pct": r4(100 * (1 - field[10]["per_order"] / field[1]["per_order"])),
        "field_k10_trips_closed_by_cap": cap_cut,
        "field_k10_trips_short_at_day_end": day_end_short,
        "field_diff_k1_minus_k10_m": r4(field[1]["per_order"] - field[10]["per_order"]),
        "field_trip_mean_k10_over_k1": r4(field[10]["trip_mean"] / field[1]["trip_mean"]),
        "trip_all_10_aisles_m": 2 * 27.0 + 20.0 * 10,
        "field_days": {"k1": fd1, "k10": fd10},
        "sets200": {"k1": s1, "k10": s10, "ratio_k10_k1": sr,
                    "cut_pct_min": r4(100 * (1 - sets.ratio_k10_k1.max())), "cut_pct_max": r4(100 * (1 - sets.ratio_k10_k1.min())),
                    "share_sets_below_field_k1": r4(pos1), "share_sets_below_field_k10": r4(pos10),
                    "trips_k10_min": int(sets.trips_k10.min()), "trips_k10_max": int(sets.trips_k10.max()),
                    "corr_k1_k10": r4(np.corrcoef(sets.per_order_k1, sets.per_order_k10)[0, 1]),
                    "corr_lines_k1": r4(np.corrcoef(sets.lines_mean, sets.per_order_k1)[0, 1]),
                    "corr_lines_k10": r4(np.corrcoef(sets.lines_mean, sets.per_order_k10)[0, 1])},
        "days4000": {"k1": d1, "k10": d10},
        "seeds": {"field": 1689, "scene": SEED, "sets": SETS},
    }
    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1689_main.json", "w", encoding="utf-8") as fp:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, fp, ensure_ascii=False, indent=1)

    # 図1：場の注文で1件あたりの道のり
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    vals = [field[1]["per_order"], field[10]["per_order"]]
    bars = ax.bar(["1件ずつ（k＝1）", "10件まとめ（k＝10）"], vals, color=[GRAY, BLUE], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.4f}m", ha="center", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("場の注文16,000件：1件あたりの道のり")
    save(fig, "a1689_per_order_field.png", SRC)

    # 図2：200組の1件あたりの道のりを、200組の平均からの差（%）で
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, col in ((1, GRAY), (10, BLUE)):
        v = sets[f"per_order_k{k}"].to_numpy()
        ax.hist(100 * (v / v.mean() - 1), bins=np.arange(-1.0, 1.05, 0.05), color=col, alpha=0.6,
                label=f"k＝{k}（標準偏差 {100 * v.std(ddof=1) / v.mean():.4f}%）")
    ax.set_xlabel("その組の1件あたりの道のり（200組の平均からの差、%）")
    ax.set_ylabel("組の数")
    ax.set_title("20日分（16,000件）ごとの振れ：作り直した200組")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1689_sets200_hist.png", SRC)

    # 図3：日ごとの1件あたりの道のり（200組×20日＝4,000日）を平均で割った値
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, col in ((1, GRAY), (10, BLUE)):
        v = days[(days.set > 0) & (days.k == k)].per_order_m.to_numpy()
        ax.hist(100 * (v / v.mean() - 1), bins=np.arange(-6, 6.25, 0.25), color=col, alpha=0.6,
                label=f"k＝{k}（標準偏差 {100 * v.std(ddof=1) / v.mean():.4f}%）")
    ax.set_xlabel("その日の1件あたりの道のり（4,000日の平均からの差、%）")
    ax.set_ylabel("日の数")
    ax.set_title("1日（800件）ごとの振れ：200組×20日")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1689_day_spread.png", SRC)

    print(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
