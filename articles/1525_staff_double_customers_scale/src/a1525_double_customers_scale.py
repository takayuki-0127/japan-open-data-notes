"""A1525 客が2倍の店は、同じ待ちにするのに人数も2倍要るのか、店の大きさで1人あたりの受けられる客数はどれだけ違うのか"""
import heapq, json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1525
SRC = "出典：架空の店のレジ（作成者が置いた客の来方・受ける時間からの乱数、seed 1525）"

SVC_MEAN = 3.0                    # 1人の客を受ける時間の平均（分）
SHAPES = {"全員3分": None, "基本": 2.0, "ばらつき大": 0.5}   # 形の数（小さいほどばらつきが大きい）。基本は標準偏差約2.12分
TARGET = 2.0                      # 待ちの目標：平均2分以内
HOURS_STEADY = 400
GRID = [5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200, 240, 280, 320]
CHAIN = [10, 20, 40, 80, 160, 320]
SHAPE_DAY = [60, 80, 110, 150, 170, 130, 90, 90, 110, 140, 120, 70]   # 基本の店の1時間に来る客の数（9〜21時）
DAYS = 200


def svc(rng, n, shape):
    if shape is None:
        return np.full(n, SVC_MEAN)
    return rng.gamma(shape, SVC_MEAN / shape, n)


def wait_const(arr, s, c):
    free = [0.0] * c
    w = np.empty(len(arr))
    for i in range(len(arr)):
        a = arr[i]; f = heapq.heappop(free)
        st = a if a > f else f
        w[i] = st - a
        heapq.heappush(free, st + s[i])
    return w


def steady(lam, seed, shape):
    rng = np.random.default_rng(seed)
    n = rng.poisson(lam * HOURS_STEADY)
    arr = np.sort(rng.uniform(0, HOURS_STEADY * 60, n)).tolist(); s = svc(rng, n, shape).tolist()
    return arr, s, n // 20


def need(lam, seed, shape=2.0, target=TARGET, stat="mean"):
    """1時間に lam 人がでたらめに来る状態が続くとき、待ちの目標を満たすいちばん少ない人数"""
    arr, s, cut = steady(lam, seed, shape)
    c = max(1, math.ceil(lam * SVC_MEAN / 60 + 1e-9))
    while True:
        w = wait_const(arr, s, c)[cut:]
        if (stat == "mean" and w.mean() <= target) or (stat == "p90_5min" and np.mean(w <= 5) >= 0.9):
            return c, float(w.mean()), float(np.mean(w <= 5))
        c += 1


def wait_windows(arr, s, wins):
    K = len(wins); free = [0.0] * K; ptr = [0] * K
    w = np.empty(len(arr))
    for i in range(len(arr)):
        a = arr[i]; best = math.inf; bk = -1
        for k in range(K):
            wk = wins[k]; p = ptr[k]
            t = a if a > free[k] else free[k]
            while p < len(wk) and wk[p][1] <= t:
                p += 1
            ptr[k] = p
            if p == len(wk):
                continue
            st = t if t > wk[p][0] else wk[p][0]
            if st < best:
                best = st; bk = k
        w[i] = best - a
        free[bk] = best + s[i]
    return w


def windows_from_counts(r):
    """時間帯ごとの人数から、持ち場にいる区切りを作る（k 番目の人は、人数が k より多い時間帯にいる）。閉める時刻にいる人は並んだ客を受け終わるまでいる"""
    H = len(r); wins = []
    for k in range(max(r)):
        segs = []
        for h in range(H):
            if r[h] > k:
                if segs and segs[-1][1] == h * 60:
                    segs[-1] = (segs[-1][0], (h + 1) * 60)
                else:
                    segs.append((h * 60, (h + 1) * 60))
        if segs[-1][1] == H * 60:
            segs[-1] = (segs[-1][0], math.inf)
        wins.append(segs)
    return wins


def main():
    t0 = time.time()
    # 1) 1時間の客の数ごとの要る人数（基本の受ける時間・目標平均2分以内）
    rows = []
    for i, lam in enumerate(GRID):
        c, m, p5 = need(lam, SEED + 10 + i)
        rows.append({"customers_per_hour": lam, "need": c, "just_enough": round(lam * SVC_MEAN / 60, 3),
                     "extra_over_just_enough": round(c - lam * SVC_MEAN / 60, 3),
                     "customers_per_staff_hour": round(lam / c, 3), "busy_share_pct": round(lam * SVC_MEAN / 60 / c * 100, 2),
                     "wait_mean": round(m, 3), "within5_pct": round(p5 * 100, 2)})
    grid = pd.DataFrame(rows); grid.to_csv(RES / "by_size.csv", index=False)
    g = grid.set_index("customers_per_hour")
    chain = []
    for a, b in zip(CHAIN[:-1], CHAIN[1:]):
        chain.append({"from": a, "to": b, "need_from": int(g.need[a]), "need_to": int(g.need[b]),
                      "need_ratio": round(g.need[b] / g.need[a], 4),
                      "per_staff_from": float(g.customers_per_staff_hour[a]), "per_staff_to": float(g.customers_per_staff_hour[b])})
    chain = pd.DataFrame(chain); chain.to_csv(RES / "doubling.csv", index=False)

    # 2) 確かめ：受ける時間のばらつき×待ちの目標（平均1・2・4分以内、9割が5分以内）
    rob = []
    TARGETS = [("平均1分以内", "mean", 1.0), ("平均2分以内", "mean", 2.0), ("平均4分以内", "mean", 4.0), ("9割が5分以内", "p90_5min", None)]
    for sn, sh in SHAPES.items():
        for tn, st, tv in TARGETS:
            cs = {}
            for j, lam in enumerate(CHAIN):
                cs[lam] = need(lam, SEED + 10 + GRID.index(lam), sh, tv if tv else TARGET, st)[0]
            row = {"service": sn, "target": tn}
            for lam in CHAIN:
                row[f"need_{lam}"] = cs[lam]
            for a, b in zip(CHAIN[:-1], CHAIN[1:]):
                row[f"ratio_{a}_{b}"] = round(cs[b] / cs[a], 4)
            row["per_staff_10"] = round(10 / cs[10], 3); row["per_staff_320"] = round(320 / cs[320], 3)
            row["per_staff_320_over_10"] = round((320 / cs[320]) / (10 / cs[10]), 4)
            rob.append(row)
    rob = pd.DataFrame(rob); rob.to_csv(RES / "robust.csv", index=False)
    rc = [c for c in rob.columns if c.startswith("ratio_")]
    rob_sum = {"rows": int(len(rob)), "ratio_min": float(rob[rc].min().min()), "ratio_max": float(rob[rc].max().max()),
               "ratio_eq_2_cells": int((rob[rc] >= 2).sum().sum()), "ratio_cells": int(rob[rc].size),
               "ratio_40_80_min": float(rob.ratio_40_80.min()), "ratio_40_80_max": float(rob.ratio_40_80.max()),
               "ratio_160_320_min": float(rob.ratio_160_320.min()), "ratio_160_320_max": float(rob.ratio_160_320.max()),
               "per_staff_320_over_10_min": float(rob.per_staff_320_over_10.min()),
               "per_staff_320_over_10_max": float(rob.per_staff_320_over_10.max())}

    # 3) 1日の店（9〜21時）を3つの大きさで：時間帯ごとに要る人数を置いて1日を動かす
    shops = []; hourly = []
    for k, (nm, sc) in enumerate((("小さい店（基本の0.5倍）", 0.5), ("基本の店", 1.0), ("大きい店（基本の2倍）", 2.0), ("とても大きい店（基本の4倍）", 4.0))):
        lam_h = [l * sc for l in SHAPE_DAY]
        r = [need(l, SEED + 500 + 20 * k + h)[0] for h, l in enumerate(lam_h)]
        rng = np.random.default_rng(SEED + 900 + k); wins = windows_from_counts(r)
        ws = []; arr_all = []
        for d in range(DAYS):
            arr = np.concatenate([np.sort(rng.uniform(h * 60, (h + 1) * 60, rng.poisson(l))) for h, l in enumerate(lam_h)])
            s = svc(rng, len(arr), 2.0)
            w = wait_windows(arr.tolist(), s.tolist(), wins); ws.append(w); arr_all.append(arr)
            if d == 0 and sc == 1.0:
                pd.DataFrame({"arrive_min": arr, "service_min": s, "wait_min": w}).round(3).to_csv(DATA / "customers_day1_base_shop.csv", index=False)
        w = np.concatenate(ws)
        shops.append({"shop": nm, "scale": sc, "customers_per_day": int(sum(lam_h)), "staff_hours": int(sum(r)),
                      "customers_per_staff_hour": round(sum(lam_h) / sum(r), 3),
                      "busy_share_pct": round(sum(lam_h) * SVC_MEAN / 60 / sum(r) * 100, 2),
                      "wait_mean_day": round(float(w.mean()), 3), "over10_pct_day": round(float((w >= 10).mean() * 100), 3)})
        for h in range(len(r)):
            hourly.append({"scale": sc, "hour": 9 + h, "customers_per_hour": lam_h[h], "need": r[h]})
    shops = pd.DataFrame(shops); shops.to_csv(RES / "shops_day.csv", index=False)
    pd.DataFrame(hourly).to_csv(RES / "shops_hourly_need.csv", index=False)
    s_ = shops.set_index("scale")
    main_res = {"settings": {"service_mean_min": SVC_MEAN, "service_sd_min_base": round(SVC_MEAN / math.sqrt(2.0), 3),
                             "service_sd_min_large": round(SVC_MEAN / math.sqrt(0.5), 3), "target_wait_mean_min": TARGET,
                             "steady_hours": HOURS_STEADY, "day_shape_customers_per_hour": SHAPE_DAY, "days": DAYS},
                "doubling": chain.to_dict(orient="records"),
                "per_staff_min": float(grid.customers_per_staff_hour.min()), "per_staff_max_320": float(g.customers_per_staff_hour[320]),
                "per_staff_10": float(g.customers_per_staff_hour[10]), "per_staff_320_over_10": round((320 / g.need[320]) / (10 / g.need[10]), 4),
                "busy_share_10": float(g.busy_share_pct[10]), "busy_share_320": float(g.busy_share_pct[320]),
                "extra_over_just_enough_10": float(g.extra_over_just_enough[10]), "extra_over_just_enough_320": float(g.extra_over_just_enough[320]),
                "shops_day": shops.to_dict(orient="records"),
                "shop_staff_ratio_2x_over_1x": round(s_.staff_hours[2.0] / s_.staff_hours[1.0], 4),
                "shop_staff_ratio_1x_over_half": round(s_.staff_hours[1.0] / s_.staff_hours[0.5], 4),
                "shop_staff_ratio_4x_over_2x": round(s_.staff_hours[4.0] / s_.staff_hours[2.0], 4),
                "robust_summary": rob_sum}
    with open(RES / "a1525_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)

    # 図1：客の数と要る人数
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(grid.customers_per_hour, grid.need, "-o", color=BLUE, label="要る人数（平均の待ち2分以内）")
    ax.plot(grid.customers_per_hour, grid.just_enough, "--", color=GRAY, label="ちょうど足りる人数（客の数×3分÷60分）")
    ax.plot(grid.customers_per_hour, grid.customers_per_hour / 20 * g.need[20], ":", color=ORANGE, label=f"1時間20人の店の人数（{int(g.need[20])}人）を客の数に比例して増やした線")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("1時間に来る客の数（人）"); ax.set_ylabel("人数（人）"); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"客が2倍でも人数は2倍より少なく済む（40人→80人で{int(g.need[40])}人→{int(g.need[80])}人、160人→320人で{int(g.need[160])}人→{int(g.need[320])}人）", fontsize=10.5)
    save(fig, "a1525_need_by_size.png", SRC)

    # 図2：1人あたりの受けられる客の数
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(np.arange(len(grid)), grid.customers_per_staff_hour, color=BLUE)
    for i, v in enumerate(grid.customers_per_staff_hour):
        ax.text(i, v + 0.3, f"{v:g}", ha="center", fontsize=7.5)
    ax.axhline(20, color=GRAY, lw=0.8, ls="--"); ax.text(len(grid) - 0.5, 20.3, "1人が休まず受け続けたときの20人", color=GRAY, fontsize=8, ha="right")
    ax.set_xticks(np.arange(len(grid))); ax.set_xticklabels(grid.customers_per_hour, fontsize=8.5)
    ax.set_xlabel("1時間に来る客の数（人）"); ax.set_ylabel("1人が1時間に受けた客の数（人）"); ax.set_ylim(0, 22)
    ax.set_title(f"1人あたりの受けられる客の数は、1時間10人の店で{g.customers_per_staff_hour[10]:g}人、320人の店で{g.customers_per_staff_hour[320]:g}人", fontsize=10.5)
    save(fig, "a1525_per_staff.png", SRC)

    # 図3：確かめ12通りの、2倍にしたときの人数の比（点は12通り、線は基本）
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    pairs = list(zip(CHAIN[:-1], CHAIN[1:])); xs = np.arange(len(pairs))
    for j, (a, b) in enumerate(pairs):
        v = rob[f"ratio_{a}_{b}"].to_numpy()
        ax.vlines(j, v.min(), v.max(), color=LIGHT, lw=8)
        vals, cnt = np.unique(v, return_counts=True)
        ys = []
        for vv in vals[::-1]:                     # 上から順に、文字が重ならないように少しずらす
            ys.append(min(vv, ys[-1] - 0.07) if ys else vv)
        for vv, cc, yt in zip(vals[::-1], cnt[::-1], ys):
            ax.scatter(j, vv, s=18 + 14 * cc, color=GRAY, zorder=3)
            ax.text(j + 0.12, yt, f"{vv:g}（{cc}通り）", fontsize=7.5, va="center", color=INK)
    base = rob[(rob.service == "基本") & (rob.target == "平均2分以内")].iloc[0]
    ax.plot(xs, [base[f"ratio_{a}_{b}"] for a, b in pairs], "-o", color=BLUE, lw=2, label="基本（ばらつき基本・平均2分以内）")
    ax.axhline(2, color=ORANGE, lw=0.9, ls="--"); ax.text(-0.3, 2.04, "2倍", color=ORANGE, fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{a}→{b}人" for a, b in pairs], fontsize=9); ax.set_xlim(-0.4, len(pairs) - 0.2)
    ax.set_ylim(0, 2.4); ax.set_ylabel("客を2倍にしたときの要る人数の比（倍）"); ax.set_xlabel("1時間に来る客の数")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"受ける時間のばらつき3通り×待ちの目標4通り（12通り）で、比は{rob_sum['ratio_min']:g}〜{rob_sum['ratio_max']:g}倍", fontsize=10.5)
    save(fig, "a1525_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
