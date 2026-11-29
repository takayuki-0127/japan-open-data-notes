"""A1526 催しの回が終わるたびに客がまとまって来ると、1時間の客数が同じでも、ばらばらに来るときより要る人数はどれだけ増えるのか"""
import heapq, json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1526
SRC = "出典：架空の催しの会場の案内の持ち場（作成者が置いた客の来方・受ける時間からの乱数、seed 1526）"

HOURS = 8                         # 10〜18時
SVC_MEAN, SVC_SHAPE = 3.0, 2.0    # 1人の客を受ける時間：平均3分、右に裾を引く形（標準偏差は約2.12分）
TARGET = 2.0                      # 待ちの目標：1日を通した平均の待ち2分以内
DAYS = 150
BASE = {"lam": 60, "share": 0.8, "window": 10, "interval": 60}


def arrivals(rng, lam, share, window, interval, days=DAYS):
    """毎時、平均 lam 人。そのうち share の割合の客は、回が終わった時刻（interval 分ごと）から window 分の間にまとまって来る。
    残りは1時間のどこにでもでたらめに来る。1時間に来る客の数の平均は、share・window に関係なく lam（作りどおり）"""
    T = []
    for d in range(days):
        for h in range(HOURS):
            n = rng.poisson(lam)
            burst = rng.random(n) < share
            t = np.where(burst, 0.0, rng.uniform(0, 60, n))
            nb = int(burst.sum())
            k = rng.integers(0, 60 // interval, nb)            # どの回のあとか（1時間に 60/interval 回）
            t[burst] = k * interval + rng.uniform(0, window, nb)
            T.append(d * 10000 + h * 60 + np.sort(t))         # 日と日のあいだは大きくあける（閉める前に並んだ客は受け終える）
    arr = np.concatenate(T)
    return arr, rng.gamma(SVC_SHAPE, SVC_MEAN / SVC_SHAPE, len(arr))


def wait_const(arr, s, c):
    free = [0.0] * c
    w = np.empty(len(arr))
    for i in range(len(arr)):
        a = arr[i]; f = heapq.heappop(free)
        st = a if a > f else f
        w[i] = st - a
        heapq.heappush(free, st + s[i])
    return w


def need(arr, s, lam):
    c = max(1, math.ceil(lam * SVC_MEAN / 60))
    al, sl = arr.tolist(), s.tolist()
    while True:
        w = wait_const(al, sl, c)
        if w.mean() <= TARGET:
            return c, w
        c += 1


def main():
    t0 = time.time()
    # 1) 基本：1時間60人、8割が回の終わりから10分の間に来る
    rng = np.random.default_rng(SEED)
    arr_r, s_r = arrivals(rng, BASE["lam"], 0.0, BASE["window"], 60)
    c_rand, w_rand = need(arr_r, s_r, BASE["lam"])
    rng = np.random.default_rng(SEED)
    arr_b, s_b = arrivals(rng, BASE["lam"], BASE["share"], BASE["window"], 60)
    c_burst, w_burst = need(arr_b, s_b, BASE["lam"])
    w_b_at_rand = wait_const(arr_b.tolist(), s_b.tolist(), c_rand)
    per_hour_r = len(arr_r) / (DAYS * HOURS); per_hour_b = len(arr_b) / (DAYS * HOURS)
    rate_ratio = BASE["share"] * 60 / BASE["window"] + (1 - BASE["share"])

    def st(w):
        return {"wait_mean": round(float(w.mean()), 3), "wait_p90": round(float(np.quantile(w, 0.9)), 3),
                "over10_pct": round(float((w >= 10).mean() * 100), 3), "no_wait_pct": round(float((w <= 1e-9).mean() * 100), 3)}
    # 来た時刻（1時間の中の何分目）ごとの平均の待ち
    mr = (arr_r % 10000) % 60; mb = (arr_b % 10000) % 60
    prof = pd.DataFrame({"minute": np.arange(60)})
    for nm, m, w in (("random_at_rand", mr, w_rand), ("burst_at_rand", mb, w_b_at_rand), ("burst_at_burst", mb, w_burst)):
        g = pd.Series(w).groupby(np.floor(m).astype(int)).mean()
        prof[nm + "_wait_mean"] = g.reindex(range(60)).round(3).to_numpy()
    prof["random_arrivals_per_day"] = np.bincount(np.floor(mr).astype(int), minlength=60)[:60] / DAYS
    prof["burst_arrivals_per_day"] = np.bincount(np.floor(mb).astype(int), minlength=60)[:60] / DAYS
    prof.round(3).to_csv(RES / "by_minute.csv", index=False)
    pd.DataFrame({"arrive_min": (arr_b[:500] % 10000), "service_min": s_b[:500], "wait_min_at_need": w_burst[:500],
                  "wait_min_at_random_need": w_b_at_rand[:500]}).round(3).to_csv(DATA / "customers_day1_burst.csv", index=False)

    # 2) まとまり方（割合×何分の間に来るか）と1時間の客の数を変える
    rows = []
    k = 0
    for lam in (30, 60, 120):
        rng = np.random.default_rng(SEED + 100 + k); k += 1
        a0, s0 = arrivals(rng, lam, 0.0, 10, 60)
        c0 = need(a0, s0, lam)[0]
        for share in (0.5, 0.8, 1.0):
            for window in (5, 10, 20, 30):
                for interval in (60, 30):
                    rng = np.random.default_rng(SEED + 100 + k); k += 1
                    a1, s1 = arrivals(rng, lam, share, window, interval)
                    c1, w1 = need(a1, s1, lam)
                    w_at0 = wait_const(a1.tolist(), s1.tolist(), c0)
                    rows.append({"customers_per_hour": lam, "burst_share": share, "window_min": window, "interval_min": interval,
                                 "rate_in_window_vs_hour": round(share * interval / window + (1 - share), 3),
                                 "need_random": c0, "need_burst": c1, "extra": c1 - c0, "ratio": round(c1 / c0, 4),
                                 "wait_mean_at_random_need": round(float(w_at0.mean()), 3),
                                 "over10_pct_at_random_need": round(float((w_at0 >= 10).mean() * 100), 3)})
    grid = pd.DataFrame(rows); grid.to_csv(RES / "grid.csv", index=False)
    g60 = grid[grid.interval_min == 60]
    gsum = {"rows": int(len(grid)), "ratio_min": float(grid.ratio.min()), "ratio_max": float(grid.ratio.max()),
            "extra_min": int(grid.extra.min()), "extra_max": int(grid.extra.max()),
            "interval60_ratio_min": float(g60.ratio.min()), "interval60_ratio_max": float(g60.ratio.max()),
            "rows_extra_zero": int((grid.extra == 0).sum()), "interval60_rows_extra_zero": int((g60.extra == 0).sum()),
            "interval60_rows": int(len(g60)), "uniform_rows": int((grid.rate_in_window_vs_hour == 1).sum()),
            "uniform_rows_extra_zero": int(((grid.rate_in_window_vs_hour == 1) & (grid.extra == 0)).sum()),
            "wait_at_random_need_min": float(grid.wait_mean_at_random_need.min()),
            "wait_at_random_need_max": float(grid.wait_mean_at_random_need.max())}
    for lam in (30, 60, 120):
        d = grid[(grid.customers_per_hour == lam)]
        gsum[f"lam{lam}_ratio_min"] = float(d.ratio.min()); gsum[f"lam{lam}_ratio_max"] = float(d.ratio.max())
    b30 = grid[(grid.customers_per_hour == 60) & (grid.burst_share == 0.8) & (grid.window_min == 10) & (grid.interval_min == 30)].iloc[0]

    main_res = {"settings": {"open_hours": [10, 10 + HOURS], "days": DAYS, "service_mean_min": SVC_MEAN,
                             "service_sd_min": round(SVC_MEAN / math.sqrt(SVC_SHAPE), 3), "target_wait_mean_min": TARGET, **BASE},
                "base": {"customers_per_hour_random": round(per_hour_r, 3), "customers_per_hour_burst": round(per_hour_b, 3),
                         "rate_in_window_vs_hour": round(rate_ratio, 3),
                         "just_enough_hour": BASE["lam"] * SVC_MEAN / 60,
                         "just_enough_window": round(BASE["lam"] * SVC_MEAN / 60 * rate_ratio, 3),
                         "need_random": c_rand, "need_burst": c_burst, "extra": c_burst - c_rand, "ratio": round(c_burst / c_rand, 4),
                         "random_at_random_need": st(w_rand), "burst_at_burst_need": st(w_burst), "burst_at_random_need": st(w_b_at_rand),
                         "interval30_need_burst": int(b30.need_burst), "interval30_ratio": float(b30.ratio)},
                "grid_summary": gsum}
    with open(RES / "a1526_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)

    # 図1：1時間の中の来方
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(prof.minute - 0.2, prof.random_arrivals_per_day / HOURS, 0.4, color=LIGHT, label="ばらばらに来るとき")
    ax.bar(prof.minute + 0.2, prof.burst_arrivals_per_day / HOURS, 0.4, color=ORANGE, label="8割が回の終わりから10分の間に来るとき")
    ax.set_xlim(-1, 60); ax.set_ylim(0, None)
    ax.set_xlabel("回が終わってからの分（1時間の中）"); ax.set_ylabel("1分あたりに来た客の数（1時間あたりの平均）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"1時間の客の数はどちらも約60人（{per_hour_r:.2f}人と{per_hour_b:.2f}人）。まとまる10分の来方は1時間の平均の{rate_ratio:g}倍（作りどおり）", fontsize=10)
    save(fig, "a1526_arrivals_by_minute.png", SRC)

    # 図2：1時間の中の待ち
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(prof.minute, prof.random_at_rand_wait_mean, color=GRAY, lw=1.5, label=f"ばらばらに来る・{c_rand}人")
    ax.plot(prof.minute, prof.burst_at_rand_wait_mean, color=ORANGE, lw=2, label=f"まとまって来る・{c_rand}人（ばらばらのときの人数のまま）")
    ax.plot(prof.minute, prof.burst_at_burst_wait_mean, color=BLUE, lw=2, label=f"まとまって来る・{c_burst}人（平均2分以内になる人数）")
    ax.axhline(TARGET, color=GRAY, lw=0.8, ls=":")
    ax.set_xlim(0, 59); ax.set_ylim(0, None)
    ax.set_xlabel("来た時刻（回が終わってからの分）"); ax.set_ylabel("平均の待ち（分）"); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"ばらばらのときの{c_rand}人のままだと、1日の平均の待ちは{st(w_b_at_rand)['wait_mean']}分", fontsize=10.5)
    save(fig, "a1526_wait_by_minute.png", SRC)

    # 図3：まとまり方ごとの要る人数の比（1時間60人・回は60分ごと）
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
    for ax, lam in zip(axes, (30, 60, 120)):
        for share, col in ((0.5, LIGHT), (0.8, BLUE), (1.0, INK)):
            d = grid[(grid.customers_per_hour == lam) & (grid.burst_share == share) & (grid.interval_min == 60)]
            ax.plot(d.window_min, d.ratio, "-o", color=col, label=f"{int(share * 100)}%がまとまって来る")
        ax.axhline(1, color=GRAY, lw=0.8, ls=":")
        n0 = int(grid[grid.customers_per_hour == lam].need_random.iloc[0])
        ax.set_title(f"1時間{lam}人（ばらばらなら{n0}人）", fontsize=10)
        ax.set_xticks([5, 10, 20, 30]); ax.set_xlabel("まとまって来る時間（分）")
        ax.set_ylim(0, float(grid[grid.interval_min == 60].ratio.max()) + 0.3)
    axes[0].set_ylabel("要る人数の比（まとまる÷ばらばら）"); axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"回は60分ごと。要る人数の比は{gsum['interval60_ratio_min']}〜{gsum['interval60_ratio_max']}倍", fontsize=11.5)
    save(fig, "a1526_ratio_grid.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
