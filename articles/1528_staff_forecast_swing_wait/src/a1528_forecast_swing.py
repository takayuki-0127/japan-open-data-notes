"""1528 日ごとの客数の見込みが上にも下にも同じだけ外れるとき、見込みどおりの人数を置くと、待ちの平均は見込みが当たった日よりどれだけ長くなるか（シフトの人数）

架空の店のレジ（10時〜22時の12時間）。1時間ごとの客数の見込みを作成者が置き、その見込みで、平均の待ちが目標（基本1分）以内になる
最小の人数を1時間ごとに決める（客がでたらめに来て、受ける時間が長いほどなだらかに少なくなる形のときの待ちの式で出す）。
実際の客数は、日ごとに見込みの (1+e) 倍になる（e はその日のすべての時間帯に同じだけかかる）。基本は e が +20% か −20% のどちらかで、半々。
同じ客の並び（同じ乱数）から、見込みどおり・20%多い・20%少ない日を作り（少ない日は、多い日の客から決まった割合で間引く）、待ちを比べる。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1528
SRC = "出典：架空の店のレジ（作成者が置いた客数の見込み・外れ方・受ける時間からの乱数、seed 1528）"
OPEN_H, HOURS = 10, 12
DAY_MIN = HOURS * 60
F = np.array([0.8, 1.2, 2.0, 2.4, 1.6, 1.2, 1.2, 1.6, 2.4, 2.8, 2.0, 1.2])   # 1分あたりの客の見込み
SVC, TARGET, ERR = 2.0, 1.0, 0.20
DAYS_BASE, DAYS_GRID = 150, 15


def wq(lam, s, c):
    a = lam * s
    if c <= a:
        return math.inf
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1 - b)) * s / (c - a)


def need(lam, s, target):
    c = max(1, math.ceil(lam * s))
    while wq(lam, s, c) > target:
        c += 1
    return c


def staff(Fc, s, target):
    return np.array([need(x, s, target) for x in Fc])


def base_stream(rng, Fc, emax, s):
    """見込みの (1+emax) 倍の客の並び。u は間引きに使う数"""
    lam = Fc * (1 + emax)
    t = np.concatenate([h * 60 + np.sort(rng.random(rng.poisson(lam[h] * 60)) * 60) for h in range(HOURS)])
    return t, rng.random(len(t)), rng.exponential(s, len(t))


def thin(stream, e, emax):
    t, u, svc = stream
    k = u < (1 + e) / (1 + emax)
    return t[k], svc[k]


def run_day(t, svc, c):
    """1列に並び、空いた人に順に受けてもらう。人数は1時間ごとに変わる。受けている途中で時間が変わっても最後まで受ける。
    閉める時刻までに来た客は、最後の時間の人数で受け終わるまで受ける"""
    K = int(c.max()); cc = [int(x) for x in c]; cl = cc[-1]
    nxt = []
    for k in range(K):
        row = [HOURS] * HOURS; jn = HOURS
        for j in range(HOURS - 1, -1, -1):
            if k < cc[j]:
                jn = j
            row[j] = jn
        nxt.append(row)
    free = [0.0] * K
    w = np.empty(len(t))
    for i in range(len(t)):
        ti = t[i]; best = math.inf; bk = -1
        for k in range(K):
            st = free[k] if free[k] > ti else ti
            j = int(st // 60)
            if j >= HOURS:
                if k >= cl:
                    continue
            elif k >= cc[j]:
                jj = nxt[k][j]
                if jj >= HOURS:
                    continue
                st = jj * 60
            if st < best:
                best = st; bk = k
        free[bk] = best + svc[i]
        w[i] = best - ti
    return w


def summarize(ws, ts):
    w = np.concatenate(ws); t = np.concatenate(ts)
    hr = np.minimum((t // 60).astype(int), HOURS - 1)
    return {"mean_wait": float(w.mean()), "share_ge5": float((w >= 5).mean() * 100),
            "share_ge10": float((w >= 10).mean() * 100), "customers_per_day": float(len(w) / len(ws)),
            "day_mean_max": float(max(x.mean() for x in ws)),
            "hour_means": [float(w[hr == h].mean()) for h in range(HOURS)]}


def pm_mean(o_lo, o_hi, key="mean_wait"):
    """多い日と少ない日が半々のとき、その日々に来た客全体での平均（客の数で重みを付ける）"""
    nl, nh = o_lo["customers_per_day"], o_hi["customers_per_day"]
    return (o_lo[key] * nl + o_hi[key] * nh) / (nl + nh)


def levels(Fc, s, c, errs, days, seed, emax):
    rng = np.random.default_rng(seed)
    streams = [base_stream(rng, Fc, emax, s) for _ in range(days)]
    out = {}
    for e in errs:
        ws, ts = [], []
        for st in streams:
            t, svc = thin(st, e, emax)
            ws.append(run_day(t, svc, c)); ts.append(t)
        out[e] = summarize(ws, ts)
    return out, streams


def main():
    t0 = time.time()
    c = staff(F, SVC, TARGET)
    errs = [-ERR, 0.0, ERR]
    base, streams = levels(F, SVC, c, errs, DAYS_BASE, SEED, ERR)
    lo, mid, hi = base[-ERR], base[0.0], base[ERR]
    pm_w = pm_mean(lo, hi)
    pm_ge5 = pm_mean(lo, hi, "share_ge5")
    # データ：1日目
    t, u, svc = streams[0]
    d = pd.DataFrame({"arrive_min": np.round(t, 3), "thin_u": np.round(u, 5), "service_min": np.round(svc, 3)})
    for e, nm in [(-ERR, "minus20"), (0.0, "exact"), (ERR, "plus20")]:
        tt, ss = thin(streams[0], e, ERR)
        k = u < (1 + e) / (1 + ERR)
        w = np.full(len(t), np.nan); w[k] = run_day(tt, ss, c)
        d["wait_" + nm] = np.round(w, 3)
    d.to_csv(DATA / "day1_customers.csv", index=False)
    # 時間帯ごと
    hrs = pd.DataFrame({"hour": [f"{OPEN_H + h}時台" for h in range(HOURS)], "forecast_per_min": F, "staff": c,
                        "load_exact": np.round(F * SVC / c, 4), "load_plus20": np.round(F * 1.2 * SVC / c, 4),
                        "load_minus20": np.round(F * 0.8 * SVC / c, 4),
                        "formula_wait_exact": [round(wq(F[h], SVC, int(c[h])), 4) for h in range(HOURS)],
                        "formula_wait_plus20": [round(min(wq(F[h] * 1.2, SVC, int(c[h])), 9999), 4) for h in range(HOURS)],
                        "formula_wait_minus20": [round(wq(F[h] * 0.8, SVC, int(c[h])), 4) for h in range(HOURS)],
                        "wait_minus20": np.round(lo["hour_means"], 3), "wait_exact": np.round(mid["hour_means"], 3),
                        "wait_plus20": np.round(hi["hour_means"], 3)})
    hrs.to_csv(RES / "by_hour.csv", index=False)
    # 外れ方の形：e が −20%〜+20% のどこかに一様に散らばる日
    rng = np.random.default_rng(SEED + 1)
    eu = rng.uniform(-ERR, ERR, DAYS_BASE)
    ws, ts = [], []
    for st, e in zip(streams, eu):
        tt, ss = thin(st, e, ERR); ws.append(run_day(tt, ss, c)); ts.append(tt)
    uni = summarize(ws, ts)
    uni_day = pd.DataFrame({"e": np.round(eu, 4), "day_mean_wait": np.round([x.mean() for x in ws], 4)})
    # 見込みに上乗せして人数を決める
    up_rows = []
    for upl in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        cu = staff(F * (1 + upl), SVC, TARGET)
        o, _ = levels(F, SVC, cu, [-ERR, ERR], DAYS_BASE, SEED, ERR)
        up_rows.append({"uplift_pct": round(upl * 100), "staff_hours": int(cu.sum()),
                        "added_hours": " ".join(f"{OPEN_H + h}時台+{int(cu[h] - c[h])}" for h in range(HOURS) if cu[h] > c[h]),
                        "mean_wait_pm20": round(pm_mean(o[-ERR], o[ERR]), 4),
                        "mean_wait_minus20": round(o[-ERR]["mean_wait"], 4), "mean_wait_plus20": round(o[ERR]["mean_wait"], 4),
                        "share_ge5_pm20": round(pm_mean(o[-ERR], o[ERR], "share_ge5"), 3)})
    up = pd.DataFrame(up_rows); up.to_csv(RES / "uplift.csv", index=False)
    reach = up[up.mean_wait_pm20 <= mid["mean_wait"]]
    # 確かめ：外れの大きさ × 目標 × 店の大きさ
    grid = []; gi = 0
    for x in [0.10, 0.20, 0.30]:
        for tg in [0.5, 1.0, 2.0]:
            for sc in [0.5, 1.0, 2.0]:
                gi += 1
                cg = staff(F * sc, SVC, tg)
                o, _ = levels(F * sc, SVC, cg, [-x, 0.0, x], DAYS_GRID, SEED + 100 + gi, x)
                pm = pm_mean(o[-x], o[x])
                grid.append({"err_pct": round(x * 100), "target_min": tg, "size_scale": sc, "staff_hours": int(cg.sum()),
                             "mean_wait_exact": round(o[0.0]["mean_wait"], 4), "mean_wait_minus": round(o[-x]["mean_wait"], 4),
                             "mean_wait_plus": round(o[x]["mean_wait"], 4), "mean_wait_pm": round(pm, 4),
                             "pm_vs_exact_ratio": round(pm / o[0.0]["mean_wait"], 3),
                             "pm_day_avg_vs_exact_ratio": round((o[-x]["mean_wait"] + o[x]["mean_wait"]) / 2 / o[0.0]["mean_wait"], 3),
                             "plus_increase_vs_minus_decrease": round((o[x]["mean_wait"] - o[0.0]["mean_wait"]) /
                                                                       (o[0.0]["mean_wait"] - o[-x]["mean_wait"]), 3),
                             "share_ge5_exact": round(o[0.0]["share_ge5"], 3), "share_ge5_pm": round(pm_mean(o[-x], o[x], "share_ge5"), 3)})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    r3 = lambda v: round(v, 3)
    res = {
        "setting": {"hours": "10-22", "forecast_per_min": F.tolist(), "service_mean_min": SVC, "target_mean_wait_min": TARGET,
                    "error": ERR, "days": DAYS_BASE, "staff_by_hour": c.tolist(), "staff_hours": int(c.sum()), "seed": SEED},
        "base": {"minus20": {k: r3(v) for k, v in lo.items() if k != "hour_means"},
                 "exact": {k: r3(v) for k, v in mid.items() if k != "hour_means"},
                 "plus20": {k: r3(v) for k, v in hi.items() if k != "hour_means"},
                 "pm20_mean_wait": r3(pm_w), "pm20_vs_exact_ratio": r3(pm_w / mid["mean_wait"]),
                 "pm20_minus_exact_min": r3(pm_w - mid["mean_wait"]),
                 "pm20_day_avg_mean_wait": r3((lo["mean_wait"] + hi["mean_wait"]) / 2),
                 "pm20_day_avg_vs_exact_ratio": r3((lo["mean_wait"] + hi["mean_wait"]) / 2 / mid["mean_wait"]),
                 "plus_increase_min": r3(hi["mean_wait"] - mid["mean_wait"]),
                 "minus_decrease_min": r3(mid["mean_wait"] - lo["mean_wait"]),
                 "plus_increase_vs_minus_decrease": r3((hi["mean_wait"] - mid["mean_wait"]) / (mid["mean_wait"] - lo["mean_wait"])),
                 "pm20_share_ge5": r3(pm_ge5), "plus20_share_of_wait_total_pct":
                     r3(hi["mean_wait"] * hi["customers_per_day"] / (hi["mean_wait"] * hi["customers_per_day"] + lo["mean_wait"] * lo["customers_per_day"]) * 100),
                 "max_load_plus20": r3(float((F * 1.2 * SVC / c).max())), "max_load_exact": r3(float((F * SVC / c).max())),
                 "hours_load_plus20_ge_095": int(((F * 1.2 * SVC / c) >= 0.95).sum())},
        "uniform": {"mean_wait": r3(uni["mean_wait"]), "vs_exact_ratio": r3(uni["mean_wait"] / mid["mean_wait"]),
                    "share_ge5": r3(uni["share_ge5"])},
        "uplift": {"first_reaching_exact_pct": (int(reach.uplift_pct.iloc[0]) if len(reach) else None),
                   "staff_hours_at_reach": (int(reach.staff_hours.iloc[0]) if len(reach) else None)},
        "grid_summary": {"n": int(len(grid)),
                         "pm_vs_exact_ratio_range": [float(grid.pm_vs_exact_ratio.min()), float(grid.pm_vs_exact_ratio.max())],
                         "pm_longer_count": int((grid.mean_wait_pm > grid.mean_wait_exact).sum()),
                         "pm_day_avg_vs_exact_ratio_range": [float(grid.pm_day_avg_vs_exact_ratio.min()), float(grid.pm_day_avg_vs_exact_ratio.max())],
                         "pm_day_avg_longer_count": int((grid.pm_day_avg_vs_exact_ratio > 1).sum()),
                         "by_err_day_avg": {str(k): [float(x.pm_day_avg_vs_exact_ratio.min()), float(x.pm_day_avg_vs_exact_ratio.max())] for k, x in grid.groupby("err_pct")},
                         "by_scale": {str(k): [float(x.pm_vs_exact_ratio.min()), float(x.pm_vs_exact_ratio.max())] for k, x in grid.groupby("size_scale")},
                         "plus_vs_minus_range": [float(grid.plus_increase_vs_minus_decrease.min()), float(grid.plus_increase_vs_minus_decrease.max())],
                         "by_err": {str(k): [float(x.pm_vs_exact_ratio.min()), float(x.pm_vs_exact_ratio.max())] for k, x in grid.groupby("err_pct")}},
    }
    with open(RES / "a1528_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    uni_day.to_csv(RES / "uniform_days.csv", index=False)

    # 図1：3つの日の平均の待ち
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["20%少ない日", "見込みどおりの日", "20%多い日", "±20%が半々の日\n（来た客全体）"]
    vals = [lo["mean_wait"], mid["mean_wait"], hi["mean_wait"], pm_w]
    bars = ax.bar(labs, vals, color=[LIGHT, GRAY, ORANGE, BLUE])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.18); ax.set_ylabel("平均の待ち（分）")
    ax.set_title("多い日の伸びが少ない日の縮みより大きく、外れる日の平均は長くなる")
    save(fig, "a1528_three_days.png", SRC + f"\n見込みどおりの人数（1日{int(c.sum())}人×時間）のまま、各{DAYS_BASE}日分")
    # 図2：時間帯ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(HOURS)
    ax.plot(x, lo["hour_means"], "o-", color=LIGHT, label="20%少ない日")
    ax.plot(x, mid["hour_means"], "o-", color=GRAY, label="見込みどおりの日")
    ax.plot(x, hi["hour_means"], "o-", color=ORANGE, label="20%多い日")
    ax.set_xticks(x); ax.set_xticklabels([f"{OPEN_H + h}" for h in range(HOURS)])
    ax.set_xlabel("来た時刻（時台）"); ax.set_ylabel("平均の待ち（分）"); ax.set_ylim(0, None)
    ax.set_title("20%多い日の待ちは、13時台と18〜20時台で大きく伸びる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1528_by_hour.png", SRC + f"。各{DAYS_BASE}日分")
    # 図3：上乗せ（人数が変わる上乗せごと）
    gq = up.groupby("staff_hours", sort=True).agg(lo_=("uplift_pct", "min"), hi_=("uplift_pct", "max"),
                                                  w=("mean_wait_pm20", "first")).reset_index()
    labs = [("上乗せなし" if r.hi_ == 0 else (f"上乗せ{r.lo_}%" if r.lo_ == r.hi_ else f"上乗せ{r.lo_}〜{r.hi_}%"))
            + f"\n1日{r.staff_hours}人×時間" for r in gq.itertuples()]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(labs, gq.w, color=[ORANGE, BLUE, GREEN][:len(gq)], width=0.6)
    for b_, v in zip(bars, gq.w):
        ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(mid["mean_wait"], color=GRAY, ls="--", lw=1)
    ax.text(len(gq) - 0.55, mid["mean_wait"] + 0.02, f"見込みどおりの日\n（上乗せなし）{mid['mean_wait']:.3f}分", ha="right", va="bottom", fontsize=8.5, color=GRAY)
    ax.set_ylim(0, max(gq.w) * 1.18); ax.set_ylabel("±20%が半々の日の平均の待ち（分）")
    ax.set_title("見込みに上乗せして人数を決めたときの、外れる日の平均の待ち")
    save(fig, "a1528_uplift.png", SRC + f"。各{DAYS_BASE}日分（±20%の日それぞれ、基本と同じ客の並び）\n上乗せ5〜20%はどれも人数が同じになる（人数は整数）")
    print(json.dumps(res, ensure_ascii=False, indent=1), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
