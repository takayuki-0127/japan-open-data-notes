"""1527 要る人数を1時間ごとに決めるのと15分ごとに決めるのとで、1時間の中の山で足りなくなる時間と、要る人の時間の合計はどれだけ違うか（シフトの人数）

架空の施設の受付（9時〜21時の12時間）。1時間ごとの来方の見込みを作成者が置き、1時間の中には「毎時0〜15分が多く、30〜45分が少ない」波を置く。
要る人数：その来方が続いたとき、平均の待ちが目標（基本2分）以内になる最小の人数（客がでたらめに来て、受ける時間が長いほどなだらかに少なくなる形の
ときの待ちの式で出す）。1分ごとの来方で出した「1分ごとに要る人数」を物差しにし、決めた人数がそれより少ない分を「足りない時間」として数える。
決め方は4つ：①1時間ごと（その時間の平均の来方）②30分ごと ③15分ごと ④1時間ごと（その時間の中でいちばん混む15分に合わせる）。
人数は15分の区切りでいつでも変えられるとし、勤務の長さの決まりは入れない。客は1列に並び、空いた人に順に受けてもらう。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1527
SRC = "出典：架空の施設の受付（作成者が置いた来方・受ける時間からの乱数、seed 1527）"
OPEN_H = 9
HOURS = 12
DAY_MIN = HOURS * 60
SL = 15                                     # 人数を変えられる区切り（分）
NS = DAY_MIN // SL
BASE_L = np.array([0.5, 0.8, 1.1, 1.5, 1.7, 1.2, 0.9, 0.9, 1.1, 1.4, 1.2, 0.7])  # 1分あたりの客（1時間の平均）
A_BASE, SVC_BASE, TARGET = 0.5, 3.0, 2.0
PLANS = [("h60", "1時間ごと（平均）"), ("h30", "30分ごと"), ("h15", "15分ごと"), ("h60peak", "1時間ごと（山に合わせる）")]
DAYS_BASE, DAYS_GRID = 100, 12


def wq(lam, s, c):
    """c 人で受けるときの平均の待ち（分）。客がでたらめに来て、受ける時間が長いほどなだらかに少なくなる形のときの式"""
    a = lam * s
    if c <= a:
        return math.inf
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    pw = c * b / (c - a * (1 - b))
    return pw * s / (c - a)


def need(lam, s, target=TARGET):
    c = max(1, math.ceil(lam * s))
    while wq(lam, s, c) > target:
        c += 1
    return c


def rate(t, L, A):
    h = np.minimum((t // 60).astype(int), HOURS - 1)
    m = t % 60
    return L[h] * (1 + A * np.cos(2 * np.pi * (m - 7.5) / 60))


def avg_rate(t0, t1, L, A, n=60):
    tt = t0 + (np.arange(n) + 0.5) * (t1 - t0) / n
    return float(rate(tt, L, A).mean())


def plans_for(L, A, s, target=TARGET):
    """4つの決め方の、15分ごとの人数"""
    q = np.array([need(avg_rate(j * SL, (j + 1) * SL, L, A), s, target) for j in range(NS)])
    h30 = np.array([need(avg_rate(j * 30, (j + 1) * 30, L, A), s, target) for j in range(DAY_MIN // 30)])
    h60 = np.array([need(avg_rate(j * 60, (j + 1) * 60, L, A), s, target) for j in range(HOURS)])
    return {"h60": np.repeat(h60, 4), "h30": np.repeat(h30, 2), "h15": q,
            "h60peak": np.repeat(q.reshape(HOURS, 4).max(1), 4)}


def need_1min(L, A, s, target=TARGET):
    t = np.arange(DAY_MIN) + 0.5
    return np.array([need(x, s, target) for x in rate(t, L, A)])


def make_day(rng, L, A, s):
    lmax = float(L.max() * (1 + A))
    n = rng.poisson(lmax * DAY_MIN)
    t = np.sort(rng.random(n) * DAY_MIN)
    keep = rng.random(n) < rate(t, L, A) / lmax
    t = t[keep]
    svc = rng.exponential(s, len(t))
    return t, svc


def next_on_table(c):
    K = int(c.max())
    nxt = [[NS] * NS for _ in range(K)]
    for k in range(K):
        j_next = NS
        for j in range(NS - 1, -1, -1):
            if k < c[j]:
                j_next = j
            nxt[k][j] = j_next
    return nxt


def run_day(t, svc, c):
    """1列に並び、空いた人に順に受けてもらう。人数は15分の区切りで変わる。受けている途中で区切りが来ても最後まで受ける。
    閉める時刻（21時）までに来た客は、最後の区切りの人数で受け終わるまで受ける"""
    K = int(c.max()); nxt = next_on_table(c); cl = int(c[-1]); cc = [int(x) for x in c]
    free = [0.0] * K
    w = np.empty(len(t))
    for i in range(len(t)):
        ti = t[i]; best = math.inf; bk = -1
        for k in range(K):
            st = free[k] if free[k] > ti else ti
            j = int(st // SL)
            if j >= NS:
                if k >= cl:
                    continue
            elif k >= cc[j]:
                jj = nxt[k][j]
                if jj >= NS:
                    continue
                st = jj * SL
            if st < best:
                best = st; bk = k
        free[bk] = best + svc[i]
        w[i] = best - ti
    return w


def evaluate(L, A, s, days, seed, keep_first=False, target=TARGET):
    pl = plans_for(L, A, s, target)
    n1 = need_1min(L, A, s, target)
    rng = np.random.default_rng(seed)
    daysdata = [make_day(rng, L, A, s) for _ in range(days)]
    out = {}
    first = None
    for key, _ in PLANS:
        c = pl[key]
        c1 = np.repeat(c, SL)
        short_min = int((c1 < n1).sum())
        short_pmin = int(np.maximum(n1 - c1, 0).sum())
        ws, ts = [], []
        for (t, svc) in daysdata:
            w = run_day(t, svc, c)
            ws.append(w); ts.append(t)
        w = np.concatenate(ws); tt = np.concatenate(ts)
        inq = (tt % 60) < 15
        hr = np.minimum((tt // 60).astype(int), HOURS - 1)
        hmeans = np.array([w[hr == h].mean() for h in range(HOURS)])
        qmeans = np.array([w[(tt // SL).astype(int) == j].mean() for j in range(NS)])
        out[key] = {"staff_hours": float(c.sum() * SL / 60), "short_minutes": short_min,
                    "short_person_min": short_pmin, "mean_wait": float(w.mean()),
                    "share_ge5": float((w >= 5).mean() * 100), "share_ge10": float((w >= 10).mean() * 100),
                    "mean_wait_q1": float(w[inq].mean()), "mean_wait_other": float(w[~inq].mean()),
                    "share_ge5_q1": float((w[inq] >= 5).mean() * 100),
                    "worst_hour_mean": float(hmeans.max()), "worst_quarter_mean": float(qmeans.max()),
                    "quarters_over_target": int((qmeans > target).sum()), "customers": int(len(w)),
                    "c": c, "hmeans": hmeans, "qmeans": qmeans}
        if keep_first and key == "h60":
            first = (ts[0], ws[0])
    return out, n1, first, pl


def main():
    t0 = time.time()
    L = BASE_L
    base, n1, first, pl = evaluate(L, A_BASE, SVC_BASE, DAYS_BASE, SEED, keep_first=True)
    # データ：基本の1日目の客（4つの決め方の待ち）
    rng = np.random.default_rng(SEED)
    t, svc = make_day(rng, L, A_BASE, SVC_BASE)
    d = pd.DataFrame({"arrive_min": np.round(t, 3), "service_min": np.round(svc, 3)})
    for key, _ in PLANS:
        d["wait_" + key] = np.round(run_day(t, svc, pl[key]), 3)
    d.to_csv(DATA / "day1_customers.csv", index=False)
    # 15分ごとの人数
    rows = []
    for j in range(NS):
        r = {"slot_start": f"{OPEN_H + j * SL // 60}:{(j * SL) % 60:02d}",
             "rate_per_min": round(avg_rate(j * SL, (j + 1) * SL, L, A_BASE), 4),
             "need_1min_max": int(n1[j * SL:(j + 1) * SL].max())}
        for key, _ in PLANS:
            r["staff_" + key] = int(pl[key][j]); r["wait_" + key] = round(base[key]["qmeans"][j], 3)
        rows.append(r)
    slots = pd.DataFrame(rows); slots.to_csv(RES / "by_quarter.csv", index=False)
    tab = pd.DataFrame([{"plan": key, "plan_ja": ja, **{k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in base[key].items() if k not in ("c", "hmeans", "qmeans")}} for key, ja in PLANS])
    tab.to_csv(RES / "plans_base.csv", index=False)
    # 確かめ：波の強さ × 受ける時間 × 店の大きさ
    grid = []
    gi = 0
    for A in [0.0, 0.25, 0.5, 0.75]:
        for s in [2.0, 3.0, 4.0]:
            for sc in [0.5, 1.0, 2.0]:
                gi += 1
                o, _, _, _ = evaluate(L * sc, A, s, DAYS_GRID, SEED + gi)
                r = {"wave_A": A, "service_mean_min": s, "size_scale": sc}
                for key, _ in PLANS:
                    for m in ["staff_hours", "short_minutes", "short_person_min", "mean_wait", "share_ge5",
                              "mean_wait_q1", "worst_quarter_mean"]:
                        r[f"{key}_{m}"] = round(o[key][m], 3) if isinstance(o[key][m], float) else o[key][m]
                grid.append(r)
    grid = pd.DataFrame(grid)
    grid["h15_vs_h60_staff_pct"] = np.round((grid.h15_staff_hours / grid.h60_staff_hours - 1) * 100, 2)
    grid["peak_vs_h15_staff_pct"] = np.round((grid.h60peak_staff_hours / grid.h15_staff_hours - 1) * 100, 2)
    grid["h60_vs_h15_wait_ratio"] = np.round(grid.h60_mean_wait / grid.h15_mean_wait, 3)
    grid.to_csv(RES / "grid.csv", index=False)
    g = grid[grid.wave_A > 0]; g0 = grid[grid.wave_A == 0]
    b = base
    res = {
        "setting": {"hours": "9-21", "hourly_rate_per_min": BASE_L.tolist(), "wave_A": A_BASE,
                    "service_mean_min": SVC_BASE, "target_mean_wait_min": TARGET, "days": DAYS_BASE, "seed": SEED,
                    "quarter_multipliers": [round(avg_rate(j * SL, (j + 1) * SL, np.ones(HOURS), A_BASE), 4) for j in range(4)],
                    "quarters_per_day": NS, "customers_per_day": round(b["h60"]["customers"] / DAYS_BASE, 2)},
        "base": {key: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b[key].items()
                       if k not in ("c", "hmeans", "qmeans")} for key, _ in PLANS},
        "base_compare": {
            "h15_minus_h60_staff_hours": round(b["h15"]["staff_hours"] - b["h60"]["staff_hours"], 2),
            "h15_vs_h60_staff_pct": round((b["h15"]["staff_hours"] / b["h60"]["staff_hours"] - 1) * 100, 2),
            "peak_minus_h15_staff_hours": round(b["h60peak"]["staff_hours"] - b["h15"]["staff_hours"], 2),
            "peak_vs_h15_staff_pct": round((b["h60peak"]["staff_hours"] / b["h15"]["staff_hours"] - 1) * 100, 2),
            "h60_vs_h15_wait_ratio": round(b["h60"]["mean_wait"] / b["h15"]["mean_wait"], 3),
            "h60_q1_vs_other_wait_ratio": round(b["h60"]["mean_wait_q1"] / b["h60"]["mean_wait_other"], 3),
            "need_1min_person_min": int(n1.sum()), "need_1min_staff_hours": round(n1.sum() / 60, 2)},
        "grid_summary": {
            "n": int(len(grid)),
            "wave_on_h15_vs_h60_staff_pct_range": [float(g.h15_vs_h60_staff_pct.min()), float(g.h15_vs_h60_staff_pct.max())],
            "wave_on_peak_vs_h15_staff_pct_range": [float(g.peak_vs_h15_staff_pct.min()), float(g.peak_vs_h15_staff_pct.max())],
            "wave_on_h60_short_minutes_range": [int(g.h60_short_minutes.min()), int(g.h60_short_minutes.max())],
            "wave_on_h15_short_minutes_range": [int(g.h15_short_minutes.min()), int(g.h15_short_minutes.max())],
            "wave_on_h60_vs_h15_wait_ratio_range": [float(g.h60_vs_h15_wait_ratio.min()), float(g.h60_vs_h15_wait_ratio.max())],
            "wave_on_h60_wait_longer_count": int((g.h60_mean_wait > g.h15_mean_wait).sum()),
            "wave_on_n": int(len(g)),
            "wave_off_h15_vs_h60_staff_pct_range": [float(g0.h15_vs_h60_staff_pct.min()), float(g0.h15_vs_h60_staff_pct.max())],
            "wave_off_h60_vs_h15_wait_ratio_range": [float(g0.h60_vs_h15_wait_ratio.min()), float(g0.h60_vs_h15_wait_ratio.max())],
            "by_A": {str(A): {"h15_vs_h60_staff_pct_mean": round(float(x.h15_vs_h60_staff_pct.mean()), 2),
                              "h60_short_minutes_mean": round(float(x.h60_short_minutes.mean()), 1),
                              "h15_short_minutes_mean": round(float(x.h15_short_minutes.mean()), 1),
                              "h60_vs_h15_wait_ratio_range": [float(x.h60_vs_h15_wait_ratio.min()), float(x.h60_vs_h15_wait_ratio.max())],
                              "peak_vs_h15_staff_pct_range": [float(x.peak_vs_h15_staff_pct.min()), float(x.peak_vs_h15_staff_pct.max())]}
                     for A, x in grid.groupby("wave_A")}},
    }
    with open(RES / "a1527_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：15分ごとの人数（4つの決め方）と1分ごとに要る人数（11〜14時）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    lo, hi = 2 * 60, 5 * 60
    tm = np.arange(lo, hi)
    ax.step(OPEN_H + tm / 60, n1[lo:hi], where="post", color=GRAY, lw=1.2, label="1分ごとに要る人数（物差し）")
    cols = {"h60": ORANGE, "h15": BLUE, "h60peak": GREEN}
    for key, ja in PLANS:
        if key == "h30":
            continue
        c1 = np.repeat(pl[key], SL)[lo:hi]
        ax.step(OPEN_H + tm / 60, c1 + {"h60": 0.0, "h15": 0.08, "h60peak": 0.16}[key], where="post",
                color=cols[key], lw=2, label=ja)
    ax.set_ylim(0, None)
    ax.set_xlabel("時刻"); ax.set_ylabel("置く人数（人）")
    ax.set_xticks(range(11, 15)); ax.set_xticklabels([f"{h}時" for h in range(11, 15)])
    ax.set_title("1時間ごとに平均で決めると、毎時0〜15分の山で足りない（11〜14時）")
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, "a1527_staff_steps.png", SRC + "\n線は重ならないよう少しずらした。要る人数は平均の待ち2分以内になる最小の人数（作成者の置いた物差し）")

    # 図2：人の時間の合計と足りない時間
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    names = [ja for _, ja in PLANS]
    sh = [b[k]["staff_hours"] for k, _ in PLANS]
    sm = [b[k]["short_minutes"] for k, _ in PLANS]
    colors = [ORANGE, LIGHT, BLUE, GREEN]
    axs[0].barh(names[::-1], sh[::-1], color=colors[::-1])
    for i, v in enumerate(sh[::-1]):
        axs[0].text(v, i, f" {v:.1f}", va="center", fontsize=9)
    axs[0].set_xlim(0, max(sh) * 1.2); axs[0].set_xlabel("1日の人の時間の合計（人×時間）")
    axs[0].set_title("人の時間の合計")
    axs[1].barh(names[::-1], sm[::-1], color=colors[::-1])
    for i, v in enumerate(sm[::-1]):
        axs[1].text(v, i, f" {v}分", va="center", fontsize=9)
    axs[1].set_xlim(0, max(sm) * 1.25); axs[1].set_xlabel("1分ごとに要る人数より少ない時間（分、12時間のうち）")
    axs[1].set_yticklabels([]); axs[1].set_title("足りない時間")
    fig.suptitle("15分ごとは1時間ごと（平均）と人の時間がほぼ同じで、足りない時間は少ない（基本の置き方）", fontsize=12, y=1.06)
    save(fig, "a1527_hours_short.png", SRC + "。足りない時間は置いた来方からの式どおりの値")

    # 図3：平均の待ち（毎時0〜15分に来た客とそれ以外）
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(PLANS)); wdt = 0.38
    q1 = [b[k]["mean_wait_q1"] for k, _ in PLANS]; ot = [b[k]["mean_wait_other"] for k, _ in PLANS]
    ax.bar(x - wdt / 2, q1, wdt, color=ORANGE, label="毎時0〜15分に来た客")
    ax.bar(x + wdt / 2, ot, wdt, color=BLUE, label="それ以外の時刻に来た客")
    for i in range(len(PLANS)):
        ax.text(x[i] - wdt / 2, q1[i], f"{q1[i]:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(x[i] + wdt / 2, ot[i], f"{ot[i]:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(TARGET, color=GRAY, ls="--", lw=1); ax.text(-0.55, TARGET, "目標2分", color=GRAY, fontsize=8.5, va="bottom", ha="left")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, max(q1) * 1.2); ax.set_ylabel("平均の待ち（分）")
    ax.set_title("1時間ごとに平均で決めると、山の15分に来た客の待ちが長い")
    ax.legend(fontsize=9, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    save(fig, "a1527_wait_quarter.png", SRC + f"。{DAYS_BASE}日分")
    print(json.dumps(res, ensure_ascii=False, indent=1), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
