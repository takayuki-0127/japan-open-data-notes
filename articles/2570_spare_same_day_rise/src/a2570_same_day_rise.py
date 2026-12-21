"""2570 拠点どうしで要る数が同じ日に増えるつながりがあると、まとめて減る予備の割合は、つながりのないときの何分の1になるのか？（予備の置き分け）

企画148の共通の場（場の種2565）に、日ごとに16拠点に共通の倍率 g（平均1・ばらつきの係数 cv、日どうしは独立）を入れる
（common.make_demand(cv=…)）。2つの拠点の1日の要る数の相関は cv²/(1＋cv²)（式どおり）。
S は式（common.need_S(..., cv=…)）で決め、シミュレーション（common.short_days、360日を1,000回）で確かめる。
確かめの「倍率を週ごとに共通にする置き方」だけ、記事の番号の種（np.random.default_rng(2570)）で要る数を引き、
S はシミュレーションで決める（式は作っていない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, round_half_up, _pmf, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, TARGET, WARM, DAYS, YEARS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2570
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565。週ごとの倍率は seed 2570）"
CV_MAIN = [0.0, 0.25, 0.5, 1.0]
CV_CURVE = [round(0.05 * i, 2) for i in range(0, 21)]


def fast_need_S(m, cv, target=TARGET, upto=3000):
    """need_S と同じ答えを、確率を一度だけ出して探す（曲線用。主な4通りは need_S と照らす）"""
    tails = []
    for kk in protect(LEAD, REVIEW):
        shape = None if cv <= 0 else kk / cv ** 2
        p = _pmf(kk * m, upto, shape)
        tails.append(1.0 - np.cumsum(p))
    rate = np.mean(tails, axis=0)
    return int(np.argmax(rate <= target))


def corr_formula(cv):
    return cv ** 2 / (1 + cv ** 2)


def sim_need_S(dem, start, axis_sum=False):
    """シミュレーションで、足りない日の割合が2% 以下になるいちばん小さい S（start から上下に探す）"""
    d = dem.sum(axis=2) if axis_sum else dem
    rate = {}

    def r(S):
        if S not in rate:
            rate[S] = float(short_days(d, S).mean())
        return rate[S]
    S = start
    while r(S) > TARGET:
        S += 1
    while S > 0 and r(S - 1) <= TARGET:
        S -= 1
    return S, {str(k): 100 * rate[k] for k in (S - 1, S) if k in rate}


def make_demand_weekly(cv, seed=NO, years=YEARS):
    """週ごとに16拠点に共通の倍率（週は日 mod 7＝0 の日から7日。日−21〜−1 も同じ区切り）"""
    rng = np.random.default_rng(seed)
    a = np.arange(WARM + DAYS) - WARM
    w = a // 7 - (-WARM // 7)
    g = rng.gamma(1.0 / cv ** 2, cv ** 2, size=(years, int(w.max()) + 1))
    lam = np.broadcast_to(g[:, w][:, :, None], (years, WARM + DAYS, N_SITES))
    return rng.poisson(lam).astype(np.int32)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows = []
    for cv in CV_MAIN:
        a, b = need_S(MU, cv=cv), need_S(MU * N_SITES, cv=cv)
        dem = make_demand(cv=cv)
        pool = dem.sum(axis=2)
        x = dem[:, WARM:, 0].ravel().astype(float); y = dem[:, WARM:, 1].ravel().astype(float)
        rows.append({
            "cv": cv, "corr_formula": corr_formula(cv), "corr_sim_S01_S02": float(np.corrcoef(x, y)[0, 1]),
            "S_site": a, "S_sep_total": N_SITES * a, "S_pool": b, "cut_pct": 100 * (1 - b / (N_SITES * a)),
            "ratio_sep_pool": N_SITES * a / b,
            "rate_site_formula_pct": 100 * short_rate(a, MU, cv=cv), "rate_pool_formula_pct": 100 * short_rate(b, MU * N_SITES, cv=cv),
            "rate_site_sim_pct": 100 * float(short_days(dem, a).mean()), "rate_pool_sim_pct": 100 * float(short_days(pool, b).mean()),
            "pool_daily_mean": float(pool[:, WARM:].mean()), "pool_daily_sd": float(pool[:, WARM:].std()),
            "fast_need_S_match": fast_need_S(MU, cv) == a and fast_need_S(MU * N_SITES, cv) == b,
        })
        if cv == 0.5:
            s_site, r_site = sim_need_S(dem, a)
            s_pool, r_pool = sim_need_S(dem, b, axis_sum=True)
            out["sim_need_S_cv0.5"] = {"S_site": s_site, "S_pool": s_pool, "rates_site_pct": r_site, "rates_pool_pct": r_pool}
            hist_cv05 = np.bincount(pool[:, WARM:].ravel(), minlength=80)
        if cv == 0.0:
            hist_cv0 = np.bincount(pool[:, WARM:].ravel(), minlength=80)
        del dem, pool
    by = {r["cv"]: r for r in rows}
    base, c05 = by[0.0], by[0.5]
    out["main"] = {
        "cut_pct_cv0": base["cut_pct"], "cut_pct_cv05": c05["cut_pct"],
        "ratio_cut_cv05_over_cv0": c05["cut_pct"] / base["cut_pct"], "inverse": base["cut_pct"] / c05["cut_pct"],
        "ratio_cut_cv025_over_cv0": by[0.25]["cut_pct"] / base["cut_pct"],
        "ratio_cut_cv1_over_cv0": by[1.0]["cut_pct"] / base["cut_pct"], "inverse_cv1": base["cut_pct"] / by[1.0]["cut_pct"],
        "saved_cv0": base["S_sep_total"] - base["S_pool"], "saved_cv05": c05["S_sep_total"] - c05["S_pool"],
    }
    out["by_cv"] = rows

    # 曲線（式）
    curve = []
    for cv in CV_CURVE:
        a, b = fast_need_S(MU, cv), fast_need_S(MU * N_SITES, cv)
        curve.append({"cv": cv, "corr_formula": corr_formula(cv), "S_site": a, "S_sep_total": N_SITES * a, "S_pool": b,
                      "cut_pct": 100 * (1 - b / (N_SITES * a))})
    out["curve"] = curve

    # 確かめ：倍率を週ごとに共通にする（cv=0.5、seed 2570、S はシミュレーションで決める）
    dw = make_demand_weekly(0.5)
    s_site, r_site = sim_need_S(dw, c05["S_site"])
    s_pool, r_pool = sim_need_S(dw, c05["S_pool"], axis_sum=True)
    x = dw[:, WARM:, 0].ravel().astype(float); y = dw[:, WARM:, 1].ravel().astype(float)
    out["weekly_cv0.5"] = {"seed": NO, "S_site": s_site, "S_sep_total": N_SITES * s_site, "S_pool": s_pool,
                           "cut_pct": 100 * (1 - s_pool / (N_SITES * s_site)),
                           "ratio_cut_over_cv0": (100 * (1 - s_pool / (N_SITES * s_site))) / base["cut_pct"],
                           "corr_sim_S01_S02_same_day": float(np.corrcoef(x, y)[0, 1]),
                           "mean": float(dw[:, WARM:].mean()), "rates_site_pct": r_site, "rates_pool_pct": r_pool}
    del dw

    # 書き出し
    with open(RES / "by_cv.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ["cv", "corr_formula", "corr_sim_S01_S02", "S_site", "S_sep_total", "S_pool", "cut_pct", "ratio_sep_pool",
                "rate_site_formula_pct", "rate_pool_formula_pct", "rate_site_sim_pct", "rate_pool_sim_pct", "pool_daily_mean", "pool_daily_sd"]
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in keys])
    with open(DATA / "cut_by_cv_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cv", "corr_formula", "S_site", "S_sep_total", "S_pool", "cut_pct"])
        for r in curve:
            w.writerow([f"{r['cv']:.2f}", f"{r['corr_formula']:.6f}", r["S_site"], r["S_sep_total"], r["S_pool"], f"{r['cut_pct']:.6f}"])
    with open(DATA / "pool_daily_hist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        n = max(len(hist_cv0), len(hist_cv05))
        h0 = np.pad(hist_cv0, (0, n - len(hist_cv0))); h5 = np.pad(hist_cv05, (0, n - len(hist_cv05)))
        w.writerow(["pool_daily_need", "days_cv0", "days_cv0.5"])
        for i in range(n):
            w.writerow([i, int(h0[i]), int(h5[i])])

    # 図1：ばらつきの係数と、まとめて減る割合（式）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot([r["cv"] for r in curve], [r["cut_pct"] for r in curve], "-", color=LIGHT, lw=1.4, marker=".", ms=6, mec=BLUE, mfc=BLUE)
    for cv in CV_MAIN:
        r = by[cv]
        ax.plot(cv, r["cut_pct"], "o", color=ORANGE if cv == 0.5 else BLUE, ms=8)
        ax.annotate(f"{round_half_up(r['cut_pct'], 2):.2f}%\n（相関{round_half_up(r['corr_formula'], 3):.3f}）", (cv, r["cut_pct"]),
                    textcoords="offset points", xytext=(6, 10) if cv == 0.5 else (4, -30), fontsize=8.5)
    ax.text(0.02, 3, "0.05 刻みの点を結んだ線。上下のぎざぎざは S が整数のため", fontsize=8.5, color=GRAY)
    ax.set_ylim(0, 30)
    ax.set_xlim(-0.03, 1.12)
    ax.set_xlabel("日ごとの共通の倍率のばらつきの係数")
    ax.set_ylabel("まとめて減る予備の割合（%）")
    ax.set_title("同じ日に増えるつながりが強いほど、まとめて減る割合は小さい（式）")
    save(fig, f"a{NO}_cut_by_cv.png", SRC)

    # 図2：分けた合計とまとめた S
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(len(CV_MAIN))
    ax.bar(xs - 0.2, [by[c]["S_sep_total"] for c in CV_MAIN], width=0.4, color=GRAY, label="分けて置く合計（16×S）")
    ax.bar(xs + 0.2, [by[c]["S_pool"] for c in CV_MAIN], width=0.4, color=BLUE, label="1か所にまとめた S")
    for i, c in enumerate(CV_MAIN):
        ax.text(i - 0.2, by[c]["S_sep_total"] + 5, f"{by[c]['S_sep_total']}", ha="center", fontsize=9)
        ax.text(i + 0.2, by[c]["S_pool"] + 5, f"{by[c]['S_pool']}", ha="center", fontsize=9)
    ax.set_xticks(xs, [f"係数{c}\n（相関{round_half_up(corr_formula(c), 3):.3f}）" for c in CV_MAIN])
    ax.set_ylabel("予備（個）")
    ax.set_ylim(0, 420)
    ax.set_title("足りない日2% に要る予備（式）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_totals_by_cv.png", SRC)

    # 図3：16拠点の1日の要る数の合計の分布
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    tot = DAYS * YEARS
    k = np.arange(len(h0))
    ax.step(k, 100 * h0 / tot, where="mid", color=BLUE, label="つながりなし")
    ax.step(k, 100 * h5 / tot, where="mid", color=ORANGE, label="日ごとの共通の倍率（係数0.5）")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, None)
    ax.set_xlabel("16拠点の1日の要る数の合計（個）")
    ax.set_ylabel("日の割合（%）")
    ax.set_title("平均は同じ16個でも、つながりがあると合計の振れが広がる")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_pool_daily_hist.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps({"field_ok": out["field_check"]["all_equal"], "main": out["main"], "weekly": out["weekly_cv0.5"],
                      "simS": {k: v for k, v in out["sim_need_S_cv0.5"].items() if k.startswith("S_")}}, ensure_ascii=False))
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
