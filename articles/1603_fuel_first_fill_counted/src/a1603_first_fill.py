"""1603 記録を始めた日の満タンの給油の量まで1年の燃料に足すと、走る距離の少ない車ほど燃費はどれだけ悪く出るのか
企画67の共通の場：架空の会社の車20台（A〜T）。街中の配送12台（A〜L、1日40〜80km、1日10〜20回走り出す）、
郊外の便8台（M〜T、1日120〜200km、1日2〜4回走り出す）。1年250日。本当の燃費（暖まってから走るときの1Lあたりの距離）は
車ごとに9〜15km/L。走り出すたびに暖まるまでの分0.05L。給油は残りがおよそ4分の1になったら満タン（タンク45L）。
満タンで止まる量の誤差は1回ごとに標準偏差0.6L。給油の量は0.01L単位、距離はメーターの1km単位で記録する。seed 1603
置き方の細かいところ（作成者が置いた）：
- 車ごとの1日の距離の真ん中を、街中40〜80km・郊外120〜200kmの一様の乱数で置き、日ごとにその0.85〜1.15倍（使い方の範囲に収める）
- 「およそ4分の1」：給油するときの残りを、1回ごとに9〜13.5Lの一様の乱数で決める。走っている途中でその残りになったら、その場で満タンにする
- 記録の初日の朝に満タンにする。その前の残りは、ふだんの給油と同じ「およそ4分の1」（基本）。確かめで、残りを4分の1〜満タンの一様にもする
- 1日の燃料は距離÷本当の燃費＋0.05L×走り出した回数。1日の中では距離と燃料は同じ割合で減る
数え方：①正しい：初日の給油を除いた給油の合計で、初日の給油から最後の給油までのメーターの距離を割る（n回の給油で n−1 区間）
       ②初日の給油も足す：初日の給油を含む給油の合計で、同じ距離を割る
       ③初日の給油も足し、1年の距離で割る：初日の給油を含む給油の合計で、初日の朝から1年の終わりまでのメーターの距離を割る
本当の値：1年の本当の距離÷1年の本当の燃料。1年を作り直して2,000回
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1603
DAYS = 250
TANK = 45.0
FILL_SD = 0.6
WARM = 0.05
REPS = 2000
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費・距離・給油の決まりからの乱数、seed 1603）"
CARS = [chr(ord("A") + i) for i in range(20)]


def r(v, k=3):
    return round(float(v), k)


def make_cars(rng):
    E = np.round(rng.uniform(9, 15, 20), 2)
    use = np.array(["街中"] * 12 + ["郊外"] * 8)
    mean_km = np.r_[rng.uniform(40, 80, 12), rng.uniform(120, 200, 8)]
    return pd.DataFrame({"car": CARS, "use": use, "true_kmpl": E, "mean_km_per_day": np.round(mean_km, 1)})


def sim_car(rng, E, mean_km, urban, reps, days=DAYS, trig=(9.0, 13.5), start="quarter", keep_log=False):
    lo, hi = (40, 80) if urban else (120, 200)
    D = np.clip(mean_km * rng.uniform(0.85, 1.15, (reps, days)), lo, hi)
    N = rng.integers(10, 21, (reps, days)) if urban else rng.integers(2, 5, (reps, days))
    U = D / E + WARM * N
    maxf = int(U.sum(1).max() / (TANK - trig[1] - 2)) + 5
    amt = np.zeros((reps, maxf))
    odo = np.zeros((reps, maxf))
    cnt = np.zeros(reps, dtype=int)
    idx = np.arange(reps)
    # 初日の朝の満タン
    L0 = rng.uniform(*trig, reps) if start == "quarter" else rng.uniform(TANK / 4, TANK, reps)
    lvl_full = TANK + rng.normal(0, FILL_SD, reps)
    amt[:, 0] = lvl_full - L0
    odo[:, 0] = 0.0
    cnt[:] = 1
    L = lvl_full.copy()
    cum = np.zeros(reps)
    nxt = rng.uniform(*trig, reps)
    log = []
    for d in range(days):
        u, dk = U[:, d], D[:, d]
        hit = L - u <= nxt
        frac = np.where(hit, (L - nxt) / u, 1.0)
        frac = np.clip(frac, 0, 1)
        # 給油する車：残りが nxt になった所で満タン
        new_full = TANK + rng.normal(0, FILL_SD, reps)
        a = new_full - nxt
        h = np.where(hit)[0]
        amt[h, cnt[h]] = a[h]
        odo[h, cnt[h]] = cum[h] + dk[h] * frac[h]
        cnt[h] += 1
        L = np.where(hit, new_full - u * (1 - frac), L - u)
        nxt = np.where(hit, rng.uniform(*trig, reps), nxt)
        cum = cum + dk
    amt_rec = np.round(amt, 2)
    odo_rec = np.floor(odo)
    end_odo = np.floor(cum)
    last = odo_rec[idx, cnt - 1]
    mask = np.arange(maxf)[None, :] < cnt[:, None]
    tot_all = (amt_rec * mask).sum(1)
    tot_excl = tot_all - amt_rec[:, 0]
    true_kmpl = D.sum(1) / U.sum(1)
    res = {"n_fills": cnt, "true": true_kmpl, "correct": last / tot_excl, "with_first": last / tot_all,
           "with_first_year_km": end_odo / tot_all, "first_fill_l": amt_rec[:, 0], "year_km": D.sum(1), "year_l": U.sum(1)}
    if keep_log:
        res["log"] = (amt_rec[0, :cnt[0]], odo_rec[0, :cnt[0]], end_odo[0])
    return res


def run_all(cars, rng, **kw):
    rows = []
    logs = {}
    for _, c in cars.iterrows():
        s = sim_car(rng, c.true_kmpl, c.mean_km_per_day, c.use == "街中", REPS, keep_log=True, **kw)
        logs[c.car] = s.pop("log")
        e = {k: (s[k] / s["true"] - 1) * 100 for k in ("correct", "with_first", "with_first_year_km")}
        n = s["n_fills"]
        rows.append({"car": c.car, "use": c.use, "true_kmpl_warm": c.true_kmpl, "year_km_mean": r(s["year_km"].mean(), 0),
                     "true_year_kmpl_mean": r(s["true"].mean(), 3), "fills_mean": r(n.mean(), 2), "fills_min": int(n.min()), "fills_max": int(n.max()),
                     "first_fill_l_mean": r(s["first_fill_l"].mean(), 2),
                     "err_correct_pct_mean": r(e["correct"].mean(), 3), "err_correct_pct_p10": r(np.percentile(e["correct"], 10), 3),
                     "err_correct_pct_p90": r(np.percentile(e["correct"], 90), 3),
                     "err_with_first_pct_mean": r(e["with_first"].mean(), 3), "err_with_first_pct_p10": r(np.percentile(e["with_first"], 10), 3),
                     "err_with_first_pct_p90": r(np.percentile(e["with_first"], 90), 3),
                     "err_with_first_year_km_pct_mean": r(e["with_first_year_km"].mean(), 3),
                     "err_with_first_year_km_pct_p10": r(np.percentile(e["with_first_year_km"], 10), 3),
                     "err_with_first_year_km_pct_p90": r(np.percentile(e["with_first_year_km"], 90), 3),
                     "formula_minus_1_over_n_pct": r((-1 / n).mean() * 100, 3)})
    return pd.DataFrame(rows), logs


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars = make_cars(rng)
    cars.to_csv(DATA / "cars.csv", index=False)
    base, logs = run_all(cars, rng)
    base.to_csv(RES / "by_car.csv", index=False)
    # 1回分の給油の記録（車ごとの1年目）
    lrows = []
    for car, (a, o, e) in logs.items():
        for k in range(len(a)):
            lrows.append({"car": car, "fill_no": k + 1, "odometer_km": int(o[k]), "fuel_l": round(float(a[k]), 2)})
        lrows.append({"car": car, "fill_no": "year_end", "odometer_km": int(e), "fuel_l": ""})
    pd.DataFrame(lrows).to_csv(DATA / "fill_log_first_year.csv", index=False)

    out = {"base_by_car": base.to_dict(orient="records")}
    lowest = base.sort_values("year_km_mean").iloc[0]
    highest = base.sort_values("year_km_mean").iloc[-1]
    out["headline"] = {"lowest_km_car": lowest.car, "lowest_km": lowest.year_km_mean, "lowest_fills": lowest.fills_mean,
                       "lowest_err_with_first": lowest.err_with_first_pct_mean, "lowest_formula": lowest.formula_minus_1_over_n_pct,
                       "highest_km_car": highest.car, "highest_km": highest.year_km_mean, "highest_fills": highest.fills_mean,
                       "highest_err_with_first": highest.err_with_first_pct_mean, "highest_formula": highest.formula_minus_1_over_n_pct}
    for u in ("街中", "郊外"):
        g = base[base.use == u]
        out["headline"][u] = {"fills_mean_min": r(g.fills_mean.min(), 2), "fills_mean_max": r(g.fills_mean.max(), 2),
                              "err_with_first_min": r(g.err_with_first_pct_mean.min(), 3), "err_with_first_max": r(g.err_with_first_pct_mean.max(), 3),
                              "err_correct_min": r(g.err_correct_pct_mean.min(), 3), "err_correct_max": r(g.err_correct_pct_mean.max(), 3),
                              "err_year_km_min": r(g.err_with_first_year_km_pct_mean.min(), 3), "err_year_km_max": r(g.err_with_first_year_km_pct_mean.max(), 3)}
    out["headline"]["corr_err_vs_formula"] = r(np.corrcoef(base.err_with_first_pct_mean, base.formula_minus_1_over_n_pct)[0, 1], 4)
    out["headline"]["max_abs_gap_err_vs_formula"] = r((base.err_with_first_pct_mean - base.formula_minus_1_over_n_pct).abs().max(), 3)

    checks = []
    for key, lab, kw in [("base", "基本", {}), ("half_year", "記録を125日（半年）", {"days": 125}),
                         ("start_random", "初日の前の残りを4分の1〜満タンの一様", {"start": "random"}),
                         ("trig_half", "残りがおよそ半分（20〜25L）で満タン", {"trig": (20.0, 25.0)})]:
        g, _ = run_all(cars, np.random.default_rng(SEED + 1), **kw) if key != "half_year" else run_all_days(cars, np.random.default_rng(SEED + 1), 125)
        for u in ("街中", "郊外"):
            gg = g[g.use == u]
            checks.append({"key": key, "setting": lab, "use": u, "fills_mean_min": r(gg.fills_mean.min(), 2), "fills_mean_max": r(gg.fills_mean.max(), 2),
                           "first_fill_l_mean": r(gg.first_fill_l_mean.mean(), 2),
                           "err_correct_min": r(gg.err_correct_pct_mean.min(), 3), "err_correct_max": r(gg.err_correct_pct_mean.max(), 3),
                           "err_with_first_min": r(gg.err_with_first_pct_mean.min(), 3), "err_with_first_max": r(gg.err_with_first_pct_mean.max(), 3),
                           "err_year_km_min": r(gg.err_with_first_year_km_pct_mean.min(), 3), "err_year_km_max": r(gg.err_with_first_year_km_pct_mean.max(), 3)})
    pd.DataFrame(checks).to_csv(RES / "checks.csv", index=False)
    out["checks"] = checks
    out["reps"] = REPS
    with open(RES / "a1603_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：1台の1年の給油の記録（区間の数）
    car = lowest.car
    a, o, e = logs[car]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(o, a, width=max(o) / len(o) * 0.6, color=LIGHT, align="edge")
    ax.bar(o[:1], a[:1], width=max(o) / len(o) * 0.6, color=ORANGE, align="edge", label=f"初日の満タン {a[0]:.2f}L（記録を始める前に走った分）")
    ax.axvline(o[-1], color=INK, lw=1, ls="--")
    ax.text(o[-1], max(a) * 1.08, f" 最後の給油 {int(o[-1]):,}km", fontsize=8.5, va="bottom")
    ax.set_ylim(0, max(a) * 1.25)
    ax.set_xlabel("メーターの距離（記録を始めてから、km）")
    ax.set_ylabel("給油の量（L）")
    ax.set_title(f"車{car}の1年目の給油：{len(a)}回の給油で、燃費を出せる区間は{len(a)-1}区間")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1603_fill_log.png", SRC)

    # 図2：給油の回数と、初日の給油を足したときのずれ
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    nn = np.linspace(base.fills_mean.min() * 0.95, base.fills_mean.max() * 1.03, 200)
    ax.plot(nn, -100 / nn, color=GRAY, lw=1, ls="--", label="−1÷給油の回数（式）")
    for u, col in (("街中", ORANGE), ("郊外", BLUE)):
        g = base[base.use == u]
        ax.scatter(g.fills_mean, g.err_with_first_pct_mean, color=col, s=36, label=f"{u}：②初日の給油も足す", zorder=3)
        ax.scatter(g.fills_mean, g.err_correct_pct_mean, color=col, s=36, marker="x", label=f"{u}：①初日の給油を除く", zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("1年の給油の回数（2,000回の平均）")
    ax.set_ylabel("本当の燃費からのずれ（%、平均）")
    ax.set_title("給油の回数の少ない車ほど、初日の給油を足した燃費は悪く出た")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, "a1603_err_vs_fills.png", SRC)

    # 図3：数え方③（1年の距離で割る）との比べ。距離の少ない順に20台
    bb = base.sort_values("year_km_mean")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(bb))
    w = 0.27
    ax.bar(x - w, bb.err_correct_pct_mean, w, color=GREEN, label="①初日の給油を除く（どの車もほぼ0）")
    ax.bar(x, bb.err_with_first_pct_mean, w, color=ORANGE, label="②初日の給油も足す")
    ax.bar(x + w, bb.err_with_first_year_km_pct_mean, w, color=BLUE, label="③初日の給油も足し、1年の距離で割る")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, bb.car)
    ax.set_xlabel("車（1年の距離の少ない順）")
    ax.set_ylabel("本当の燃費からのずれ（%、平均）")
    ax.set_title("3つの数え方の、本当の燃費からのずれ")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, "a1603_three_ways.png", SRC)
    print(base.to_string())
    print(json.dumps(out["headline"], ensure_ascii=False, indent=1))
    print(pd.DataFrame(checks).to_string())


def run_all_days(cars, rng, days):
    rows = []
    for _, c in cars.iterrows():
        s = sim_car(rng, c.true_kmpl, c.mean_km_per_day, c.use == "街中", REPS, days=days)
        e = {k: (s[k] / s["true"] - 1) * 100 for k in ("correct", "with_first", "with_first_year_km")}
        rows.append({"car": c.car, "use": c.use, "fills_mean": s["n_fills"].mean(), "first_fill_l_mean": s["first_fill_l"].mean(),
                     "err_correct_pct_mean": e["correct"].mean(), "err_with_first_pct_mean": e["with_first"].mean(),
                     "err_with_first_year_km_pct_mean": e["with_first_year_km"].mean()})
    return pd.DataFrame(rows), None


if __name__ == "__main__":
    main()
