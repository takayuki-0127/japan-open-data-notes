"""1604 郊外の便の8台で、燃費の良い車を長い便に回すと、8台の距離の合計÷燃料の合計はどれだけ良くなり、車ごとの燃費の平均は動くのか
企画67の共通の場：郊外の便8台（M〜T、1日120〜200km、1日2〜4回走り出す）。1年250日。本当の燃費（暖まってから走るときの
1Lあたりの距離）は車ごとに9〜15km/L。走り出すたびに暖まるまでの分0.05L。給油は残りがおよそ4分の1になったら満タン（タンク45L）。
満タンで止まる量の誤差は1回ごとに標準偏差0.6L。給油の量は0.01L単位、距離はメーターの1km単位で記録する。seed 1604
この場面で置いたこと（作成者が置いた）：
- 郊外の便は8本。1日の距離の真ん中を120〜200kmの等間隔（120, 131.4, …, 200km）で置き、日ごとにその0.95〜1.05倍（120〜200kmに収める）
- 便ごとの1日の走り出しの回数を2〜4回のどれかに置く（1年同じ）。1台は1年同じ便を受け持つ
- 「およそ4分の1」：給油するときの残りを、1回ごとに9〜13.5Lの一様の乱数で決める。記録の初日の朝に満タンにする
- 車ごとの燃費は、初日の給油を除いた給油の合計で、初日の給油から最後の給油までのメーターの距離を割る（記録から出す値）
回し方：①燃費の良い車ほど長い便、②燃費の悪い車ほど長い便、③でたらめ（8台の並べ方40,320通りすべて、式で数える）
"""
import json, time, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1604
DAYS = 250
TANK = 45.0
FILL_SD = 0.6
WARM = 0.05
REPS = 1000
TRIG = (9.0, 13.5)
SRC = "出典：架空の会社の郊外の便8台の1年（作成者が置いた燃費・便の距離・給油の決まりからの乱数、seed 1604）"
CARS = [chr(ord("M") + i) for i in range(8)]


def r(v, k=3):
    return round(float(v), k)


def records(rng, E, D, N):
    """D・N は (回数, 日数)。給油の記録から車の燃費（初日の給油を除く）を出す"""
    reps, days = D.shape
    U = D / E + WARM * N
    L = TANK + rng.normal(0, FILL_SD, reps)
    first = L - rng.uniform(*TRIG, reps)
    tot = np.zeros(reps)
    last_odo = np.zeros(reps)
    cum = np.zeros(reps)
    nxt = rng.uniform(*TRIG, reps)
    for d in range(days):
        u, dk = U[:, d], D[:, d]
        hit = L - u <= nxt
        frac = np.clip(np.where(hit, (L - nxt) / u, 1.0), 0, 1)
        full = TANK + rng.normal(0, FILL_SD, reps)
        tot = tot + np.where(hit, np.round(full - nxt, 2), 0.0)
        last_odo = np.where(hit, np.floor(cum + dk * frac), last_odo)
        L = np.where(hit, full - u * (1 - frac), L - u)
        nxt = np.where(hit, rng.uniform(*TRIG, reps), nxt)
        cum = cum + dk
    return last_odo / tot, D.sum(1), U.sum(1)


def exact(E, route_km, route_n, perm):
    """便 j を車 perm[j] が受け持つときの1年の本当の値（日ごとの振れの平均＝便の真ん中の距離で数える）"""
    e = E[np.array(perm)]
    fuel = DAYS * (route_km / e + WARM * route_n)
    km = DAYS * route_km
    per = km / fuel
    return {"pooled": km.sum() / fuel.sum(), "mean_of_cars": per.mean(), "fuel": fuel.sum(), "per": per}


def scenario(E, route_km, route_n, rng, reps=REPS, label=""):
    order = np.argsort(route_km)               # 短い便から
    good = np.argsort(E)                       # 燃費の悪い車から
    perm_best = np.empty(8, int); perm_best[order] = good          # 長い便ほど燃費の良い車
    perm_worst = np.empty(8, int); perm_worst[order] = good[::-1]  # 長い便ほど燃費の悪い車
    allp = [exact(E, route_km, route_n, p) for p in itertools.permutations(range(8))]
    pooled = np.array([a["pooled"] for a in allp]); mcar = np.array([a["mean_of_cars"] for a in allp]); fuel = np.array([a["fuel"] for a in allp])
    out = {"label": label, "exact": {}}
    for nm, p in (("best_to_long", perm_best), ("worst_to_long", perm_worst)):
        x = exact(E, route_km, route_n, p)
        out["exact"][nm] = {"pooled_kmpl": r(x["pooled"], 4), "mean_of_cars_kmpl": r(x["mean_of_cars"], 4), "year_fuel_l": r(x["fuel"], 1),
                            "perm": "".join(CARS[i] for i in p)}
    out["exact"]["random_all_perms"] = {"pooled_kmpl_mean": r(pooled.mean(), 4), "pooled_kmpl_min": r(pooled.min(), 4), "pooled_kmpl_max": r(pooled.max(), 4),
                                        "pooled_kmpl_p10": r(np.percentile(pooled, 10), 4), "pooled_kmpl_p90": r(np.percentile(pooled, 90), 4),
                                        "mean_of_cars_kmpl_mean": r(mcar.mean(), 4), "mean_of_cars_kmpl_min": r(mcar.min(), 4), "mean_of_cars_kmpl_max": r(mcar.max(), 4),
                                        "year_fuel_l_mean": r(fuel.mean(), 1), "n_perms": len(allp)}
    ex = out["exact"]
    ex["best_vs_random_pooled_pct"] = r((ex["best_to_long"]["pooled_kmpl"] / ex["random_all_perms"]["pooled_kmpl_mean"] - 1) * 100, 3)
    ex["best_vs_worst_pooled_pct"] = r((ex["best_to_long"]["pooled_kmpl"] / ex["worst_to_long"]["pooled_kmpl"] - 1) * 100, 3)
    ex["best_vs_worst_mean_of_cars_pct"] = r((ex["best_to_long"]["mean_of_cars_kmpl"] / ex["worst_to_long"]["mean_of_cars_kmpl"] - 1) * 100, 3)
    ex["best_vs_worst_fuel_l"] = r(ex["best_to_long"]["year_fuel_l"] - ex["worst_to_long"]["year_fuel_l"], 1)
    ex["best_vs_worst_fuel_pct"] = r((ex["best_to_long"]["year_fuel_l"] / ex["worst_to_long"]["year_fuel_l"] - 1) * 100, 3)
    ex["best_vs_random_fuel_l"] = r(ex["best_to_long"]["year_fuel_l"] - ex["random_all_perms"]["year_fuel_l_mean"], 1)
    return out, perm_best, perm_worst


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    E = np.round(rng.uniform(9, 15, 8), 2)
    route_km = np.round(np.linspace(120, 200, 8), 1)
    route_n = rng.integers(2, 5, 8)
    pd.DataFrame({"car": CARS, "true_kmpl": E}).to_csv(DATA / "cars.csv", index=False)
    pd.DataFrame({"route": [f"便{i+1}" for i in range(8)], "km_per_day_mid": route_km, "starts_per_day": route_n}).to_csv(DATA / "routes.csv", index=False)

    base, perm_best, perm_worst = scenario(E, route_km, route_n, rng, label="基本")
    # 給油の記録から（1年を1,000回作り直す）
    rec_rows = []
    rec = {}
    for nm, perm in (("best_to_long", perm_best), ("worst_to_long", perm_worst), ("random", None)):
        per_car = np.zeros((REPS, 8)); km = np.zeros((REPS, 8)); fu = np.zeros((REPS, 8))
        g = np.random.default_rng(SEED + 10)
        perms = np.array([g.permutation(8) for _ in range(REPS)]) if perm is None else np.tile(perm, (REPS, 1))
        for j in range(8):                       # 便 j
            D = np.clip(route_km[j] * g.uniform(0.95, 1.05, (REPS, DAYS)), 120, 200)
            N = np.full((REPS, DAYS), route_n[j])
            e = E[perms[:, j]]
            k, dsum, usum = records(g, e[:, None], D, N)
            per_car[:, j] = k; km[:, j] = dsum; fu[:, j] = usum
        pooled_true = km.sum(1) / fu.sum(1)
        rec[nm] = {"mean_of_cars_records_kmpl_mean": r(per_car.mean(1).mean(), 4),
                   "mean_of_cars_records_kmpl_p10": r(np.percentile(per_car.mean(1), 10), 4),
                   "mean_of_cars_records_kmpl_p90": r(np.percentile(per_car.mean(1), 90), 4),
                   "pooled_true_kmpl_mean": r(pooled_true.mean(), 4),
                   "pooled_true_kmpl_p10": r(np.percentile(pooled_true, 10), 4), "pooled_true_kmpl_p90": r(np.percentile(pooled_true, 90), 4),
                   "year_fuel_true_l_mean": r(fu.sum(1).mean(), 1)}
        # 車ごとの記録の燃費（回し方①②：車ごとの平均）
        if perm is not None:
            for j in range(8):
                c = perm[j]
                rec_rows.append({"assign": nm, "route": f"便{j+1}", "route_km_mid": route_km[j], "starts": int(route_n[j]), "car": CARS[c],
                                 "true_kmpl_warm": E[c], "records_kmpl_mean": r(per_car[:, j].mean(), 3),
                                 "exact_year_kmpl": r(route_km[j] / (route_km[j] / E[c] + WARM * route_n[j]), 3)})
    base["records"] = rec
    pd.DataFrame(rec_rows).to_csv(RES / "by_car_assign.csv", index=False)

    # 確かめ（式で数える）
    checks = [base]
    for lab, rk, rn, ee in [("便の距離を150〜170kmに狭める", np.round(np.linspace(150, 170, 8), 1), route_n, E),
                            ("便の距離を80〜240kmに広げる（共通の場の120〜200kmの外）", np.round(np.linspace(80, 240, 8), 1), route_n, E),
                            ("燃費を11〜13km/Lに狭める", route_km, route_n, np.round(np.linspace(11, 13, 8)[np.argsort(np.argsort(E))], 2)),
                            ("走り出しをどの便も1日3回", route_km, np.full(8, 3), E)]:
        o, _, _ = scenario(ee, rk, rn, rng, label=lab)
        checks.append(o)
    rows = []
    for o in checks:
        ex = o["exact"]
        rows.append({"setting": o["label"], "best_pooled": ex["best_to_long"]["pooled_kmpl"], "random_pooled_mean": ex["random_all_perms"]["pooled_kmpl_mean"],
                     "worst_pooled": ex["worst_to_long"]["pooled_kmpl"], "best_vs_random_pooled_pct": ex["best_vs_random_pooled_pct"],
                     "best_vs_worst_pooled_pct": ex["best_vs_worst_pooled_pct"],
                     "best_mean_of_cars": ex["best_to_long"]["mean_of_cars_kmpl"], "worst_mean_of_cars": ex["worst_to_long"]["mean_of_cars_kmpl"],
                     "mean_of_cars_min_all_perms": ex["random_all_perms"]["mean_of_cars_kmpl_min"], "mean_of_cars_max_all_perms": ex["random_all_perms"]["mean_of_cars_kmpl_max"],
                     "best_vs_worst_mean_of_cars_pct": ex["best_vs_worst_mean_of_cars_pct"], "best_vs_worst_fuel_pct": ex["best_vs_worst_fuel_pct"]})
    pd.DataFrame(rows).to_csv(RES / "checks.csv", index=False)
    out = {"cars_true_kmpl": dict(zip(CARS, E.tolist())), "routes_km_mid": route_km.tolist(), "routes_starts": route_n.tolist(),
           "base": base, "checks": [c for c in checks[1:]], "reps_records": REPS}
    with open(RES / "a1604_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：回し方ごとの2つの燃費（式どおり）
    ex = base["exact"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labs = ["①燃費の良い車ほど\n長い便", "③でたらめ\n（40,320通りの平均）", "②燃費の悪い車ほど\n長い便"]
    pooled = [ex["best_to_long"]["pooled_kmpl"], ex["random_all_perms"]["pooled_kmpl_mean"], ex["worst_to_long"]["pooled_kmpl"]]
    mcar = [ex["best_to_long"]["mean_of_cars_kmpl"], ex["random_all_perms"]["mean_of_cars_kmpl_mean"], ex["worst_to_long"]["mean_of_cars_kmpl"]]
    x = np.arange(3); w = 0.38
    ax.bar(x - w / 2, pooled, w, color=BLUE, label="8台の距離の合計÷燃料の合計")
    ax.bar(x + w / 2, mcar, w, color=ORANGE, label="車ごとの燃費の平均")
    for i in range(3):
        ax.text(x[i] - w / 2, pooled[i] + 0.15, f"{pooled[i]:.3f}", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, mcar[i] + 0.15, f"{mcar[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, max(pooled + mcar) * 1.22)
    ax.set_ylabel("1年の燃費（km/L、本当の値）")
    ax.set_title("便への回し方で、合計の燃費は動き、車ごとの平均はほぼ動かない（式どおり）")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a1604_two_measures.png", SRC)

    # 図2：40,320通りの合計の燃費の散らばり
    allp = [exact(E, route_km, route_n, p) for p in itertools.permutations(range(8))]
    pooled_all = np.array([a["pooled"] for a in allp]); mcar_all = np.array([a["mean_of_cars"] for a in allp])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(pooled_all, mcar_all, s=2, color=LIGHT, alpha=0.5)
    ax.scatter([], [], s=12, color=LIGHT, label="8台の並べ方40,320通り")
    ax.scatter([ex["best_to_long"]["pooled_kmpl"]], [ex["best_to_long"]["mean_of_cars_kmpl"]], color=BLUE, s=50, zorder=5, label="①燃費の良い車ほど長い便")
    ax.scatter([ex["worst_to_long"]["pooled_kmpl"]], [ex["worst_to_long"]["mean_of_cars_kmpl"]], color=ORANGE, s=50, zorder=5, label="②燃費の悪い車ほど長い便")
    ax.set_xlabel("8台の距離の合計÷燃料の合計（km/L）")
    ax.set_ylabel("車ごとの燃費の平均（km/L）")
    lo = min(pooled_all.min(), mcar_all.min()) - 0.1; hi = max(pooled_all.max(), mcar_all.max()) + 0.1
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title("8台の並べ方40,320通り：合計で割る燃費（横）は動き、車ごとの平均（縦）はほぼ動かない", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1604_all_perms.png", SRC)

    # 図3：便ごとの車と、車ごとの記録の燃費（①と②）
    bc = pd.DataFrame(rec_rows)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    for ax, nm, ttl, col in ((axs[0], "best_to_long", "①燃費の良い車ほど長い便", BLUE), (axs[1], "worst_to_long", "②燃費の悪い車ほど長い便", ORANGE)):
        g = bc[bc["assign"] == nm]
        ax.bar(np.arange(8), g.records_kmpl_mean, color=col)
        for i, (c, v) in enumerate(zip(g.car, g.records_kmpl_mean)):
            ax.text(i, v + 0.2, c, ha="center", fontsize=9)
        ax.set_xticks(np.arange(8), [f"{k:.0f}" for k in g.route_km_mid], fontsize=8.5)
        ax.set_xlabel("便の1日の距離（km、短い順）")
        ax.set_title(ttl, fontsize=11)
    axs[0].set_ylabel("車ごとの記録の燃費（km/L、1,000回の平均）")
    axs[0].set_ylim(0, bc.records_kmpl_mean.max() * 1.15)
    fig.suptitle("車の燃費は、どの便を受け持ってもほぼ同じ（上の字は車の記号）", fontsize=12)
    save(fig, "a1604_by_car.png", SRC)
    print(json.dumps(base, ensure_ascii=False, indent=1))
    print(pd.DataFrame(rows).to_string()); print(bc.to_string())


if __name__ == "__main__":
    main()
