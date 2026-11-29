import numpy as np

CARS = [chr(ord("A") + i) for i in range(20)]
N_CITY = 12
DAYS = 250
TANK = 45.0
START_L = 0.05
FILL_SD = 0.6


def make_fleet(rng, eff_lo=9.0, eff_hi=15.0, eff_city=None, eff_sub=None,
               start_l=START_L, city_starts=(10, 20), sub_starts=(2, 4),
               load_range=None, load_sd=60.0, load_pct=2.0):
    """架空の会社の車20台の1年（250日）の記録。
    返す：cars（車ごとの置いた値）と recs（給油の記録の list。車ごとに dict）"""
    eff = rng.uniform(eff_lo, eff_hi, 20)
    if eff_city is not None:
        eff[:N_CITY] = rng.uniform(*eff_city, N_CITY)
    if eff_sub is not None:
        eff[N_CITY:] = rng.uniform(*eff_sub, 20 - N_CITY)
    if load_range is not None:
        mload = rng.uniform(*load_range, 20)
    else:
        mload = np.zeros(20)
    odo0 = rng.integers(5000, 60000, 20)
    cars, recs = [], []
    for c in range(20):
        city = c < N_CITY
        if city:
            km = rng.uniform(40, 80, DAYS)
            st = rng.integers(city_starts[0], city_starts[1] + 1, DAYS)
        else:
            km = rng.uniform(120, 200, DAYS)
            st = rng.integers(sub_starts[0], sub_starts[1] + 1, DAYS)
        if load_range is not None:
            load = np.clip(rng.normal(mload[c], load_sd, DAYS), 0, 600)
        else:
            load = np.zeros(DAYS)
        eday = eff[c] * (1 - load_pct / 100 * load / 100)
        fuel = km / eday + start_l * st
        cK = np.concatenate([[0.0], np.cumsum(km)])
        cF = np.concatenate([[0.0], np.cumsum(fuel)])
        cS = np.concatenate([[0.0], np.cumsum(st)])
        cT = np.concatenate([[0.0], np.cumsum(load / 1000 * km)])
        cW = np.concatenate([[0.0], np.cumsum(km / eday)])  # 暖まってからの分
        # 記録を始めた日の満タン（その前の分を入れる）
        e_prev = rng.normal(0, FILL_SD)
        before = rng.uniform(9.5, 13.0)
        level_after = TANK + e_prev
        first_amt = level_after - before
        F_at = 0.0
        pos_f = [0.0]; amt = [first_amt]
        while True:
            thr = rng.uniform(9.5, 13.0)
            need = level_after - thr
            if F_at + need > cF[-1]:
                break
            F_at = F_at + need
            e = rng.normal(0, FILL_SD)
            level_after = TANK + e
            amt.append(level_after - thr)
            pos_f.append(F_at)
        pos_f = np.array(pos_f)
        kpos = np.interp(pos_f, cF, cK)
        rec = {
            "car": CARS[c],
            "odo": np.floor(odo0[c] + kpos).astype(int),
            "liters": np.round(np.array(amt), 2),
            "km_true": kpos,
            "fuel_true": pos_f,
            "starts": np.interp(kpos, cK, cS),
            "tonkm": np.interp(kpos, cK, cT),
            "warm": np.interp(kpos, cK, cW),
            "day": np.searchsorted(cK, kpos, side="right") - 1,
        }
        recs.append(rec)
        cars.append({"car": CARS[c], "use": "city" if city else "suburb", "eff": eff[c],
                     "mload": mload[c], "km_year": cK[-1], "fuel_year": cF[-1],
                     "starts_year": cS[-1], "tonkm_year": cT[-1], "n_fill": len(amt)})
    return cars, recs


def fill_eff(r):
    """満タンから満タンまで：距離÷燃料（最初の満タンの量は入れない）"""
    return (r["odo"][-1] - r["odo"][0]) / r["liters"][1:].sum()


# ---------------------------------------------------------------- A1601
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1601
N_REP = 1000
N_ROB = 300
LOAD_RANGE = (50.0, 550.0)   # 車ごとのふだんの荷物（kg）を置く範囲
SRC = "出典：架空の会社の車20台・1年250日の給油と荷物の記録（作成者が置いた燃費・荷物からの乱数、seed 1601）"


def rank_asc(v):
    """燃料が少ないほど良い：小さい順の順位（1始まり）"""
    o = np.argsort(np.asarray(v), kind="stable")
    r = np.empty(len(v), int); r[o] = np.arange(1, len(v) + 1)
    return r


def rank_corr(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def discordant(a, b):
    a = np.asarray(a); b = np.asarray(b)
    i, j = np.triu_indices(len(a), 1)
    return float(np.mean(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) < 0))


def analyze(cars, recs):
    km = np.array([r["odo"][-1] - r["odo"][0] for r in recs], float)
    lit = np.array([r["liters"][1:].sum() for r in recs])
    tkm = np.array([r["tonkm"][-1] - r["tonkm"][0] for r in recs])
    per100 = lit / km * 100           # 100kmあたりの燃料（L）
    per_tkm = lit / tkm               # 1トン・kmあたりの燃料（L）
    eff = np.array([c["eff"] for c in cars])
    load = np.array([c["mload"] for c in cars])
    empty_per100 = 100 / eff          # 置いた本当の燃費（荷物なし・暖まってから）での100kmあたり
    r_km, r_t = rank_asc(per100), rank_asc(per_tkm)
    heavy5 = set(np.argsort(-load)[:5])
    d = np.abs(r_km - r_t)
    out = {
        "discordant_pct": discordant(per100, per_tkm) * 100,
        "n_rank_changed": int((d > 0).sum()), "mean_abs_rank_change": float(d.mean()), "max_abs_rank_change": int(d.max()),
        "top5_same": len(set(np.where(r_km <= 5)[0]) & set(np.where(r_t <= 5)[0])),
        "best_same": int(np.argmin(r_km) == np.argmin(r_t)),
        "heavy5_in_tkm_top5": len(heavy5 & set(np.where(r_t <= 5)[0])),
        "heavy5_in_km_bottom5": len(heavy5 & set(np.where(r_km >= 16)[0])),
        "corr_km_vs_empty": rank_corr(per100, empty_per100), "corr_km_vs_load": rank_corr(per100, load),
        "corr_tkm_vs_empty": rank_corr(per_tkm, empty_per100), "corr_tkm_vs_load": rank_corr(per_tkm, -load),
        "tkm_max_over_min": float(per_tkm.max() / per_tkm.min()), "km_max_over_min": float(per100.max() / per100.min()),
    }
    pc = pd.DataFrame({"car": [c["car"] for c in cars], "use": [c["use"] for c in cars],
                       "true_warm_empty_kmpl": eff, "usual_load_kg": load, "km": km, "liters": lit, "ton_km": tkm,
                       "liters_per_100km": per100, "liters_per_ton_km": per_tkm,
                       "rank_per_100km": r_km, "rank_per_ton_km": r_t, "rank_true_empty": rank_asc(empty_per100)})
    return out, pc


def r2(x):
    return float(round(float(x), 2))


def run(rng, n, **kw):
    return pd.DataFrame([analyze(*make_fleet(rng, load_range=kw.get("load_range", LOAD_RANGE),
                                             load_pct=kw.get("load_pct", 2.0)))[0] for _ in range(n)])


def summ(d):
    return {
        "discordant_pct_mean": r2(d.discordant_pct.mean()), "discordant_pct_p10": r2(d.discordant_pct.quantile(0.1)),
        "discordant_pct_p90": r2(d.discordant_pct.quantile(0.9)),
        "n_rank_changed_mean": r2(d.n_rank_changed.mean()), "mean_abs_rank_change_mean": r2(d.mean_abs_rank_change.mean()),
        "max_abs_rank_change_mean": r2(d.max_abs_rank_change.mean()),
        "top5_same_mean": r2(d.top5_same.mean()), "best_same_pct": r2(d.best_same.mean() * 100),
        "heavy5_in_tkm_top5_mean": r2(d.heavy5_in_tkm_top5.mean()), "heavy5_in_km_bottom5_mean": r2(d.heavy5_in_km_bottom5.mean()),
        "corr_km_vs_empty_mean": r2(d.corr_km_vs_empty.mean()), "corr_km_vs_load_mean": r2(d.corr_km_vs_load.mean()),
        "corr_tkm_vs_empty_mean": r2(d.corr_tkm_vs_empty.mean()), "corr_tkm_vs_load_mean": r2(d.corr_tkm_vs_load.mean()),
        "tkm_max_over_min_mean": r2(d.tkm_max_over_min.mean()), "km_max_over_min_mean": r2(d.km_max_over_min.mean()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars, recs = make_fleet(rng, load_range=LOAD_RANGE)
    first, pc = analyze(cars, recs)
    pc.round(4).to_csv(DATA / "fleet_cars.csv", index=False)
    rows = []
    for r in recs:
        for k in range(len(r["odo"])):
            rows.append({"car": r["car"], "fill_no": k, "day": int(r["day"][k]), "odometer_km": int(r["odo"][k]),
                         "liters": float(r["liters"][k]), "ton_km_since_record_start": round(float(r["tonkm"][k]), 3)})
    pd.DataFrame(rows).to_csv(DATA / "fill_records.csv", index=False)

    base = run(rng, N_REP)
    base.round(4).to_csv(RES / "repeat_base.csv", index=False)
    rob = []
    for lr in [(250.0, 350.0), (150.0, 450.0), (50.0, 550.0)]:
        for lp in [1.0, 2.0, 4.0]:
            rob.append({"load_lo_kg": lr[0], "load_hi_kg": lr[1], "load_pct_per100kg": lp,
                        **summ(run(rng, N_ROB, load_range=lr, load_pct=lp))})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)
    out = {"seed": SEED, "n_repeat": N_REP, "n_robust_each": N_ROB, "load_range_kg": LOAD_RANGE,
           "first_fleet": {k: (r2(v) if isinstance(v, float) else v) for k, v in first.items()},
           "first_fleet_load_kg_min_max": [r2(pc.usual_load_kg.min()), r2(pc.usual_load_kg.max())],
           "first_fleet_n_fill_city_min_max": [int(min(c["n_fill"] for c in cars[:12])), int(max(c["n_fill"] for c in cars[:12]))],
           "first_fleet_n_fill_suburb_min_max": [int(min(c["n_fill"] for c in cars[12:])), int(max(c["n_fill"] for c in cars[12:]))],
           "base_repeat": summ(base)}
    json.dump(out, open(RES / "a1601_main.json", "w"), ensure_ascii=False, indent=1)
    figures(pc, rob, first)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(rob.T.to_string())
    print(pc.round(3).to_string())
    print("sec", round(time.time() - t0, 1))


def figures(pc, rob, first):
    # 図1：ふだんの荷物と、2つの割り方（最初の20台）
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, col, ylab, ttl in [(axes[0], "liters_per_100km", "100kmあたりの燃料（L）", "距離で割る：荷物との結びつきは弱い"),
                               (axes[1], "liters_per_ton_km", "1トン・kmあたりの燃料（L）", "荷物の重さ×距離で割る：荷物の多い車ほど良く出る")]:
        for u, c, lab in [("city", ORANGE, "街中の配送（A〜L）"), ("suburb", BLUE, "郊外の便（M〜T）")]:
            s = pc[pc.use == u]
            ax.scatter(s.usual_load_kg, s[col], color=c, s=30, label=lab)
        ax.set_xlim(0, 600); ax.set_ylim(0, None)
        ax.set_xlabel("その車のふだんの荷物（kg）"); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=11.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("同じ記録でも、何で割るかで良く見える車が入れかわる（最初の20台、縦軸は下ほど良い）", fontsize=12.5, y=1.02)
    save(fig, "a1601_load_scatter.png", SRC + "。荷物100kgあたり燃費−2%", y=-0.03)

    # 図2：順位の入れかわり
    fig, ax = plt.subplots(figsize=(5.8, 6.4))
    for _, r in pc.iterrows():
        col = ORANGE if r.use == "city" else BLUE
        ax.plot([0, 1], [r.rank_per_100km, r.rank_per_ton_km], color=col, lw=1.4)
        ax.text(-0.04, r.rank_per_100km, f"{r.car}（{r.usual_load_kg:.0f}kg）", ha="right", va="center", fontsize=8)
        ax.text(1.04, r.rank_per_ton_km, f"{r.car}（{r.usual_load_kg:.0f}kg）", ha="left", va="center", fontsize=8)
    ax.set_ylim(20.8, 0.2); ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["100kmあたりの\n燃料の順", "1トン・kmあたりの\n燃料の順"])
    ax.set_yticks([1, 5, 10, 15, 20]); ax.set_ylabel("良い順（燃料が少ない1位が上）")
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"割り方を変えると、20台のうち{first['n_rank_changed']}台の順位が動いた（最初の20台）", fontsize=11.5)
    save(fig, "a1601_rank_bump.png", SRC + "。（ ）はふだんの荷物。橙＝街中、青＝郊外", y=-0.01)

    # 図3：190組のうち上下が逆になった組の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labs = ["250〜350kg", "150〜450kg", "50〜550kg（基本）"]
    x = np.arange(3); w = 0.26
    for k, (lp, col) in enumerate([(1.0, LIGHT), (2.0, BLUE), (4.0, ORANGE)]):
        s = rob[rob.load_pct_per100kg == lp]
        ax.bar(x + (k - 1) * w, s.discordant_pct_mean, w, color=col, label=f"荷物100kgあたり燃費−{lp:.0f}%" + ("（共通の場）" if lp == 2 else ""))
        for xi, v in zip(x, s.discordant_pct_mean):
            ax.text(xi + (k - 1) * w, v + 0.8, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_xlabel("車ごとのふだんの荷物を置いた範囲"); ax.set_ylabel("上下が逆になった組の割合（%）")
    ax.set_ylim(0, 100)
    ax.set_title("車ごとの荷物の違いが大きいほど、2つの順の食い違いが増える")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1601_discordant_by_setting.png", SRC + "。20台の190組のうち。各300回の平均", y=-0.04)


if __name__ == "__main__":
    main()
