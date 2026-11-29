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


# ---------------------------------------------------------------- A1600
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1600
N_REP = 1000
N_ROB = 300
SRC = "出典：架空の会社の車20台・1年250日の給油の記録（作成者が置いた燃費・走り出しの燃料からの乱数、seed 1600）"
CITY_DAY = (60.0, 15.0)   # 街中の配送の1日（km・走り出しの回数）の真ん中
SUB_DAY = (160.0, 3.0)    # 郊外の便の1日の真ん中


def intervals(recs):
    """満タンから満タンまでの区間（距離はメーター、走り出しは記録した回数＝整数）"""
    rows = []
    for c, r in enumerate(recs):
        st = np.round(r["starts"]).astype(int)
        for k in range(1, len(r["odo"])):
            rows.append((c, r["odo"][k] - r["odo"][k - 1], r["liters"][k], st[k] - st[k - 1]))
    return np.array(rows, dtype=float)


def analyze(cars, recs, start_l_known):
    iv = intervals(recs)
    car = iv[:, 0].astype(int); km = iv[:, 1]; lit = iv[:, 2]; st = iv[:, 3]
    n = 20
    use_city = np.array([c["use"] == "city" for c in cars])
    eff_true = np.array([c["eff"] for c in cars])
    KM = np.bincount(car, km, n); L = np.bincount(car, lit, n); S = np.bincount(car, st, n)
    eff_fill = KM / L
    # ① 置いた走り出しの燃料（1回あたり）を引く
    eff_known = KM / (L - start_l_known * S)
    # ② 記録から走り出しの燃料を見積もる：燃料＝距離×(車ごとの1kmあたりの燃料)＋走り出しの回数×(共通の1回あたりの燃料)
    X = np.zeros((len(iv), n + 1))
    X[np.arange(len(iv)), car] = km
    X[:, n] = st
    coef = np.linalg.lstsq(X, lit, rcond=None)[0]
    s_hat = coef[n]; eff_est = 1 / coef[:n]

    def gap(v):  # 郊外の便の平均 − 街中の配送の平均（車ごとの値の単純平均）
        return v[~use_city].mean() - v[use_city].mean()

    def std_day(e, s, day):
        return day[0] / (day[0] / e + s * day[1])
    out = {
        "gap_fill": gap(eff_fill), "gap_true_warm": gap(eff_true), "gap_known": gap(eff_known), "gap_est": gap(eff_est),
        "gap_cityday_est": gap(std_day(eff_est, s_hat, CITY_DAY)), "gap_subday_est": gap(std_day(eff_est, s_hat, SUB_DAY)),
        "s_hat": s_hat,
        "use_part": gap(eff_fill) - gap(eff_est), "use_part_share_pct": (gap(eff_fill) - gap(eff_est)) / gap(eff_fill) * 100,
        "city_fill_mean": eff_fill[use_city].mean(), "sub_fill_mean": eff_fill[~use_city].mean(),
        "city_true_mean": eff_true[use_city].mean(), "sub_true_mean": eff_true[~use_city].mean(),
        "city_est_mean": eff_est[use_city].mean(), "sub_est_mean": eff_est[~use_city].mean(),
        "city_start_l_per100": float(np.mean((start_l_known * S / KM * 100)[use_city])),
        "sub_start_l_per100": float(np.mean((start_l_known * S / KM * 100)[~use_city])),
        "est_abs_err_pct_max": float(np.max(np.abs(eff_est / eff_true - 1)) * 100),
        "n_intervals": float(len(iv)),
    }
    per_car = pd.DataFrame({"car": [c["car"] for c in cars], "use": [c["use"] for c in cars],
                            "true_warm_kmpl": eff_true, "km": KM, "liters": L, "starts": S,
                            "fill_kmpl": eff_fill, "minus_known_start_kmpl": eff_known, "est_warm_kmpl": eff_est,
                            "city_day_kmpl": std_day(eff_est, s_hat, CITY_DAY), "suburb_day_kmpl": std_day(eff_est, s_hat, SUB_DAY)})
    return out, per_car


def r2(x):
    return float(round(float(x), 2))


def r4(x):
    return float(round(float(x), 4))


def run(rng, n, **kw):
    sl = kw.get("start_l", START_L)
    res = []
    for _ in range(n):
        cars, recs = make_fleet(rng, **kw)
        res.append(analyze(cars, recs, sl)[0])
    return pd.DataFrame(res)


def summ(d):
    return {
        "gap_fill_mean": r2(d.gap_fill.mean()), "gap_fill_p05": r2(d.gap_fill.quantile(0.05)), "gap_fill_p95": r2(d.gap_fill.quantile(0.95)),
        "gap_est_mean": r2(d.gap_est.mean()), "gap_est_p05": r2(d.gap_est.quantile(0.05)), "gap_est_p95": r2(d.gap_est.quantile(0.95)),
        "gap_true_warm_mean": r2(d.gap_true_warm.mean()),
        "gap_cityday_est_mean": r2(d.gap_cityday_est.mean()), "gap_subday_est_mean": r2(d.gap_subday_est.mean()),
        "city_worse_fill_pct": r2((d.gap_fill > 0).mean() * 100), "city_worse_est_pct": r2((d.gap_est > 0).mean() * 100),
        "city_worse_true_pct": r2((d.gap_true_warm > 0).mean() * 100),
        "use_part_mean": r2((d.gap_fill - d.gap_est).mean()),
        "s_hat_mean": r4(d.s_hat.mean()), "s_hat_p05": r4(d.s_hat.quantile(0.05)), "s_hat_p95": r4(d.s_hat.quantile(0.95)),
        "est_minus_true_gap_abs_mean": r2((d.gap_est - d.gap_true_warm).abs().mean()),
        "city_start_l_per100_mean": r2(d.city_start_l_per100.mean()), "sub_start_l_per100_mean": r2(d.sub_start_l_per100.mean()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars, recs = make_fleet(rng)
    first, per_car = analyze(cars, recs, START_L)
    per_car.round(4).to_csv(DATA / "fleet_cars.csv", index=False)
    rows = []
    for r in recs:
        st = np.round(r["starts"]).astype(int)
        for k in range(len(r["odo"])):
            rows.append({"car": r["car"], "fill_no": k, "day": int(r["day"][k]), "odometer_km": int(r["odo"][k]),
                         "liters": float(r["liters"][k]), "starts_since_record_start": int(st[k])})
    pd.DataFrame(rows).to_csv(DATA / "fill_records.csv", index=False)

    base = run(rng, N_REP)
    base.round(4).to_csv(RES / "repeat_base.csv", index=False)

    settings = [
        ("共通の場（走り出し0.05L・街中10〜20回）", {}),
        ("走り出し0.03L", {"start_l": 0.03}),
        ("走り出し0.08L", {"start_l": 0.08}),
        ("街中の走り出し5〜10回", {"city_starts": (5, 10)}),
        ("街中の走り出し20〜30回", {"city_starts": (20, 30)}),
        ("車にも差（街中9〜12・郊外12〜15km/L）", {"eff_city": (9.0, 12.0), "eff_sub": (12.0, 15.0)}),
    ]
    rob = []
    for name, kw in settings:
        d = run(rng, N_ROB, **kw)
        rob.append({"setting": name, **summ(d)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    out = {
        "seed": SEED, "n_repeat": N_REP, "n_robust_each": N_ROB,
        "first_fleet": {k: r4(v) if k == "s_hat" else r2(v) for k, v in first.items()},
        "base_repeat": summ(base),
        "city_day": CITY_DAY, "suburb_day": SUB_DAY,
        "first_fleet_n_fill_city_min_max": [int(min(c["n_fill"] for c in cars[:12])), int(max(c["n_fill"] for c in cars[:12]))],
        "first_fleet_n_fill_suburb_min_max": [int(min(c["n_fill"] for c in cars[12:])), int(max(c["n_fill"] for c in cars[12:]))],
        "n_intervals_min_max_repeat": [int(base.n_intervals.min()), int(base.n_intervals.max())],
    }
    json.dump(out, open(RES / "a1600_main.json", "w"), ensure_ascii=False, indent=1)
    figures(per_car, first, base, rob)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(rob.T.to_string())
    print("sec", round(time.time() - t0, 1))


def figures(pc, first, base, rob):
    # 図1：車ごとの給油から出した燃費と、走り出しの分を見積もって除いた燃費（最初の20台）
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    pc = pc.reset_index(drop=True)
    x = np.arange(20)
    col = [ORANGE if u == "city" else BLUE for u in pc.use]
    ax.bar(x, pc.est_warm_kmpl, color=LIGHT, width=0.75, label="走り出しの分を見積もって除いた燃費")
    ax.bar(x, pc.fill_kmpl, color=col, width=0.45, label="給油の量から出した燃費（橙＝街中、青＝郊外）")
    ax.set_xticks(x); ax.set_xticklabels(pc.car)
    ax.set_ylim(0, 17); ax.set_ylabel("燃費（km/L）")
    ax.set_title("街中の配送の車（A〜L）は、走り出しの分だけ低く出る（最初の20台）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    save(fig, "a1600_per_car.png", SRC + "。走り出しの分は、給油の記録から1回あたりを見積もって除いた")

    # 図2：郊外 − 街中の差の分布（1,000回）
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.linspace(-3.5, 4.0, 61)
    ax.hist(base.gap_fill, bins=bins, color=ORANGE, alpha=0.8, label="給油の量から出した燃費で比べる")
    ax.hist(base.gap_est, bins=bins, color=BLUE, alpha=0.6, label="走り出しの分を見積もって除いて比べる")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("郊外の便8台の平均 − 街中の配送12台の平均（km/L）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title(f"そろえる前は{(base.gap_fill > 0).mean() * 100:.1f}%の回で街中が悪く見える。そろえると0の周り")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1600_gap_hist.png", SRC + "。本当の燃費は両方とも9〜15km/Lから置いた。車20台を1,000回作り直した", y=-0.04)

    # 図3：置き方ごとの差（そろえる前・後・置いた車の差）
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(rob)); w = 0.27
    for k, (c, col, lab) in enumerate([("gap_fill_mean", ORANGE, "給油の量から出した燃費の差"),
                                        ("gap_est_mean", BLUE, "走り出しの分を見積もって除いた差"),
                                        ("gap_true_warm_mean", GRAY, "置いた本当の燃費の差")]):
        ax.bar(x + (k - 1) * w, rob[c], w, color=col, label=lab)
        for xi, v in zip(x, rob[c]):
            ax.text(xi + (k - 1) * w, v + (0.05 if v >= 0 else -0.05), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color=INK, lw=0.8)
    names = ["共通の場", "走り出し\n0.03L", "走り出し\n0.08L", "街中の走り出し\n5〜10回", "街中の走り出し\n20〜30回", "車にも差\n（街中9〜12・\n郊外12〜15km/L）"]
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("郊外の平均 − 街中の平均（km/L）")
    ax.set_title("そろえたあとに残る差は、置いた車の差とほぼ同じ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1600_gap_by_setting.png", SRC + "。各300回の平均", y=-0.08)


if __name__ == "__main__":
    main()
