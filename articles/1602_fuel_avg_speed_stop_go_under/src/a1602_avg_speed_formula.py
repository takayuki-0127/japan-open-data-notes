"""1602 1日の平均の速さを燃料の式に入れて見込むと、止まっては走る日の燃料はどれだけ少なく見込むのか
企画67の共通の場：架空の会社の車20台（A〜T）。街中の配送12台（A〜L、1日40〜80km、1日10〜20回走り出す）、
郊外の便8台（M〜T、1日120〜200km、1日2〜4回走り出す）。1年250日。本当の燃費（暖まってから走るときの1Lあたりの距離）は
車ごとに9〜15km/L。走り出すたびに暖まるまでの分0.05L。止まってエンジンを動かしている間は1時間0.6L。seed 1602
この場面だけで足した置き方（作成者が置いた）：
- 速さと燃料の式：走っている間の1時間あたりの燃料 h(v)=0.6＋b·v＋c·v³（v は km/h）。v=0 は止まってエンジンを動かしている間の0.6L/時。
  1kmあたりでは f(v)=0.6/v＋b＋c·v²。車ごとに f(50)=1/燃費、c·50² が 1/燃費 の20%になるように b・c を決める
- 止まったあと（走り出しも含む）その区間の速さまで上げる分：1回 κ·v²（κ は 40km/h で 0.010L×(12/燃費)）
- 1日の走り方：区間の速さの真ん中 v_c、1kmあたりの信号などで止まる回数 s、1回止まる長さ t を日ごとに一様の乱数で置く
  街中 v_c 30〜55km/h・s 0.2〜2.5回/km・t 15〜45秒、郊外 v_c 50〜75km/h・s 0.05〜0.5回/km・t 15〜45秒
  区間ごとの速さは v_c×exp(標準偏差0.2の正規の乱数)、区間の長さは1日の距離を一様に分ける（ディリクレ）
見込みの式：1日の距離×f(1日の平均の速さ)。1日の平均の速さ＝距離÷（走っている時間＋止まっている時間）。エンジンを切って止めている間は入れない
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1602
DAYS = 250
IDLE = 0.6
WARM = 0.05
VREF = 50.0
CUBE_SHARE = 0.20
ACC40 = 0.010
SIG_V = 0.2
SRC = "出典：架空の会社の車20台の1年（作成者が置いた速さと燃料の式・走り方からの乱数、seed 1602）"
CARS = [chr(ord("A") + i) for i in range(20)]


def r(v, k=3):
    return round(float(v), k)


def coefs(E, share=CUBE_SHARE):
    inv = 1.0 / E
    c = share * inv / VREF ** 2
    b = inv - IDLE / VREF - c * VREF ** 2
    return b, c


def f_km(v, b, c):
    return IDLE / v + b + c * v ** 2


def make_cars(rng):
    E = np.round(rng.uniform(9, 15, 20), 2)
    use = np.array(["街中"] * 12 + ["郊外"] * 8)
    mean_km = np.r_[rng.uniform(40, 80, 12), rng.uniform(120, 200, 8)]
    return pd.DataFrame({"car": CARS, "use": use, "true_kmpl": E, "mean_km_per_day": np.round(mean_km, 1)})


def simulate(cars, rng, share=CUBE_SHARE, acc40=ACC40, warm=WARM, sig_v=SIG_V):
    rows = []
    for _, cr in cars.iterrows():
        E = cr.true_kmpl
        b, c = coefs(E, share)
        kap = acc40 * (12.0 / E) / 40.0 ** 2
        urban = cr.use == "街中"
        for d in range(DAYS):
            lo, hi = (40, 80) if urban else (120, 200)
            D = float(np.clip(cr.mean_km_per_day * rng.uniform(0.85, 1.15), lo, hi))
            N = int(rng.integers(10, 21) if urban else rng.integers(2, 5))
            vc = rng.uniform(30, 55) if urban else rng.uniform(50, 75)
            s = rng.uniform(0.2, 2.5) if urban else rng.uniform(0.05, 0.5)
            t = rng.uniform(15, 45)
            S = int(rng.poisson(s * D))
            seg = N + S
            dl = D * rng.dirichlet(np.ones(seg))
            v = vc * np.exp(rng.normal(0, sig_v, seg))
            move_h = (dl / v).sum()
            idle_h = S * t / 3600.0
            vbar = D / (move_h + idle_h)
            pred = D * f_km(vbar, b, c)
            run = (dl * f_km(v, b, c)).sum() + idle_h * IDLE
            acc = kap * (v ** 2).sum()
            st = warm * N
            rows.append((cr.car, cr.use, d + 1, D, N, S, S / D, vbar, move_h, idle_h, pred, run, acc, st, run + acc + st))
    cols = ["car", "use", "day", "km", "starts", "stops", "stops_per_km", "avg_speed", "move_h", "idle_h",
            "pred_l", "run_idle_l", "accel_l", "warm_l", "true_l"]
    return pd.DataFrame(rows, columns=cols)


def pair_example(E=12.0, D=60.0, vbar=30.0, vmove=45.0, starts=15, stop_every=0.5):
    """平均の速さが同じ2日（式どおり）。日A：30km/hで止まらずに走る。日B：45km/hで走り、0.5kmごとに止まる"""
    b, c = coefs(E)
    kap = ACC40 * (12.0 / E) / 40.0 ** 2
    pred = D * f_km(vbar, b, c)
    a_run = D * f_km(vbar, b, c)
    a_acc = kap * vbar ** 2 * starts
    stops = int(D / stop_every)
    move_h = D / vmove
    idle_h = D / vbar - move_h
    b_run = D * f_km(vmove, b, c) + idle_h * IDLE
    b_acc = kap * vmove ** 2 * (starts + stops)
    w = WARM * starts
    out = {"car_true_kmpl": E, "km": D, "avg_speed": vbar, "starts": starts, "pred_l": r(pred, 3)}
    out["A_steady"] = {"move_speed": vbar, "stops": 0, "idle_min": 0.0, "run_idle_l": r(a_run, 3), "accel_l": r(a_acc, 3),
                       "warm_l": r(w, 3), "true_l": r(a_run + a_acc + w, 3), "under_pct": r((1 - pred / (a_run + a_acc + w)) * 100, 2),
                       "true_kmpl": r(D / (a_run + a_acc + w), 2)}
    tot = b_run + b_acc + w
    out["B_stop_go"] = {"move_speed": vmove, "stops": stops, "idle_min": r(idle_h * 60, 2), "sec_per_stop": r(idle_h * 3600 / stops, 1),
                        "run_idle_l": r(b_run, 3), "accel_l": r(b_acc, 3), "warm_l": r(w, 3), "true_l": r(tot, 3),
                        "under_pct": r((1 - pred / tot) * 100, 2), "true_kmpl": r(D / tot, 2)}
    out["pred_kmpl"] = r(D / pred, 2)
    out["B_minus_A_l"] = r(tot - (a_run + a_acc + w), 3)
    out["B_run_idle_minus_pred_l"] = r(b_run - pred, 3)
    out["coef_b"] = r(b, 6)
    out["coef_c"] = float(f"{c:.4g}")
    out["formula_67500c_l"] = r(67500 * c, 3)
    return out


def summarize(df):
    """見込みの少なさ（本当の燃料に対して何%少ないか）"""
    def under(g):
        return (1 - g.pred_l.sum() / g.true_l.sum()) * 100
    res = {"all": r(under(df), 2)}
    for u in ("街中", "郊外"):
        g = df[df.use == u]
        res[u] = {"under_pct": r(under(g), 2), "share_speed_swing_pct": r((g.run_idle_l.sum() - g.pred_l.sum()) / g.true_l.sum() * 100, 2),
                  "share_accel_pct": r(g.accel_l.sum() / g.true_l.sum() * 100, 2), "share_warm_pct": r(g.warm_l.sum() / g.true_l.sum() * 100, 2),
                  "avg_speed_p10": r(np.percentile(g.avg_speed, 10), 1), "avg_speed_p90": r(np.percentile(g.avg_speed, 90), 1)}
    return res


def same_speed(df):
    """街中の、1日の平均の速さが25〜30km/hの日を、1kmあたりの止まる回数で3つに分ける"""
    sub = df[(df.use == "街中") & (df.avg_speed >= 25) & (df.avg_speed < 30)].copy()
    sub["third"] = pd.qcut(sub.stops_per_km, 3, labels=["少ない", "中くらい", "多い"])
    same = []
    for lab, g in sub.groupby("third", observed=True):
        same.append({"stops_group": lab, "days": int(len(g)), "stops_per_km_mean": r(g.stops_per_km.mean(), 2),
                     "avg_speed_mean": r(g.avg_speed.mean(), 2), "starts_mean": r(g.starts.mean(), 2),
                     "under_pct": r((1 - g.pred_l.sum() / g.true_l.sum()) * 100, 2),
                     "under_pct_pred_plus_warm": r((1 - (g.pred_l.sum() + g.warm_l.sum()) / g.true_l.sum()) * 100, 2),
                     "true_l_per_100km": r(g.true_l.sum() / g.km.sum() * 100, 2), "pred_l_per_100km": r(g.pred_l.sum() / g.km.sum() * 100, 2)})
    return same


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars = make_cars(rng)
    cars.to_csv(DATA / "cars.csv", index=False)
    df = simulate(cars, rng)
    df["under_pct"] = (1 - df.pred_l / df.true_l) * 100
    out = {"params": {"days": DAYS, "idle_l_per_h": IDLE, "warm_l_per_start": WARM, "ref_speed_kmh": VREF, "cube_share_at_ref": CUBE_SHARE,
                      "accel_l_at_40kmh_for_12kmpl": ACC40, "segment_speed_sd": SIG_V, "true_kmpl_range": [9, 15]},
           "pair": pair_example(), "base": summarize(df)}

    same = same_speed(df)
    out["same_speed_25_30_urban"] = same
    pd.DataFrame(same).to_csv(RES / "same_speed_by_stops.csv", index=False)

    # 1kmあたりの止まる回数ごと（街中の配送の日）
    bins = [0, 0.5, 1.0, 1.5, 2.0, 2.6]
    df["stop_bin"] = pd.cut(df.stops_per_km, bins)
    by_stop = []
    for k, g in df[df.use == "街中"].groupby("stop_bin", observed=True):
        by_stop.append({"stops_per_km": str(k), "days": int(len(g)), "under_pct": r((1 - g.pred_l.sum() / g.true_l.sum()) * 100, 2),
                        "speed_swing_pct": r((g.run_idle_l.sum() - g.pred_l.sum()) / g.true_l.sum() * 100, 2),
                        "accel_pct": r(g.accel_l.sum() / g.true_l.sum() * 100, 2), "warm_pct": r(g.warm_l.sum() / g.true_l.sum() * 100, 2)})
    pd.DataFrame(by_stop).to_csv(RES / "by_stops_per_km.csv", index=False)
    out["by_stops_per_km"] = by_stop

    # 車ごとの1年
    cy = df.groupby(["car", "use"], sort=False).agg(km=("km", "sum"), pred_l=("pred_l", "sum"), true_l=("true_l", "sum")).reset_index()
    cy = cy.merge(cars[["car", "true_kmpl"]], on="car")
    cy["pred_kmpl"] = cy.km / cy.pred_l
    cy["true_year_kmpl"] = cy.km / cy.true_l
    cy["under_pct"] = (1 - cy.pred_l / cy.true_l) * 100
    cy.round(3).to_csv(RES / "by_car_year.csv", index=False)
    out["year_total"] = {"true_l": r(df.true_l.sum(), 1), "pred_l": r(df.pred_l.sum(), 1),
                         "under_l": r(df.true_l.sum() - df.pred_l.sum(), 1), "under_pct": r((1 - df.pred_l.sum() / df.true_l.sum()) * 100, 2),
                         "car_under_min_pct": r(cy.under_pct.min(), 2), "car_under_max_pct": r(cy.under_pct.max(), 2),
                         "urban_car_under_min_pct": r(cy[cy.use == "街中"].under_pct.min(), 2), "urban_car_under_max_pct": r(cy[cy.use == "街中"].under_pct.max(), 2),
                         "suburb_car_under_min_pct": r(cy[cy.use == "郊外"].under_pct.min(), 2), "suburb_car_under_max_pct": r(cy[cy.use == "郊外"].under_pct.max(), 2)}

    # 確かめ：置き方を変える（同じ車・別の乱数）
    checks = []
    for key, lab, kw in [("base", "基本", {}), ("no_accel", "上げる分なし", {"acc40": 0.0}),
                         ("accel_half", "上げる分を半分", {"acc40": ACC40 / 2}),
                         ("cube10", "式の曲がり（c·50²）を10%", {"share": 0.10}), ("cube30", "式の曲がり（c·50²）を30%", {"share": 0.30}),
                         ("sig0", "区間の速さの振れなし", {"sig_v": 0.0}), ("sig04", "区間の速さの振れ0.4", {"sig_v": 0.4}),
                         ("no_warm", "暖まるまでの分なし", {"warm": 0.0})]:
        g = simulate(cars, np.random.default_rng(SEED + 1), **kw)
        s = summarize(g)
        ss = same_speed(g)
        checks.append({"key": key, "setting": lab, "all_under_pct": s["all"], "urban_under_pct": s["街中"]["under_pct"],
                       "suburb_under_pct": s["郊外"]["under_pct"], "urban_speed_swing_pct": s["街中"]["share_speed_swing_pct"],
                       "urban_accel_pct": s["街中"]["share_accel_pct"], "urban_warm_pct": s["街中"]["share_warm_pct"],
                       "same_speed_few_stops_under_pct": ss[0]["under_pct"], "same_speed_many_stops_under_pct": ss[2]["under_pct"],
                       "same_speed_few_stops_per_km": ss[0]["stops_per_km_mean"], "same_speed_many_stops_per_km": ss[2]["stops_per_km_mean"]})
    pd.DataFrame(checks).to_csv(RES / "checks.csv", index=False)
    out["checks"] = checks
    out["fuel_formula_min_speed_kmh"] = r((IDLE / (2 * coefs(12.0)[1])) ** (1 / 3), 1)
    out["base_day_pct_under_positive"] = r((df.under_pct > 0).mean() * 100, 2)

    df.drop(columns=["stop_bin"]).round(4).to_csv(DATA / "days.csv", index=False)
    with open(RES / "a1602_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：速さと燃料の式と2日の例
    p = out["pair"]
    b, c = coefs(12.0)
    vv = np.linspace(8, 100, 300)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(vv, f_km(vv, b, c) * 100, color=INK, lw=1.8, label="式：一定の速さで走るときの100kmあたりの燃料")
    ax.scatter([30], [p["pred_l"] / 60 * 100], color=BLUE, zorder=5, s=50, label=f"式に平均30km/hを入れた見込み {p['pred_l']/60*100:.2f}L")
    ax.scatter([30], [p["A_steady"]["true_l"] / 60 * 100], color=GREEN, zorder=5, s=50, marker="s",
               label=f"日A 30km/hで止まらずに走る {p['A_steady']['true_l']/60*100:.2f}L")
    ax.scatter([30], [p["B_stop_go"]["true_l"] / 60 * 100], color=ORANGE, zorder=5, s=60, marker="D",
               label=f"日B 45km/hで走り0.5kmごとに止まる {p['B_stop_go']['true_l']/60*100:.2f}L")
    ax.set_ylim(0, 16)
    ax.set_xlabel("速さ（km/h）")
    ax.set_ylabel("100kmあたりの燃料（L）")
    ax.set_title("燃費12km/Lの車・60km・平均の速さ30km/hの2日（式どおり）")
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, "a1602_formula_pair.png", SRC)

    # 図2：1kmあたりの止まる回数ごとの見込みの少なさ（内訳）
    bs = pd.DataFrame(by_stop)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(bs))
    ax.bar(x, bs.speed_swing_pct, color=LIGHT, label="速さの上下（止まっている間も含む。式の曲がり）")
    ax.bar(x, bs.accel_pct, bottom=bs.speed_swing_pct, color=ORANGE, label="止まったあと速さを上げる分")
    ax.bar(x, bs.warm_pct, bottom=bs.speed_swing_pct + bs.accel_pct, color=GRAY, label="走り出しの暖まるまでの分")
    for i, v in enumerate(bs.under_pct):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    labs = ["0.5回まで", "0.5〜1回", "1〜1.5回", "1.5〜2回", "2回より多い"]
    ax.set_xticks(x, labs)
    ax.set_ylim(0, max(bs.under_pct) * 1.2)
    ax.set_xlabel("1kmあたりの止まる回数（街中の配送の日ごと）")
    ax.set_ylabel("見込みが本当の燃料より少ない割合（%）")
    ax.set_title("止まる回数の多い日ほど、平均の速さの式は燃料を少なく見込んだ", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1602_under_by_stops.png", SRC)

    # 図3：平均の速さが同じ（街中25〜30km/h）日の、止まる回数の3つの組
    sm = pd.DataFrame(same)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(sm))
    w = 0.38
    ax.bar(x - w / 2, sm.pred_l_per_100km, w, color=BLUE, label="式の見込み")
    ax.bar(x + w / 2, sm.true_l_per_100km, w, color=ORANGE, label="本当の燃料")
    for i in range(len(sm)):
        ax.text(x[i] - w / 2, sm.pred_l_per_100km[i] + 0.2, f"{sm.pred_l_per_100km[i]:.2f}", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, sm.true_l_per_100km[i] + 0.2, f"{sm.true_l_per_100km[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"止まる回数{a}\n（平均{b:.2f}回/km）" for a, b in zip(sm.stops_group, sm.stops_per_km_mean)])
    ax.set_ylim(0, max(sm.true_l_per_100km) * 1.2)
    ax.set_ylabel("100kmあたりの燃料（L）")
    ax.set_title("街中の配送の、1日の平均の速さが25〜30km/hの日")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a1602_same_speed.png", SRC)
    print(json.dumps({k: out[k] for k in ("pair", "base", "year_total")}, ensure_ascii=False, indent=1))
    print(sm, bs, pd.DataFrame(checks), sep="\n")


if __name__ == "__main__":
    main()
