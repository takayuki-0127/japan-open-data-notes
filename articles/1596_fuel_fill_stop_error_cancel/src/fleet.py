"""企画67の共通の場：架空の会社の車20台（A〜T）の1年（250日）の走った距離と給油の記録を乱数で作る

- 街中の配送 12台（A〜L）：1日 40〜80km（一様）、1日に 10〜20回走り出す（整数の一様）
- 郊外の便 8台（M〜T）：1日 120〜200km（一様）、1日に 2〜4回走り出す（整数の一様）
- 本当の燃費（暖まってから走るときの1Lあたりの距離）：車ごとに 9〜15km/L の一様で置く
- 1日の燃料＝距離÷本当の燃費＋走り出しの回数×0.05L。1日の中では、燃料は距離に比例して減ると置く
- 給油：残りがおよそ4分の1（9〜13.5L の一様、毎回引き直す）になった所で満タンにする（タンク45L）
  満タンで止まる量の誤差は1回ごとに標準偏差 0.6L（止まったときのタンクの中身＝45L＋誤差）
- 記録：給油の量は 0.01L 単位、距離はメーターの 1km 単位（切り捨て）
- 記録を始めた日（0日目の朝）に満タンにする。この量は記録の燃料に入れない（区切りにだけ使う）
"""
import numpy as np

TANK = 45.0
DAYS = 250
START_L = 0.05
IDS = [chr(ord("A") + i) for i in range(20)]
CITY = IDS[:12]


def make_cars(rng):
    eff = np.round(rng.uniform(9.0, 15.0, 20), 1)
    odo0 = rng.integers(5000, 60000, 20)
    return {"id": IDS, "group": ["街中" if c in CITY else "郊外" for c in IDS], "eff": eff, "odo0": odo0}


def make_days(rng, cars):
    """車ごとの1日の距離・走り出しの回数・燃料。戻り値は (20, 250) の配列"""
    city = np.array([g == "街中" for g in cars["group"]])
    km = np.where(city[:, None], rng.uniform(40, 80, (20, DAYS)), rng.uniform(120, 200, (20, DAYS)))
    st = np.where(city[:, None], rng.integers(10, 21, (20, DAYS)), rng.integers(2, 5, (20, DAYS)))
    fuel = km / cars["eff"][:, None] + START_L * st
    return km, st, fuel


def cumulate(km, fuel):
    ck = np.concatenate([np.zeros((km.shape[0], 1)), np.cumsum(km, 1)], 1)
    cf = np.concatenate([np.zeros((km.shape[0], 1)), np.cumsum(fuel, 1)], 1)
    return ck, cf


def fills_one(rng, ck, cf, odo0, fill_sd=0.6, thr=(9.0, 13.5), topup_p=0.0, topup_rng=(10.0, 20.0), km_unit=1):
    """1台の1年の給油。戻り値の配列は 0 番目が記録を始めた日の満タン。
    x：本当の累計距離、u：本当の累計燃料、amt：記録した給油の量、odo：記録したメーター、full：満タンかどうか、
    lv_after：給油のあとのタンクの中身（本当）"""
    x, u = 0.0, 0.0
    lv = TANK + fill_sd * rng.standard_normal()
    X, U, A, F, LV = [0.0], [0.0], [np.nan], [True], [lv]
    utot = cf[-1]
    while True:
        t = rng.uniform(*thr)
        target = u + lv - t
        if target > utot:
            break
        xn = float(np.interp(target, cf, ck))
        before = t
        if topup_p > 0 and rng.random() < topup_p:
            after = before + rng.uniform(*topup_rng)
            full = False
        else:
            after = TANK + fill_sd * rng.standard_normal()
            full = True
        X.append(xn); U.append(target); A.append(round(after - before, 2)); F.append(full); LV.append(after)
        x, u, lv = xn, target, after
    X = np.array(X); U = np.array(U)
    odo = np.floor((odo0 + X) / km_unit) * km_unit
    return {"x": X, "u": U, "amt": np.array(A), "odo": odo, "full": np.array(F), "lv": np.array(LV),
            "km_year": float(ck[-1]), "fuel_year": float(cf[-1])}


def fleet_year(rng, cars, **kw):
    km, st, fuel = make_days(rng, cars)
    ck, cf = cumulate(km, fuel)
    return [fills_one(rng, ck[i], cf[i], cars["odo0"][i], **kw) for i in range(20)], km, st, fuel
