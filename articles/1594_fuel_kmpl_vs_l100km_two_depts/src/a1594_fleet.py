"""企画67の共通の場（1594）：架空の会社の車20台（A〜T）の1年（250日）の給油と走った距離の記録（作成者が乱数で作る）

- 街中の配送12台（A〜L）：1日40〜80km（一様）、1日に10〜20回走り出す（整数で一様）
- 郊外の便8台（M〜T）：1日120〜200km（一様）、1日に2〜4回走り出す
- 本当の燃費（暖まってから走るときの1Lあたりの距離）：作成者が置いた値。街中の12台・郊外の8台とも、9〜15km/L を等間隔に置いた
- 走り出すたびに暖まるまでの分として0.05Lを足す
- 給油：残りが4分の1（11.25L）になった所で満タンにする（タンク45L）。満タンで止まる量は1回ごとに45L＋誤差（標準偏差0.6L）
- 記録：給油の量は0.01L単位、距離はメーターの1km単位（切り捨て）。年の初めは満タンから始まり、その満タンの日のメーターを起点にする
"""
import numpy as np

CARS = [chr(ord("A") + i) for i in range(20)]
CITY = np.array([True] * 12 + [False] * 8)
K_TRUE = np.concatenate([np.linspace(9, 15, 12), np.linspace(9, 15, 8)])
DAYS, TANK, TH, WARM, FILL_SD = 250, 45.0, 45.0 / 4, 0.05, 0.6
CITY_KM, SUB_KM, CITY_ST, SUB_ST = (40, 80), (120, 200), (10, 20), (2, 4)
MAXF = DAYS + 2


def draw_driving(rng, reps, city_km=CITY_KM, sub_km=SUB_KM, city_st=CITY_ST, sub_st=SUB_ST, city=CITY):
    """走り方（距離・走り出しの回数）と満タンの誤差・メーターの起点を引く。燃費を変えた比べで同じものを使う"""
    nc = len(city)
    lo = np.where(city, city_km[0], sub_km[0]).astype(float)
    hi = np.where(city, city_km[1], sub_km[1]).astype(float)
    dist = lo[None, :, None] + (hi - lo)[None, :, None] * rng.random((reps, nc, DAYS))
    slo = np.where(city, city_st[0], sub_st[0]); shi = np.where(city, city_st[1], sub_st[1])
    starts = slo[None, :, None] + np.floor(rng.random((reps, nc, DAYS)) * (shi - slo + 1)[None, :, None])
    e = FILL_SD * rng.standard_normal((reps, nc, MAXF))
    odo0 = rng.uniform(20000, 80000, (reps, nc))
    return {"dist": dist, "starts": starts, "e": e, "odo0": odo0}


def run_year(drv, k=K_TRUE, warm=WARM, keep_rep0=False):
    """1年を走らせ、車ごとの本当の距離・燃料と、給油の記録から出した距離・燃料を返す"""
    dist, starts, e, odo0 = drv["dist"], drv["starts"], drv["e"], drv["odo0"]
    reps, nc, _ = dist.shape
    k = np.broadcast_to(np.asarray(k, float), (nc,))
    level = TANK + e[:, :, 0]
    idx = np.ones((reps, nc), int)
    odo = odo0.copy()
    rec0 = np.floor(odo0)
    last = rec0.copy()
    fuel_rec = np.zeros((reps, nc)); true_fuel = np.zeros((reps, nc)); nfill = np.zeros((reps, nc), int)
    warm_fuel = np.zeros((reps, nc))
    rows = []
    for d in range(DAYS):
        D = dist[:, :, d]; W = warm * starts[:, :, d]; F = D / k[None, :] + W
        hit = level - F <= TH
        x = np.where(hit, (level - TH) / F, 1.0)
        full = TANK + np.take_along_axis(e, idx[:, :, None], 2)[:, :, 0]
        amt = np.round(full - TH, 2)
        ofill = np.floor(odo + x * D)
        fuel_rec += np.where(hit, amt, 0.0)
        last = np.where(hit, ofill, last)
        if keep_rep0:
            for c in np.nonzero(hit[0])[0]:
                rows.append((CARS[c] if nc == 20 else str(c), int(nfill[0, c]) + 1, d + 1, int(ofill[0, c]), float(amt[0, c])))
        level = np.where(hit, full - (1 - x) * F, level - F)
        idx += hit; nfill += hit
        odo += D; true_fuel += F; warm_fuel += W
    out = {"true_km": odo - odo0, "true_fuel": true_fuel, "warm_fuel": warm_fuel,
           "rec_km": last - rec0, "rec_fuel": fuel_rec, "nfill": nfill}
    if keep_rep0:
        out["records"] = rows
        out["start_odo_rep0"] = rec0[0]
    return out
