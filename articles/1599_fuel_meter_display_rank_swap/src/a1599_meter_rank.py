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


# ---------------------------------------------------------------- A1599
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1599
N_REP = 1000
N_ROB = 400
SRC = "出典：架空の会社の車20台・1年250日の給油の記録（作成者が置いた燃費・計器の甘さからの乱数、seed 1599）"


def rank_desc(v):
    """良い順（大きいほど上）の順位。1始まり"""
    o = np.argsort(-np.asarray(v), kind="stable")
    r = np.empty(len(v), int); r[o] = np.arange(1, len(v) + 1)
    return r


def discordant(a, b):
    """20台の190組のうち、2つの値で上下が逆になる組の割合（同じ値の組は半分と数える）"""
    a = np.asarray(a); b = np.asarray(b)
    i, j = np.triu_indices(len(a), 1)
    sa = np.sign(a[i] - a[j]); sb = np.sign(b[i] - b[j])
    return float(np.mean((sa * sb < 0) + 0.5 * ((sa * sb == 0) & ~((sa == 0) & (sb == 0)))))


def compare(fill, meter, true_year):
    rf, rm = rank_desc(fill), rank_desc(meter)
    d = np.abs(rf - rm)
    top_f = set(np.where(rf <= 5)[0]); top_m = set(np.where(rm <= 5)[0])
    bot_f = set(np.where(rf >= 16)[0]); bot_m = set(np.where(rm >= 16)[0])
    gap = meter / fill - 1
    return {
        "gap_mean_pct": float(gap.mean() * 100), "gap_min_pct": float(gap.min() * 100), "gap_max_pct": float(gap.max() * 100),
        "n_rank_changed": int((d > 0).sum()), "mean_abs_rank_change": float(d.mean()), "max_abs_rank_change": int(d.max()),
        "discordant_pct": discordant(fill, meter) * 100,
        "top5_same": len(top_f & top_m), "bottom5_same": len(bot_f & bot_m),
        "best_same": int(np.argmin(rf) == np.argmin(rm)),
        "fill_vs_true_discordant_pct": discordant(fill, true_year) * 100,
    }


def one_fleet(rng, bias=(1.0, 8.0), eff=(9.0, 15.0)):
    cars, recs = make_fleet(rng, eff_lo=eff[0], eff_hi=eff[1])
    b = rng.uniform(bias[0], bias[1], 20) / 100
    true_year = np.array([c["km_year"] / c["fuel_year"] for c in cars])
    fill = np.array([fill_eff(r) for r in recs])
    meter = np.round(true_year * (1 + b), 1)
    return cars, recs, b, true_year, fill, meter


def r4(x):
    return float(round(x, 2))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars, recs, b, true_year, fill, meter = one_fleet(rng)
    first = compare(fill, meter, true_year)
    df = pd.DataFrame({
        "car": [c["car"] for c in cars], "use": [c["use"] for c in cars],
        "true_warm_kmpl": np.round([c["eff"] for c in cars], 3),
        "true_year_kmpl": np.round(true_year, 4), "fill_kmpl": np.round(fill, 4),
        "meter_bias_pct": np.round(b * 100, 3), "meter_kmpl": meter,
        "meter_vs_fill_pct": np.round((meter / fill - 1) * 100, 3),
        "n_fill": [c["n_fill"] for c in cars],
        "rank_fill": rank_desc(fill), "rank_meter": rank_desc(meter), "rank_true_year": rank_desc(true_year),
    })
    df.to_csv(DATA / "fleet_cars.csv", index=False)
    rows = []
    for r in recs:
        for k in range(len(r["odo"])):
            rows.append({"car": r["car"], "fill_no": k, "day": int(r["day"][k]), "odometer_km": int(r["odo"][k]),
                         "liters": float(r["liters"][k])})
    pd.DataFrame(rows).to_csv(DATA / "fill_records.csv", index=False)

    # 繰り返し（車20台を作り直す）
    rep = []
    for k in range(N_REP):
        _, _, _, ty, fl, me = one_fleet(rng)
        rep.append(compare(fl, me, ty))
    rep = pd.DataFrame(rep)
    rep.round(2).to_csv(RES / "repeat_base.csv", index=False)

    def summ(d):
        return {
            "discordant_pct_mean": r4(d.discordant_pct.mean()),
            "discordant_pct_p10": r4(d.discordant_pct.quantile(0.1)), "discordant_pct_p90": r4(d.discordant_pct.quantile(0.9)),
            "n_rank_changed_mean": r4(d.n_rank_changed.mean()),
            "mean_abs_rank_change_mean": r4(d.mean_abs_rank_change.mean()),
            "max_abs_rank_change_mean": r4(d.max_abs_rank_change.mean()),
            "max_abs_rank_change_max": int(d.max_abs_rank_change.max()),
            "top5_same_mean": r4(d.top5_same.mean()), "bottom5_same_mean": r4(d.bottom5_same.mean()),
            "top5_all_same_pct": r4((d.top5_same == 5).mean() * 100),
            "best_same_pct": r4(d.best_same.mean() * 100),
            "gap_mean_pct_mean": r4(d.gap_mean_pct.mean()),
            "gap_min_pct_mean": r4(d.gap_min_pct.mean()), "gap_max_pct_mean": r4(d.gap_max_pct.mean()),
            "fill_vs_true_discordant_pct_mean": r4(d.fill_vs_true_discordant_pct.mean()),
        }
    base = summ(rep)

    # 置き方を変えた確かめ
    rob = []
    for eff in [(9.0, 15.0), (11.0, 13.0)]:
        for bias in [(5.0, 5.0), (1.0, 4.0), (1.0, 8.0), (1.0, 12.0)]:
            res = []
            for _ in range(N_ROB):
                _, _, _, ty, fl, me = one_fleet(rng, bias, eff)
                res.append(compare(fl, me, ty))
            s = summ(pd.DataFrame(res))
            rob.append({"eff_lo": eff[0], "eff_hi": eff[1], "bias_lo_pct": bias[0], "bias_hi_pct": bias[1], **s})
    rob = pd.DataFrame(rob)
    rob.round(2).to_csv(RES / "robust.csv", index=False)

    out = {
        "seed": SEED, "n_repeat": N_REP, "n_robust_each": N_ROB,
        "first_fleet": {k: (r4(v) if isinstance(v, float) else v) for k, v in first.items()},
        "first_fleet_n_fill_city_min_max": [int(df.n_fill[:12].min()), int(df.n_fill[:12].max())],
        "first_fleet_n_fill_suburb_min_max": [int(df.n_fill[12:].min()), int(df.n_fill[12:].max())],
        "first_fleet_fill_vs_true_year_absdiff_pct_max": r4(np.max(np.abs(fill / true_year - 1)) * 100),
        "base_repeat": base,
    }
    json.dump(out, open(RES / "a1599_main.json", "w"), ensure_ascii=False, indent=1)

    figures(df, rep, rob)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


def figures(df, rep, rob):
    # 図1：給油から出した燃費と計器の燃費（最初の20台）
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    lo, hi = 7.5, 17.0
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
    for u, col, lab in [("city", ORANGE, "街中の配送（A〜L）"), ("suburb", BLUE, "郊外の便（M〜T）")]:
        s = df[df.use == u]
        ax.scatter(s.fill_kmpl, s.meter_kmpl, color=col, s=36, label=lab, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("給油の量から出した燃費（km/L）"); ax.set_ylabel("計器に出た燃費（km/L）")
    ax.set_title("計器の燃費は給油から出した燃費より上に出る（最初の20台）")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(hi - 0.2, lo + 0.3, "破線：2つが同じ。車ごとの値は図2", ha="right", fontsize=8, color=GRAY)
    save(fig, "a1599_meter_vs_fill.png", SRC + "。計器の甘さは車ごとに+1〜+8%")

    # 図2：順位の入れかわり（最初の20台）
    fig, ax = plt.subplots(figsize=(5.6, 6.4))
    for _, r in df.iterrows():
        col = ORANGE if r.use == "city" else BLUE
        ch = r.rank_fill != r.rank_meter
        ax.plot([0, 1], [r.rank_fill, r.rank_meter], color=col, lw=2.0 if ch else 0.8, alpha=1 if ch else 0.5)
        ax.text(-0.04, r.rank_fill, f"{r.car} {r.fill_kmpl:.2f}", ha="right", va="center", fontsize=8)
        ax.text(1.04, r.rank_meter, f"{r.meter_kmpl:.1f} {r.car}", ha="left", va="center", fontsize=8)
    ax.set_ylim(20.8, 0.2); ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["給油から出した燃費の順", "計器の燃費の順"])
    ax.set_yticks([1, 5, 10, 15, 20]); ax.set_ylabel("良い順（1位が上）")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("2つの順で、太い線の車の順位が動いた（最初の20台）")
    save(fig, "a1599_rank_bump.png", SRC + "。橙＝街中の配送、青＝郊外の便")

    # 図3：190組のうち上下が逆になった組の割合（置き方ごと）
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["全車+5%", "+1〜+4%", "+1〜+8%", "+1〜+12%"]
    x = np.arange(4); w = 0.38
    for k, (eff, col, lab) in enumerate([((9.0, 15.0), BLUE, "本当の燃費が車ごとに9〜15km/L（共通の場）"),
                                          ((11.0, 13.0), ORANGE, "本当の燃費が11〜13km/L（差を小さく）")]):
        s = rob[(rob.eff_lo == eff[0])]
        ax.bar(x + (k - 0.5) * w, s.discordant_pct_mean, w, color=col, label=lab)
        for xi, v in zip(x, s.discordant_pct_mean):
            ax.text(xi + (k - 0.5) * w, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("計器の甘さ（車ごとに、この範囲から置く）"); ax.set_ylabel("上下が逆になった組の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("甘さの違いが大きいほど、計器の順は給油の順と食い違う")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1599_discordant_by_setting.png", SRC + "。20台の190組のうち。各400回の平均", y=-0.04)


if __name__ == "__main__":
    main()
