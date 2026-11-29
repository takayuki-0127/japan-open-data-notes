"""A1597 1回の給油の記録が抜けると、次の燃費は2回分の距離を1回分の燃料で割ってどれだけ高く出て、
1年の燃費はどれだけ良く見えるのか

共通の場（企画67）：fleet.py のとおり。車20台（A〜T）の1年（250日）を、車はそのままで300回作り直す。
抜け：給油は実際にあったが、その回のメーターと給油の量の記録が両方とも残らない。
  基本は車ごとに1回（記録を始めた日と1年の最後の給油を除く回から、でたらめに選ぶ）。
  確かめ：車ごとに1・2・3・5回、給油ごとに 1・2・5・10・20% の割合でたまたま抜ける。
1年の燃費＝（最後の給油のメーター−記録を始めた日のメーター）÷記録に残った給油の量の合計。
本当＝同じ区間の本当の距離÷本当の燃料。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import fleet

SEED = 1597
REPS = 300
GRID_REPS = 100
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費と乱数、seed 1597）"


def evaluate(f, keep):
    """keep：残った給油の印（0番目と最後は必ず残す）。戻り値：記録の給油ごとの燃費、本当の比、1年のずれ など"""
    idx = np.flatnonzero(keep)
    odo = f["odo"][idx]; x = f["x"][idx]; u = f["u"][idx]
    amt = f["amt"][idx][1:]
    dk = np.diff(odo); dx = np.diff(x); du = np.diff(u)
    gap = np.diff(idx)  # 1＝抜けなし、2＝1回抜けた区間
    econ = dk / amt
    ratio = econ / (dx / du)
    year_rec = dk.sum() / amt.sum()
    year_true = dx.sum() / du.sum()
    return econ, ratio, gap, year_rec / year_true - 1, dk, amt, dx, du


def run(rng, cars, reps, mode, val, thr=(9.0, 13.5), fill_sd=0.6, first_out=False):
    rows, spikes, first = [], [], None
    for r in range(reps):
        res, km, st, fuel = fleet.fleet_year(rng, cars, thr=thr, fill_sd=fill_sd)
        if r == 0:
            first = res
        for i, f in enumerate(res):
            n = len(f["x"]) - 1
            keep = np.ones(n + 1, bool)
            if mode == "count" and val > 0:
                keep[rng.choice(np.arange(1, n), val, replace=False)] = False
            elif mode == "rate" and val > 0:
                keep[1:n] = rng.random(n - 1) >= val
            miss = int((~keep).sum())
            econ, ratio, gap, yerr, dk, amt, dx, du = evaluate(f, keep)
            sp = gap > 1
            # 山の回を除いて割った1年（山の区間の距離と燃料をどちらも外す）
            ok = ~sp
            yerr_ex = (dk[ok].sum() / amt[ok].sum()) / (dx.sum() / du.sum()) - 1 if sp.any() else yerr
            med = np.median(econ[ok])
            for j in np.flatnonzero(sp):
                spikes.append({"group": cars["group"][i], "gap": int(gap[j]), "ratio_true": ratio[j], "ratio_med": econ[j] / med,
                               "fuel_missing_share": 1 - amt[j] / du[j]})
            miss_fuel = (du.sum() - amt.sum()) / du.sum()  # 記録から抜けた燃料の割合（満タンの誤差を除けば抜けた回の給油の量）
            rows.append({"rep": r, "car": cars["id"][i], "group": cars["group"][i], "fills": n, "missing": miss,
                         "missing_share": miss / n, "year_err": yerr, "year_err_excl_spike": yerr_ex,
                         "approx": miss / (n - miss) if n > miss else np.nan, "fuel_missing_share": miss_fuel})
    return pd.DataFrame(rows), pd.DataFrame(spikes), first


def pct(a, q):
    return round(float(np.percentile(a, q) * 100), 3)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars = fleet.make_cars(rng)

    base, spk, first = run(rng, cars, REPS, "count", 1)
    ctrl, _, _ = run(rng, cars, REPS, "count", 0)

    g = base.groupby("group")
    by_group = {k: {"fills_mean": round(float(v.fills.mean()), 1),
                    "year_err_mean_pct": round(float(v.year_err.mean() * 100), 3),
                    "year_err_p5_pct": pct(v.year_err, 5), "year_err_p95_pct": pct(v.year_err, 95),
                    "approx_1_over_n_minus_1_mean_pct": round(float(v.approx.mean() * 100), 3),
                    "year_err_excl_spike_mean_pct": round(float(v.year_err_excl_spike.mean() * 100), 4),
                    "year_err_excl_spike_sd_pct": round(float(v.year_err_excl_spike.std() * 100), 4)} for k, v in g}
    ctrl_g = {k: {"year_err_mean_pct": round(float(v.year_err.mean() * 100), 4), "year_err_sd_pct": round(float(v.year_err.std() * 100), 4)}
              for k, v in ctrl.groupby("group")}

    # 車ごと
    bycar = base.groupby(["car", "group"]).agg(fills_mean=("fills", "mean"), year_err_mean_pct=("year_err", "mean"),
                                               approx_mean_pct=("approx", "mean")).reset_index()
    bycar["year_err_mean_pct"] *= 100; bycar["approx_mean_pct"] *= 100
    bycar["true_eff_set"] = [cars["eff"][cars["id"].index(c)] for c in bycar.car]
    bycar = bycar.round(4)
    bycar.to_csv(RES / "by_car.csv", index=False)

    # 抜けた回数・割合を変える
    rows = []
    for mode, vals in [("count", [1, 2, 3, 5]), ("rate", [0.01, 0.02, 0.05, 0.1, 0.2])]:
        for v in vals:
            d, s, _ = run(rng, cars, GRID_REPS, mode, v)
            for grp, dd in d.groupby("group"):
                rows.append({"mode": "車ごとの回数" if mode == "count" else "給油ごとの割合", "value": v, "group": grp,
                             "missing_share_mean_pct": round(float(dd.missing_share.mean() * 100), 3),
                             "year_err_mean_pct": round(float(dd.year_err.mean() * 100), 3),
                             "approx_mean_pct": round(float(dd.approx.mean() * 100), 3),
                             "year_err_over_missing_share": round(float(dd.year_err.mean() / dd.missing_share.mean()), 4)})
    vary = pd.DataFrame(rows)

    # 給油ごとに5%の割合で抜けるとき（図2と山の大きさ）
    d5, s5, _ = run(rng, cars, GRID_REPS, "rate", 0.05)
    vary.to_csv(RES / "vary_missing.csv", index=False)

    # 確かめ：給油する残り×満タンの誤差（車ごとに1回抜け）
    grid = []
    for tname, thr in [("4分の1", (9.0, 13.5)), ("2分の1", (20.25, 24.75))]:
        for sdv in [0.3, 0.6, 1.2]:
            d, s, _ = run(rng, cars, GRID_REPS, "count", 1, thr=thr, fill_sd=sdv)
            grid.append({"refill_at": tname, "fill_sd_L": sdv,
                         "fills_city": round(float(d[d.group == "街中"].fills.mean()), 1),
                         "fills_suburb": round(float(d[d.group == "郊外"].fills.mean()), 1),
                         "year_err_city_pct": round(float(d[d.group == "街中"].year_err.mean() * 100), 3),
                         "year_err_suburb_pct": round(float(d[d.group == "郊外"].year_err.mean() * 100), 3),
                         "spike_ratio_true_mean": round(float(s.ratio_true.mean()), 4),
                         "spike_ratio_true_min": round(float(s.ratio_true.min()), 4),
                         "spike_over_median_min": round(float(s.ratio_med.min()), 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # データ：1回目の車H（抜けなし・1回抜け）
    ci = 7
    f = first[ci]
    n = len(f["x"]) - 1
    lost = n // 2
    recs = []
    for j in range(n + 1):
        recs.append({"car": cars["id"][ci], "fill_no": j, "odometer_km": int(f["odo"][j]),
                     "fill_L": None if j == 0 else float(f["amt"][j]), "lost_in_example": j == lost})
    pd.DataFrame(recs).to_csv(DATA / "car_H_year1_fills.csv", index=False)
    pd.DataFrame({"car": cars["id"], "group": cars["group"], "true_eff_warm_km_per_L": cars["eff"],
                  "odometer_start_km": cars["odo0"]}).to_csv(DATA / "cars.csv", index=False)

    keep_all = np.ones(n + 1, bool)
    keep_one = keep_all.copy(); keep_one[lost] = False
    e_all, *_ = evaluate(f, keep_all)
    e_one, r_one, gap_one, yerr_one, *_ = evaluate(f, keep_one)
    _, _, _, yerr_all, *_ = evaluate(f, keep_all)

    # 図1：車Hの1年、1回抜け
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(np.arange(1, n + 1), e_all, color=GRAY, marker="o", ms=3, lw=1.2, label="抜けのない記録")
    xs_one = np.flatnonzero(keep_one)[1:]
    ax.plot(xs_one, e_one, color=BLUE, marker="o", ms=3.5, lw=1.4, label=f"{lost}回目の給油の記録が抜けた記録")
    js = int(np.flatnonzero(gap_one > 1)[0])
    ax.annotate(f"{e_one[js]:.2f}km/L\n（2回分の距離÷1回分の燃料）", (xs_one[js], e_one[js]), xytext=(xs_one[js] + 3, e_one[js] - 3),
                fontsize=9, arrowprops=dict(arrowstyle="->", color=INK))
    ax.set_ylim(0, None)
    ax.set_xlabel("その年の何回目の給油か"); ax.set_ylabel("給油ごとの燃費（km/L）")
    ax.set_title(f"車{cars['id'][ci]}（街中の配送）：抜けた次の回にだけ大きな山ができる")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    save(fig, "a1597_spike_one_car.png", SRC)

    # 図2：抜けた割合と1年の燃費のずれ（給油ごとに5%の割合で抜ける、車×100年）
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for grp, col in [("街中", BLUE), ("郊外", ORANGE)]:
        dd = d5[d5.group == grp]
        ax.scatter(dd.missing_share * 100, dd.year_err * 100, s=7, alpha=0.35, color=col, label=f"{grp}（車×1年）")
    xx = np.linspace(0, d5.missing_share.max(), 50)
    ax.plot(xx * 100, xx / (1 - xx) * 100, color=INK, lw=1.2, ls="--", label="抜けた割合÷（1−抜けた割合）")
    ax.set_xlim(0, None); ax.set_ylim(None, None)
    ax.set_xlabel("その年の給油のうち、記録が抜けた割合（%）"); ax.set_ylabel("1年の燃費が良く出た分（%）")
    ax.set_title("1年の燃費のずれは、抜けた割合でほぼ決まる（給油ごとに5%で抜ける）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a1597_year_err_vs_share.png", SRC)

    # 図3：車ごと（1回抜け）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    cols = [BLUE if gg == "街中" else ORANGE for gg in bycar.group]
    ax.bar(bycar.car, bycar.year_err_mean_pct, color=cols)
    ax.scatter(bycar.car, bycar.approx_mean_pct, color=INK, marker="_", s=180, zorder=3, label="1÷（給油の回数−1）")
    ax.set_ylim(0, None)
    ax.set_ylabel("1年の燃費が良く出た分（%、300回の平均）")
    ax.set_title("車ごとに1回抜けたとき：給油の回数の少ない車ほど大きくずれる\n（青は街中の配送、橙は郊外の便）", fontsize=12)
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1597_by_car.png", SRC)

    vr = vary[vary["mode"] == "給油ごとの割合"]
    out = {
        "reps": REPS,
        "fills_per_year_mean": {k: v["fills_mean"] for k, v in by_group.items()},
        "spike_one_missing": {"ratio_to_true_mean": round(float(spk.ratio_true.mean()), 4),
                              "ratio_to_true_p5": round(float(np.percentile(spk.ratio_true, 5)), 4),
                              "ratio_to_true_p95": round(float(np.percentile(spk.ratio_true, 95)), 4),
                              "ratio_to_car_median_mean": round(float(spk.ratio_med.mean()), 4),
                              "ratio_to_car_median_min": round(float(spk.ratio_med.min()), 4),
                              "share_over_1_5x_median_pct": round(float((spk.ratio_med > 1.5).mean() * 100), 3),
                              "fuel_not_in_record_share_mean_pct": round(float(spk.fuel_missing_share.mean() * 100), 3)},
        "year_one_missing_by_group": by_group,
        "year_no_missing_by_group": ctrl_g,
        "vary_rate": vr[["value", "group", "missing_share_mean_pct", "year_err_mean_pct", "year_err_over_missing_share"]].to_dict("records"),
        "rate5_fleet": {"spikes_gap2_pct": round(float((s5.gap == 2).mean() * 100), 3), "spikes_gap3plus_pct": round(float((s5.gap >= 3).mean() * 100), 3),
                        "gap3_ratio_true_mean": round(float(s5[s5.gap == 3].ratio_true.mean()), 4) if (s5.gap == 3).any() else None,
                        "year_err_vs_share_corr": round(float(np.corrcoef(d5.missing_share, d5.year_err)[0, 1]), 4)},
        "example_car": {"car": cars["id"][ci], "fills": int(n), "lost_fill_no": int(lost), "spike_km_per_L": round(float(e_one[js]), 2),
                        "median_other_km_per_L": round(float(np.median(np.delete(e_one, js))), 2),
                        "year_err_pct": round(float(yerr_one * 100), 3), "year_err_no_missing_pct": round(float(yerr_all * 100), 4)},
        "grid_summary": {"year_err_city_range": [float(grid.year_err_city_pct.min()), float(grid.year_err_city_pct.max())],
                         "year_err_suburb_range": [float(grid.year_err_suburb_pct.min()), float(grid.year_err_suburb_pct.max())],
                         "spike_ratio_mean_range": [float(grid.spike_ratio_true_mean.min()), float(grid.spike_ratio_true_mean.max())],
                         "spike_over_median_min": float(grid.spike_over_median_min.min())},
    }
    with open(RES / "a1597_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(vary.to_string()); print(grid.to_string()); print(bycar.to_string())
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
