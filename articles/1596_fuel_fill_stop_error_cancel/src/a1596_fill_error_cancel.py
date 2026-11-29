"""A1596 満タンで止まる量の誤差（1回 標準偏差0.6L）で、給油ごとの燃費は1回ずつどれだけ上下し、
何回分の給油をまとめて割ると、その誤差はどこまで消えるのか

共通の場（企画67）：fleet.py のとおり。車20台（A〜T）の1年（250日）を、車はそのままで300回作り直す。
給油ごとの燃費＝（今回のメーター−前回のメーター）÷今回の給油の量。本当＝その区間の本当の距離÷本当の燃料。
k回まとめる：1年の給油を初めから k 区間ずつに分け、距離の合計÷給油の量の合計で割る。
比べ（仮の作り）：誤差が打ち消し合わず、区間ごとに別々に入ると置いたとき（区間ごとに標準偏差 0.6×√2 L を足す）。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import fleet

SEED = 1596
REPS = 300
GRID_REPS = 100
KS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費と乱数、seed 1596）"


def block_err(km, fuel_rec, fuel_true, km_true, k):
    n = len(km) // k
    if n == 0:
        return np.array([])
    s = lambda a: a[: n * k].reshape(n, k).sum(1)
    return (s(km) / s(fuel_rec)) / (s(km_true) / s(fuel_true)) - 1


def run(rng, cars, reps, ks, fill_sd=0.6, thr=(9.0, 13.5), km_unit=1, keep_first=False):
    out = {k: {"rec": [], "fill": [], "round": [], "ind": []} for k in ks}
    year, lag, per_fill, first = [], [], [], None
    for r in range(reps):
        res, km, st, fuel = fleet.fleet_year(rng, cars, fill_sd=fill_sd, thr=thr, km_unit=km_unit)
        if r == 0:
            first = res
        for i, f in enumerate(res):
            dk = np.diff(f["odo"]); dx = np.diff(f["x"]); du = np.diff(f["u"]); a = f["amt"][1:]
            ind = du + fill_sd * np.sqrt(2) * rng.standard_normal(len(du))
            for k in ks:
                out[k]["rec"].append(block_err(dk, a, du, dx, k))
                out[k]["fill"].append(block_err(dx, a, du, dx, k))
                out[k]["round"].append(block_err(dk, du, du, dx, k))
                out[k]["ind"].append(block_err(dx, ind, du, dx, k))
            e = (dk / a) / (dx / du) - 1
            per_fill.append(pd.DataFrame({"car": cars["id"][i], "group": cars["group"][i], "err": e}))
            ef = (dx / a) / (dx / du) - 1
            lag.append(np.c_[ef[:-1], ef[1:]])
            year.append((cars["id"][i], cars["group"][i], len(dx), (dk.sum() / a.sum()) / (dx.sum() / du.sum()) - 1))
    for k in ks:
        for m in out[k]:
            out[k][m] = np.concatenate(out[k][m])
    return out, pd.DataFrame(year, columns=["car", "group", "n", "err"]), np.concatenate(lag), pd.concat(per_fill), first


def sd(a):
    return float(np.std(a) * 100)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars = fleet.make_cars(rng)
    out, year, lag, pf, first = run(rng, cars, REPS, KS)

    rows = []
    for k in KS:
        o = out[k]
        rows.append({"k": k, "blocks": len(o["rec"]), "sd_rec_pct": round(sd(o["rec"]), 3),
                     "sd_fill_only_pct": round(sd(o["fill"]), 3), "sd_round_only_pct": round(sd(o["round"]), 4),
                     "sd_independent_pct": round(sd(o["ind"]), 3),
                     "p95_abs_rec_pct": round(float(np.percentile(np.abs(o["rec"]), 95) * 100), 3),
                     "ratio_to_k1": round(sd(o["rec"]) / sd(out[1]["rec"]), 4)})
    byk = pd.DataFrame(rows)
    byk.to_csv(RES / "by_k.csv", index=False)

    e1 = out[1]["rec"]
    sd1 = sd(e1)
    # 実際に k 回まとめた値で、標準偏差が 1%・0.5% を下回る最初の k（KS の中で）
    first_k = lambda lim: next((int(r.k) for r in byk.itertuples() if r.sd_rec_pct < lim), None)

    yr = year.groupby("group")["err"].agg(lambda a: float(np.std(a) * 100)).round(4).to_dict()
    yr_n = year.groupby("group")["n"].mean().round(1).to_dict()
    yr_n_rng = year.groupby("group")["n"].agg(["min", "max"]).astype(int).to_dict("index")
    pf_g = pf.groupby("group")["err"].agg(lambda a: float(np.std(a) * 100)).round(3).to_dict()

    # 車ごと（1年目、300回の平均）
    bycar = pf.groupby(["car", "group"])["err"].agg(sd_pct=lambda a: float(np.std(a) * 100)).reset_index()
    bycar["true_eff_set"] = [cars["eff"][cars["id"].index(c)] for c in bycar["car"]]
    bycar["fills_per_year_mean"] = [float(year[year.car == c]["n"].mean()) for c in bycar["car"]]
    bycar["year_err_sd_pct"] = [float(np.std(year[year.car == c]["err"]) * 100) for c in bycar["car"]]
    bycar = bycar.round(4)
    bycar.to_csv(RES / "by_car.csv", index=False)

    # 確かめ：誤差の大きさ×給油の区切り×距離の単位の12通り
    grid = []
    for sdv in [0.3, 0.6, 1.2]:
        for tname, thr in [("4分の1", (9.0, 13.5)), ("2分の1", (20.25, 24.75))]:
            for unit in [1, 10]:
                o, y, _, _, _ = run(rng, cars, GRID_REPS, [1, 6], fill_sd=sdv, thr=thr, km_unit=unit)
                grid.append({"fill_sd_L": sdv, "refill_at": tname, "km_unit": unit,
                             "fills_per_year_city": round(float(y[y.group == "街中"]["n"].mean()), 1),
                             "fills_per_year_suburb": round(float(y[y.group == "郊外"]["n"].mean()), 1),
                             "sd_k1_pct": round(sd(o[1]["rec"]), 3), "sd_k6_pct": round(sd(o[6]["rec"]), 3),
                             "ratio_k1_over_k6": round(sd(o[1]["rec"]) / sd(o[6]["rec"]), 3),
                             "year_sd_city_pct": round(float(np.std(y[y.group == "街中"]["err"]) * 100), 4),
                             "year_sd_suburb_pct": round(float(np.std(y[y.group == "郊外"]["err"]) * 100), 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # データ：1回目の記録
    recs = []
    for i, f in enumerate(first):
        for j in range(len(f["x"])):
            recs.append({"car": cars["id"][i], "group": cars["group"][i], "fill_no": j, "odometer_km": int(f["odo"][j]),
                         "fill_L": None if j == 0 else float(f["amt"][j]),
                         "true_km_since_prev": None if j == 0 else round(float(f["x"][j] - f["x"][j - 1]), 3),
                         "true_fuel_since_prev_L": None if j == 0 else round(float(f["u"][j] - f["u"][j - 1]), 3)})
    pd.DataFrame(recs).to_csv(DATA / "fill_records_year1.csv", index=False)
    pd.DataFrame({"car": cars["id"], "group": cars["group"], "true_eff_warm_km_per_L": cars["eff"],
                  "odometer_start_km": cars["odo0"]}).to_csv(DATA / "cars.csv", index=False)

    # 図1：1台の1年（街中のうち、給油の回数が中ほどの車）
    ci = 7  # H
    f = first[ci]
    dk = np.diff(f["odo"]); dx = np.diff(f["x"]); du = np.diff(f["u"]); a = f["amt"][1:]
    rec_e = dk / a; tru_e = dx / du
    n6 = len(dk) // 6
    b6 = dk[: n6 * 6].reshape(n6, 6).sum(1) / a[: n6 * 6].reshape(n6, 6).sum(1)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = np.arange(1, len(dk) + 1)
    ax.plot(xs, rec_e, color=BLUE, marker="o", ms=3.5, lw=1.2, label="給油ごとの燃費（記録から）")
    ax.plot(xs, tru_e, color=GRAY, lw=1.5, label="その区間の本当の燃費")
    for b in range(n6):
        ax.hlines(b6[b], b * 6 + 0.6, b * 6 + 6.4, color=ORANGE, lw=2.4, label="6回分をまとめて割った燃費" if b == 0 else None)
    ax.set_xlabel("その年の何回目の給油か"); ax.set_ylabel("1Lあたりの距離（km/L）")
    ax.set_title(f"車{cars['id'][ci]}（街中の配送）の1年：給油ごとの燃費は本当の値の上下に振れる")
    ax.set_ylim(rec_e.min() - 0.45, rec_e.max() + 0.1)
    ax.legend(fontsize=8.5, loc="lower center", frameon=False, ncol=3)
    save(fig, "a1596_one_car_zigzag.png", SRC)

    # 図2：まとめる回数と誤差の標準偏差（両方の目盛りを対数）
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(byk.k, byk.sd_rec_pct, color=BLUE, marker="o", lw=2, label="記録どおり（満タンの誤差は打ち消し合う）")
    ax.plot(byk.k, byk.sd_independent_pct, color=ORANGE, marker="s", lw=1.6, label="比べ：誤差が区間ごとに別々に入ると置いた仮の作り")
    ax.plot(byk.k, sd1 / byk.k, color=GRAY, ls="--", lw=1.2, label="1回の値÷まとめた回数")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    yt = [0.1, 0.2, 0.5, 1, 2]
    ax.set_yticks(yt); ax.set_yticklabels([str(v) for v in yt]); ax.minorticks_off()
    ax.set_xlabel("まとめて割った給油の回数（対数の目盛り）"); ax.set_ylabel("燃費のずれの標準偏差（%、対数の目盛り）")
    ax.set_title("まとめた回数に比例して縮む（別々に入る誤差なら回数の平方根でしか縮まない）")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    save(fig, "a1596_sd_by_k.png", SRC)

    # 図3：12通り
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    lab = [f"誤差{r.fill_sd_L}L\n残り{r.refill_at}\n{r.km_unit}km単位" for r in grid.itertuples()]
    xx = np.arange(len(grid))
    ax.bar(xx - 0.2, grid.sd_k1_pct, 0.4, color=BLUE, label="給油ごと（1回）")
    ax.bar(xx + 0.2, grid.sd_k6_pct, 0.4, color=ORANGE, label="6回分をまとめる")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylim(0, None)
    ax.set_ylabel("燃費のずれの標準偏差（%）")
    ax.set_title("満タンの誤差・給油する残り・距離の単位を変えた12通り（各100回）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1596_grid_k1_k6.png", SRC)

    lagc = float(np.corrcoef(lag[:, 0], lag[:, 1])[0, 1])
    out_json = {
        "reps": REPS, "cars": 20,
        "fills_per_year_mean": yr_n, "fills_per_year_range": yr_n_rng,
        "true_eff_set_range": [float(cars["eff"].min()), float(cars["eff"].max())],
        "per_fill": {"sd_pct": round(sd1, 3), "sd_pct_by_group": pf_g,
                     "p5_pct": round(float(np.percentile(e1, 5) * 100), 3), "p95_pct": round(float(np.percentile(e1, 95) * 100), 3),
                     "max_abs_pct": round(float(np.abs(e1).max() * 100), 3),
                     "share_over_5pct": round(float((np.abs(e1) > 0.05).mean() * 100), 3),
                     "sd_fill_only_pct": float(byk.sd_fill_only_pct[0]), "sd_round_only_pct": float(byk.sd_round_only_pct[0]),
                     "lag1_corr_fill_only": round(lagc, 4),
                     "mean_fill_L": round(float(np.nanmean(np.concatenate([fi["amt"][1:] for fi in first]))), 2)},
        "formula_sd_fill_pct_note": "0.6×√2÷平均の給油の量",
        "formula_sd_fill_pct": round(0.6 * np.sqrt(2) / float(np.nanmean(np.concatenate([fi["amt"][1:] for fi in first]))) * 100, 3),
        "first_k_sd_below_1pct": first_k(1.0), "first_k_sd_below_0_5pct": first_k(0.5),
        "k6_sd_pct": float(byk[byk.k == 6].sd_rec_pct.iloc[0]), "k6_independent_sd_pct": float(byk[byk.k == 6].sd_independent_pct.iloc[0]),
        "k30_sd_pct": float(byk[byk.k == 30].sd_rec_pct.iloc[0]), "k30_independent_sd_pct": float(byk[byk.k == 30].sd_independent_pct.iloc[0]),
        "year_err_sd_pct_by_group": yr,
        "example_car": {"car": cars["id"][ci], "true_eff_set": float(cars["eff"][ci]),
                        "per_fill_min": round(float(rec_e.min()), 2), "per_fill_max": round(float(rec_e.max()), 2),
                        "block6_min": round(float(b6.min()), 2), "block6_max": round(float(b6.max()), 2),
                        "true_interval_min": round(float(tru_e.min()), 2), "true_interval_max": round(float(tru_e.max()), 2),
                        "fills": int(len(dk))},
        "grid_summary": {"sd_k1_range": [float(grid.sd_k1_pct.min()), float(grid.sd_k1_pct.max())],
                         "sd_k6_range": [float(grid.sd_k6_pct.min()), float(grid.sd_k6_pct.max())],
                         "ratio_k1_over_k6_range": [float(grid.ratio_k1_over_k6.min()), float(grid.ratio_k1_over_k6.max())]},
    }
    with open(RES / "a1596_main.json", "w", encoding="utf-8") as fo:
        json.dump(out_json, fo, ensure_ascii=False, indent=1)
    print(json.dumps(out_json, ensure_ascii=False, indent=1))
    print(byk.to_string()); print(grid.to_string())
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
