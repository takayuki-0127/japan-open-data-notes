"""1593 20台の燃費を、車ごとの1Lあたりの距離の平均で出すか、距離の合計÷燃料の合計で出すか（架空のデータ）

企画67の共通の場（a1593_fleet.py）の20台・1年の給油の記録から、車ごとの燃費（給油の記録：起点の満タンから最後の満タンまでの距離÷その間に入れた燃料）を出し、
①車ごとの燃費の平均、②20台の距離の合計÷燃料の合計、の2つを比べる。
差は「−（燃料と燃費の共分散）÷燃料の平均」の式（割合の平均と合計の割合の差）と照らす。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1593_fleet import CARS, CITY, K_TRUE, draw_driving, run_year

SEED = 1593
REPS = 1000
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費・使い方・満タンの誤差からの乱数、seed 1593）"
ASSIGN = {"等間隔（基本）": K_TRUE,
          "郊外の便に燃費の良い車": np.concatenate([np.linspace(9, 12, 12), np.linspace(12, 15, 8)]),
          "街中の配送に燃費の良い車": np.concatenate([np.linspace(12, 15, 12), np.linspace(9, 12, 8)])}
WARMS = [0.0, 0.05, 0.1]
GROUPS = {"20台": np.ones(20, bool), "街中の配送12台": CITY, "郊外の便8台": ~CITY}


def stats(o, mask):
    km, f = o["rec_km"][:, mask], o["rec_fuel"][:, mask]
    r = km / f
    mean = r.mean(1); pooled = km.sum(1) / f.sum(1)
    cov = ((f - f.mean(1, keepdims=True)) * (r - r.mean(1, keepdims=True))).mean(1)
    formula = -cov / f.mean(1)
    # 本当の1年の燃料の合計を、距離の合計÷それぞれの燃費で見込んだとき
    tkm, tf = o["true_km"][:, mask].sum(1), o["true_fuel"][:, mask].sum(1)
    return {"mean": mean, "pooled": pooled, "diff": mean - pooled, "formula": formula,
            "fuel_est_mean_ratio": (tkm / mean) / tf, "fuel_est_pooled_ratio": (tkm / pooled) / tf,
            "median_car": np.median(r, 1)}


def q(x):
    return float(np.median(x)), float(np.percentile(x, 10)), float(np.percentile(x, 90))


def main():
    rng = np.random.default_rng(SEED)
    drv = draw_driving(rng, REPS)
    base = run_year(drv, keep_rep0=True)

    # 車ごと
    r = base["rec_km"] / base["rec_fuel"]
    per = pd.DataFrame({"car": CARS, "use": np.where(CITY, "街中の配送", "郊外の便"), "true_kmpl_running": K_TRUE,
                        "rec_kmpl_median": np.median(r, 0), "true_kmpl_year_median": np.median(base["true_km"] / base["true_fuel"], 0),
                        "year_km_median": np.median(base["true_km"], 0), "year_fuel_l_median": np.median(base["true_fuel"], 0),
                        "warm_share_pct_median": np.median(100 * base["warm_fuel"] / base["true_fuel"], 0),
                        "fills_median": np.median(base["nfill"], 0)})
    per.round(4).to_csv(RES / "per_car.csv", index=False)

    rows = []
    for g, m in GROUPS.items():
        s = stats(base, m)
        md, lo, hi = q(s["diff"])
        rows.append({"group": g, "mean_kmpl": q(s["mean"])[0], "pooled_kmpl": q(s["pooled"])[0],
                     "diff_median": md, "diff_p10": lo, "diff_p90": hi,
                     "diff_pct_of_pooled_median": float(np.median(100 * s["diff"] / s["pooled"])),
                     "max_abs_formula_gap": float(np.abs(s["diff"] - s["formula"]).max()),
                     "fuel_est_by_mean_ratio_median": float(np.median(s["fuel_est_mean_ratio"])),
                     "fuel_est_by_pooled_ratio_median": float(np.median(s["fuel_est_pooled_ratio"])),
                     "median_car_kmpl": q(s["median_car"])[0],
                     "share_mean_above_pooled_pct": float(100 * (s["diff"] > 0).mean())})
    summ = pd.DataFrame(rows)
    summ.round(4).to_csv(RES / "summary_base.csv", index=False)

    # 確かめ：燃費の置き方×暖まるまでの燃料
    sens = []
    for an, k in ASSIGN.items():
        for w in WARMS:
            o = run_year(drv, k=k, warm=w)
            s = stats(o, GROUPS["20台"])
            sc, ss = stats(o, CITY), stats(o, ~CITY)
            sens.append({"assign": an, "warm_l": w, "mean_kmpl": q(s["mean"])[0], "pooled_kmpl": q(s["pooled"])[0],
                         "diff_median": q(s["diff"])[0], "diff_pct_of_pooled_median": float(np.median(100 * s["diff"] / s["pooled"])),
                         "fuel_est_by_mean_ratio_median": float(np.median(s["fuel_est_mean_ratio"])),
                         "city_diff_median": q(sc["diff"])[0], "suburb_diff_median": q(ss["diff"])[0],
                         "max_abs_formula_gap": float(np.abs(s["diff"] - s["formula"]).max())})
    sdf = pd.DataFrame(sens)
    sdf.round(4).to_csv(RES / "sensitivity.csv", index=False)

    # 記録の燃費と本当の1年の燃費の差（満タンの誤差）
    gap = r - base["true_km"] / base["true_fuel"]
    main = {"setup": {"cars": 20, "city_cars": 12, "suburb_cars": 8, "days": 250, "reps": REPS, "warm_l": 0.05,
                      "true_kmpl_city": [round(float(v), 4) for v in K_TRUE[:12]],
                      "true_kmpl_suburb": [round(float(v), 4) for v in K_TRUE[12:]], "seed": SEED},
            "base": {row["group"]: {k: v for k, v in row.items() if k != "group"} for row in rows},
            "fills_per_car_median_range": [float(per.fills_median.min()), float(per.fills_median.max())],
            "fills_city_median_range": [float(per.fills_median[CITY].min()), float(per.fills_median[CITY].max())],
            "fills_suburb_median_range": [float(per.fills_median[~CITY].min()), float(per.fills_median[~CITY].max())],
            "rec_minus_true_year_kmpl_abs_p99": float(np.percentile(np.abs(gap), 99)),
            "fuel_share_suburb_pct_median": float(np.median(100 * base["true_fuel"][:, ~CITY].sum(1) / base["true_fuel"].sum(1))),
            "km_share_suburb_pct_median": float(np.median(100 * base["true_km"][:, ~CITY].sum(1) / base["true_km"].sum(1))),
            "sensitivity_diff_range": [float(sdf.diff_median.min()), float(sdf.diff_median.max())],
            "sensitivity_diff_pct_range": [float(sdf.diff_pct_of_pooled_median.min()), float(sdf.diff_pct_of_pooled_median.max())],
            "sensitivity_city_diff_range": [float(sdf.city_diff_median.min()), float(sdf.city_diff_median.max())],
            "sensitivity_suburb_diff_range": [float(sdf.suburb_diff_median.min()), float(sdf.suburb_diff_median.max())],
            "sensitivity_max_abs_formula_gap": float(sdf.max_abs_formula_gap.max())}

    def rnd(x, k=4):
        if isinstance(x, dict):
            return {kk: rnd(v, k) for kk, v in x.items()}
        if isinstance(x, list):
            return [rnd(v, k) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(f"{float(x):.4g}") if abs(x) < 1e-3 and x != 0 else round(float(x), k)
        return x
    with open(RES / "a1593_main.json", "w", encoding="utf-8") as f:
        json.dump(rnd(main), f, ensure_ascii=False, indent=1)

    # データ
    pd.DataFrame({"car": CARS, "use": np.where(CITY, "街中の配送", "郊外の便"), "true_kmpl_running": np.round(K_TRUE, 4),
                  "start_odometer_km": base["start_odo_rep0"].astype(int)}).to_csv(DATA / "cars.csv", index=False)
    pd.DataFrame(base["records"], columns=["car", "fill_no", "day", "odometer_km", "fuel_l"]).sort_values(
        ["car", "fill_no"]).to_csv(DATA / "fills_rep1.csv", index=False)

    # 図1：車ごとの燃費（記録、中央値）と2つのまとめ方
    b = rows[0]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cols = [ORANGE if c else BLUE for c in CITY]
    ax.bar(range(20), per.rec_kmpl_median, color=cols)
    ax.axhline(b["mean_kmpl"], color=INK, lw=1.2, ls="--")
    ax.axhline(b["pooled_kmpl"], color=GREEN, lw=1.2, ls=":")
    ax.plot([], [], color=INK, lw=1.2, ls="--", label=f"車ごとの燃費の平均 {b['mean_kmpl']:.4f}")
    ax.plot([], [], color=GREEN, lw=1.2, ls=":", label=f"20台の距離の合計÷燃料の合計 {b['pooled_kmpl']:.4f}")
    ax.set_xticks(range(20)); ax.set_xticklabels(CARS)
    ax.set_ylim(0, 17); ax.set_ylabel("給油の記録から出した燃費（km/L、中央値）")
    ax.bar([0], [0], color=ORANGE, label="街中の配送（A〜L）"); ax.bar([0], [0], color=BLUE, label="郊外の便（M〜T）")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("20台の燃費と2つのまとめ方（1,000回の中央値）")
    save(fig, "a1593_per_car.png", SRC)

    # 図2：1年の燃料と燃費（重み）
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(per.rec_kmpl_median[CITY], per.year_fuel_l_median[CITY], color=ORANGE, label="街中の配送（A〜L）")
    ax.scatter(per.rec_kmpl_median[~CITY], per.year_fuel_l_median[~CITY], color=BLUE, label="郊外の便（M〜T）")
    for i, c in enumerate(CARS):
        ax.text(per.rec_kmpl_median[i] + 0.08, per.year_fuel_l_median[i] + 60, c, fontsize=8)
    ax.set_xlim(7.5, 16); ax.set_ylim(0, per.year_fuel_l_median.max() * 1.12)
    ax.set_xlabel("給油の記録から出した燃費（km/L、中央値）"); ax.set_ylabel("1年の燃料（L、中央値）")
    ax.set_title("合計÷合計では、燃料を多く使う郊外の便の8台が強く効く")
    ax.legend(fontsize=9, loc="upper right")
    save(fig, "a1593_fuel_weight.png", SRC)

    # 図3：確かめ（差）
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labs = [f"{a}\n暖まる分{w:g}L" for a in ASSIGN for w in WARMS]
    vals = sdf.diff_median.values
    ax.barh(range(len(vals)), vals, color=[BLUE if v >= 0 else ORANGE for v in vals])
    for i, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.4f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.8)
    lim = np.abs(vals).max() * 1.5
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("車ごとの平均 − 合計÷合計（km/L、1,000回の中央値）")
    ax.set_title("差の向きと大きさは、どの車に良い燃費を置くかで変わる（9通り）")
    save(fig, "a1593_sensitivity.png", SRC)


if __name__ == "__main__":
    main()
