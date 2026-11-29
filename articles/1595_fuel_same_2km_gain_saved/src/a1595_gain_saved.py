"""1595 1Lあたりの距離が同じ2km良くなっても、燃費の悪い車と良い車とで減る燃料はどれだけ違うか（架空のデータ）

①式どおり：同じ距離 d を走るときの燃料は d÷燃費。燃費が x→x+2 になると、減る燃料は d×2÷(x(x+2))。燃費が1.1倍になると、燃料は 1−1÷1.1＝9.0909% 減る。
②企画67の共通の場（a1595_fleet.py）の20台・1年で、本当の燃費（暖まってから走るときの1Lあたりの距離）を車ごとに+2km/L・1.1倍にして、
  同じ走り方（距離・走り出しの回数・満タンの誤差を同じ乱数で）の1年の燃料がどれだけ減るか、給油の記録の燃費がどれだけ上がって見えるかを数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1595_fleet import CARS, CITY, K_TRUE, draw_driving, run_year

SEED = 1595
REPS = 1000
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費・使い方・満タンの誤差からの乱数、seed 1595）"
D = 10000.0
FOCUS = ["A", "L", "M", "T"]


def main():
    # ① 式どおり
    frows = []
    for x in [9, 10, 11, 12, 13, 14, 15]:
        row = {"kmpl": x, "fuel_per_10000km_l": D / x}
        for g in [1, 2, 3]:
            row[f"saved_plus{g}_l"] = D / x - D / (x + g)
            row[f"saved_plus{g}_pct"] = 100 * (1 - x / (x + g))
        row["saved_x1.1_l"] = D / x - D / (1.1 * x)
        row["saved_x1.1_pct"] = 100 * (1 - 1 / 1.1)
        frows.append(row)
    fdf = pd.DataFrame(frows)
    fdf.round(4).to_csv(RES / "formula_per_10000km.csv", index=False)
    r9, r15 = fdf.iloc[0], fdf.iloc[-1]

    # ② 共通の場の20台
    rng = np.random.default_rng(SEED)
    drv = draw_driving(rng, REPS)
    runs = {}
    for w in [0.0, 0.05, 0.1]:
        for lab, k in [("基本", K_TRUE), ("+1km/L", K_TRUE + 1), ("+2km/L", K_TRUE + 2), ("+3km/L", K_TRUE + 3), ("1.1倍", K_TRUE * 1.1)]:
            runs[(w, lab)] = run_year(drv, k=k, warm=w, keep_rep0=(w == 0.05 and lab == "基本"))
    rows = []
    for w in [0.0, 0.05, 0.1]:
        b = runs[(w, "基本")]
        rb = b["rec_km"] / b["rec_fuel"]
        for lab in ["+1km/L", "+2km/L", "+3km/L", "1.1倍"]:
            o = runs[(w, lab)]
            ro = o["rec_km"] / o["rec_fuel"]
            saved = b["true_fuel"] - o["true_fuel"]
            for c in range(20):
                rows.append({"warm_l": w, "change": lab, "car": CARS[c], "use": "街中の配送" if CITY[c] else "郊外の便",
                             "true_kmpl_running": K_TRUE[c],
                             "year_km_median": float(np.median(b["true_km"][:, c])),
                             "year_fuel_before_l_median": float(np.median(b["true_fuel"][:, c])),
                             "saved_l_median": float(np.median(saved[:, c])),
                             "saved_pct_median": float(np.median(100 * saved[:, c] / b["true_fuel"][:, c])),
                             "saved_per_10000km_l_median": float(np.median(D * saved[:, c] / b["true_km"][:, c])),
                             "rec_kmpl_before_median": float(np.median(rb[:, c])), "rec_kmpl_after_median": float(np.median(ro[:, c])),
                             "rec_kmpl_gain_median": float(np.median(ro[:, c] - rb[:, c])),
                             "rec_kmpl_gain_pct_median": float(np.median(100 * (ro[:, c] / rb[:, c] - 1))),
                             "fuel_cut_from_rec_gain_pct_median": float(np.median(100 * (1 - rb[:, c] / ro[:, c])))})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "per_car_changes.csv", index=False)

    def g(w, lab, car, col):
        return float(df[(df.warm_l == w) & (df.change == lab) & (df.car == car)][col].iloc[0])

    base = {car: {col: g(0.05, "+2km/L", car, col) for col in ["true_kmpl_running", "year_km_median", "year_fuel_before_l_median",
                                                              "saved_l_median", "saved_pct_median", "saved_per_10000km_l_median",
                                                              "rec_kmpl_before_median", "rec_kmpl_after_median", "rec_kmpl_gain_median"]}
            for car in FOCUS}
    x11 = {car: {col: g(0.05, "1.1倍", car, col) for col in ["saved_pct_median", "rec_kmpl_gain_pct_median", "fuel_cut_from_rec_gain_pct_median"]}
           for car in FOCUS}
    # 確かめ：9km/Lの車÷15km/Lの車（同じ使い方どうし）の減る燃料の比
    sens = []
    for w in [0.0, 0.05, 0.1]:
        for lab in ["+1km/L", "+2km/L", "+3km/L", "1.1倍"]:
            s = {"warm_l": w, "change": lab}
            for a, bcar, nm in [("A", "L", "city"), ("M", "T", "suburb")]:
                s[f"{nm}_saved_ratio_9_over_15"] = g(w, lab, a, "saved_l_median") / g(w, lab, bcar, "saved_l_median")
                s[f"{nm}_saved_pct_9"] = g(w, lab, a, "saved_pct_median")
                s[f"{nm}_saved_pct_15"] = g(w, lab, bcar, "saved_pct_median")
                s[f"{nm}_rec_gain_9"] = g(w, lab, a, "rec_kmpl_gain_median")
                s[f"{nm}_rec_gain_15"] = g(w, lab, bcar, "rec_kmpl_gain_median")
            sub = df[(df.warm_l == w) & (df.change == lab)]
            s["all20_saved_pct_min"] = float(sub.saved_pct_median.min()); s["all20_saved_pct_max"] = float(sub.saved_pct_median.max())
            sens.append(s)
    sdf = pd.DataFrame(sens)
    sdf.round(4).to_csv(RES / "sensitivity.csv", index=False)

    s2 = sdf[sdf.change == "+2km/L"]
    s11 = sdf[sdf.change == "1.1倍"]
    sub11 = df[(df.change == "1.1倍")]
    main = {"setup": {"cars": 20, "days": 250, "reps": REPS, "warm_l": 0.05, "seed": SEED},
            "formula": {"per_10000km_9_to_11_l": float(r9.saved_plus2_l), "per_10000km_15_to_17_l": float(r15.saved_plus2_l),
                        "ratio_9_over_15": float(r9.saved_plus2_l / r15.saved_plus2_l),
                        "pct_9_to_11": float(r9.saved_plus2_pct), "pct_15_to_17": float(r15.saved_plus2_pct),
                        "pct_x1.1": float(100 * (1 - 1 / 1.1)), "kmpl_gain_needed_for_10pct_cut_pct": float(100 * (1 / 0.9 - 1))},
            "base_plus2": base, "base_x1.1": x11,
            "base_plus2_ratio_city_A_over_L": base["A"]["saved_l_median"] / base["L"]["saved_l_median"],
            "base_plus2_ratio_suburb_M_over_T": base["M"]["saved_l_median"] / base["T"]["saved_l_median"],
            "x1.1_saved_pct_city_range_warm005": [float(sub11[(sub11.warm_l == 0.05) & (sub11.use == "街中の配送")].saved_pct_median.min()),
                                                  float(sub11[(sub11.warm_l == 0.05) & (sub11.use == "街中の配送")].saved_pct_median.max())],
            "x1.1_saved_pct_suburb_range_warm005": [float(sub11[(sub11.warm_l == 0.05) & (sub11.use == "郊外の便")].saved_pct_median.min()),
                                                    float(sub11[(sub11.warm_l == 0.05) & (sub11.use == "郊外の便")].saved_pct_median.max())],
            "x1.1_saved_pct_all_range_all_warm": [float(sub11.saved_pct_median.min()), float(sub11.saved_pct_median.max())],
            "x1.1_fuel_cut_from_rec_gain_pct_range": [float(sub11.fuel_cut_from_rec_gain_pct_median.min()),
                                                      float(sub11.fuel_cut_from_rec_gain_pct_median.max())],
            "plus2_ratio_city_range_all_warm": [float(s2.city_saved_ratio_9_over_15.min()), float(s2.city_saved_ratio_9_over_15.max())],
            "plus2_ratio_suburb_range_all_warm": [float(s2.suburb_saved_ratio_9_over_15.min()), float(s2.suburb_saved_ratio_9_over_15.max())],
            "ratio_range_all_changes_all_warm": [float(min(sdf.city_saved_ratio_9_over_15.min(), sdf.suburb_saved_ratio_9_over_15.min())),
                                                 float(max(sdf.city_saved_ratio_9_over_15.max(), sdf.suburb_saved_ratio_9_over_15.max()))]}

    def rnd(x, k=4):
        if isinstance(x, dict):
            return {kk: rnd(v, k) for kk, v in x.items()}
        if isinstance(x, list):
            return [rnd(v, k) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), k)
        return x
    with open(RES / "a1595_main.json", "w", encoding="utf-8") as fo:
        json.dump(rnd(main), fo, ensure_ascii=False, indent=1)

    # データ
    b0 = runs[(0.05, "基本")]
    pd.DataFrame({"car": CARS, "use": np.where(CITY, "街中の配送", "郊外の便"), "true_kmpl_running": np.round(K_TRUE, 4)}
                 ).to_csv(DATA / "cars.csv", index=False)
    pd.DataFrame(b0["records"], columns=["car", "fill_no", "day", "odometer_km", "fuel_l"]).sort_values(
        ["car", "fill_no"]).to_csv(DATA / "fills_rep1_base.csv", index=False)

    # 図1：式どおり、1万kmあたりの減る燃料（+2km/L と 1.1倍）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(fdf)); w = 0.38
    ax.bar(x - w / 2, fdf.saved_plus2_l, w, color=ORANGE, label="+2km/L")
    ax.bar(x + w / 2, fdf["saved_x1.1_l"], w, color=BLUE, label="1.1倍（1割良くなる）")
    for i in range(len(fdf)):
        ax.text(i - w / 2, fdf.saved_plus2_l[i] + 3, f"{fdf.saved_plus2_l[i]:.4f}", ha="center", va="bottom", fontsize=8, rotation=90)
        ax.text(i + w / 2, fdf["saved_x1.1_l"][i] + 3, f"{fdf['saved_x1.1_l'][i]:.4f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([f"{v}km/L" for v in fdf.kmpl])
    ax.set_ylim(0, fdf.saved_plus2_l.max() * 1.3)
    ax.set_xlabel("もとの燃費"); ax.set_ylabel("1万kmあたりに減る燃料（L）")
    ax.set_title("同じ距離を走るとき、もとの燃費が悪いほど多く減る（式どおり）")
    ax.legend(fontsize=9)
    save(fig, "a1595_formula_saved.png", "出典：作成者の計算（1万km÷燃費の式どおり、乱数なし）")

    # 図2：共通の場の4台、+2km/Lで1年に減る燃料
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    vals = [base[c]["saved_l_median"] for c in FOCUS]
    labs = [f"{c}（{'街中' if CITY[CARS.index(c)] else '郊外'}・{K_TRUE[CARS.index(c)]:g}km/L）" for c in FOCUS]
    ax.bar(range(4), vals, color=[ORANGE, ORANGE, BLUE, BLUE], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f"{v:.4f}L\n（{base[FOCUS[i]]['saved_pct_median']:.4f}%）", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25); ax.set_ylabel("1年に減る燃料（L、1,000回の中央値）")
    ax.set_title("本当の燃費を+2km/Lにしたとき、1年に減る燃料（暖まる分0.05L）")
    save(fig, "a1595_fleet_plus2.png", SRC)

    # 図3：1.1倍で減る燃料の割合（20台）
    fig, ax = plt.subplots(figsize=(9, 4.4))
    s = df[(df.warm_l == 0.05) & (df.change == "1.1倍")]
    ax.bar(range(20), s.saved_pct_median, color=[ORANGE if c else BLUE for c in CITY])
    ax.axhline(100 * (1 - 1 / 1.1), color=INK, lw=1.2, ls="--")
    ax.text(19.5, 100 * (1 - 1 / 1.1) + 0.2, f"式どおり {100 * (1 - 1 / 1.1):.4f}%", ha="right", fontsize=9)
    ax.set_xticks(range(20)); ax.set_xticklabels(CARS)
    ax.set_ylim(0, 12); ax.set_ylabel("1年の燃料が減る割合（%、中央値）")
    ax.bar([0], [0], color=ORANGE, label="街中の配送（A〜L）"); ax.bar([0], [0], color=BLUE, label="郊外の便（M〜T）")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    ax.set_title("暖まってから走るときの燃費を1.1倍にしたとき（暖まる分0.05Lは変えない）")
    save(fig, "a1595_x11_pct.png", SRC)


if __name__ == "__main__":
    main()
