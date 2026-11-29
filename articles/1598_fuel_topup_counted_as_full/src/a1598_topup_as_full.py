"""A1598 満タンにしない継ぎ足しの給油を満タンの給油と同じに数えると、その回と次の回の燃費はどう狂い、
次の満タンまでまとめて割るとどこまで戻るのか

共通の場（企画67）：fleet.py のとおり。車20台（A〜T）の1年（250日）を、車はそのままで300回作り直す。
この場面だけ：給油の回のうち 10% を、満タンにしない継ぎ足しにする（残り約4分の1の所から 10〜20L の一様を入れる。
  入れた量は正しく記録される）。継ぎ足しのあとは、また残りがおよそ4分の1になった所で給油する。
数え方：
  ①継ぎ足しも満タンと同じに数える：給油ごとの燃費＝メーターの差÷今回の給油の量
  ②次の満タンまでまとめる：前の満タンから次の満タンまでの距離÷その間の給油の量の合計
本当＝その区間の本当の距離÷本当の燃料。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import fleet

SEED = 1598
REPS = 300
GRID_REPS = 100
P_TOP = 0.10
TOP_RNG = (10.0, 20.0)
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費と乱数、seed 1598）"


def analyse(f):
    odo, x, u, amt, full = f["odo"], f["x"], f["u"], f["amt"], f["full"]
    dk = np.diff(odo); dx = np.diff(x); du = np.diff(u); a = amt[1:]; fl = full[1:]
    econ = dk / a
    ratio = econ / (dx / du)
    prev_full = np.r_[True, fl[:-1]]  # その区間の始まりの給油が満タンか
    kind = np.where(~fl, "topup", np.where(~prev_full, "after", "normal"))
    # ② 満タンから満タンまでまとめる
    fidx = np.flatnonzero(full)
    merged = []
    for s, e in zip(fidx[:-1], fidx[1:]):
        km_r = odo[e] - odo[s]; fu_r = amt[s + 1: e + 1].sum()
        tr = (x[e] - x[s]) / (u[e] - u[s])
        merged.append({"span": int(e - s), "ratio": (km_r / fu_r) / tr})
    year_true = dx.sum() / du.sum()
    year_total = dk.sum() / a.sum() / year_true - 1
    year_mean = econ.mean() / year_true - 1
    year_median = np.median(econ) / year_true - 1
    # 最後の満タンで区切った1年
    lf = fidx[-1]
    yt2 = (x[lf] - x[0]) / (u[lf] - u[0])
    year_total_lastfull = ((odo[lf] - odo[0]) / amt[1: lf + 1].sum()) / yt2 - 1
    return econ, ratio, kind, merged, year_total, year_mean, year_median, year_total_lastfull, bool(~full[-1])


def run(rng, cars, reps, p_top, top_rng):
    per, mer, yrs, first = [], [], [], None
    for r in range(reps):
        res, km, st, fuel = fleet.fleet_year(rng, cars, topup_p=p_top, topup_rng=top_rng)
        if r == 0:
            first = res
        for i, f in enumerate(res):
            econ, ratio, kind, merged, yt, ym, ymed, ylf, last_top = analyse(f)
            per.append(pd.DataFrame({"group": cars["group"][i], "kind": kind, "ratio": ratio}))
            for m in merged:
                m["group"] = cars["group"][i]
            mer.extend(merged)
            yrs.append({"rep": r, "car": cars["id"][i], "group": cars["group"][i], "fills": len(econ),
                        "topups": int((kind == "topup").sum()), "total": yt, "mean": ym, "median": ymed,
                        "total_lastfull": ylf, "last_is_topup": last_top})
    return pd.concat(per), pd.DataFrame(mer), pd.DataFrame(yrs), first


def r4(v):
    return round(float(v), 4)


def summ(per, mer, yrs):
    k = per.groupby("kind")["ratio"]
    return {
        "topup_interval_ratio_mean": r4(per[per.kind == "topup"].ratio.mean()),
        "topup_interval_ratio_p5": r4(np.percentile(per[per.kind == "topup"].ratio, 5)),
        "topup_interval_ratio_p95": r4(np.percentile(per[per.kind == "topup"].ratio, 95)),
        "after_interval_ratio_mean": r4(per[per.kind == "after"].ratio.mean()),
        "after_interval_ratio_p5": r4(np.percentile(per[per.kind == "after"].ratio, 5)),
        "after_interval_ratio_p95": r4(np.percentile(per[per.kind == "after"].ratio, 95)),
        "normal_interval_ratio_sd_pct": r4(per[per.kind == "normal"].ratio.std() * 100),
        "merged_ratio_mean": r4(mer[mer.span > 1].ratio.mean()) if (mer.span > 1).any() else None,
        "merged_ratio_sd_pct": r4(mer[mer.span > 1].ratio.std() * 100) if (mer.span > 1).any() else None,
        "merged_single_sd_pct": r4(mer[mer.span == 1].ratio.std() * 100),
        "topup_share_of_fills_pct": r4((per.kind == "topup").mean() * 100),
        "year_mean_of_fills_bias_pct": {g: r4(d["mean"].mean() * 100) for g, d in yrs.groupby("group")},
        "year_median_of_fills_bias_pct": {g: r4(d["median"].mean() * 100) for g, d in yrs.groupby("group")},
        "year_total_bias_pct": {g: r4(d["total"].mean() * 100) for g, d in yrs.groupby("group")},
        "year_total_sd_pct": {g: r4(d["total"].std() * 100) for g, d in yrs.groupby("group")},
        "year_total_lastfull_bias_pct": {g: r4(d["total_lastfull"].mean() * 100) for g, d in yrs.groupby("group")},
        "year_total_lastfull_sd_pct": {g: r4(d["total_lastfull"].std() * 100) for g, d in yrs.groupby("group")},
        "last_is_topup_share_pct": r4(yrs.last_is_topup.mean() * 100),
        "year_total_bias_when_last_topup_pct": {g: r4(d[d.last_is_topup]["total"].mean() * 100) for g, d in yrs.groupby("group")},
        "year_total_bias_when_last_full_pct": {g: r4(d[~d.last_is_topup]["total"].mean() * 100) for g, d in yrs.groupby("group")},
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cars = fleet.make_cars(rng)

    per, mer, yrs, first = run(rng, cars, REPS, P_TOP, TOP_RNG)
    base = summ(per, mer, yrs)
    cp, cm, cy, _ = run(rng, cars, REPS, 0.0, TOP_RNG)
    ctrl = {"normal_interval_ratio_sd_pct": r4(cp.ratio.std() * 100),
            "year_mean_of_fills_bias_pct": {g: r4(d["mean"].mean() * 100) for g, d in cy.groupby("group")},
            "year_total_bias_pct": {g: r4(d["total"].mean() * 100) for g, d in cy.groupby("group")},
            "year_total_sd_pct": {g: r4(d["total"].std() * 100) for g, d in cy.groupby("group")}}

    yrs.groupby(["car", "group"]).agg(fills=("fills", "mean"), topups=("topups", "mean"),
                                      mean_bias_pct=("mean", lambda a: a.mean() * 100),
                                      total_bias_pct=("total", lambda a: a.mean() * 100)).reset_index().round(4).to_csv(RES / "by_car.csv", index=False)

    # 確かめ：継ぎ足しの割合×量の9通り
    grid = []
    for p in [0.05, 0.10, 0.20]:
        for tr in [(5.0, 10.0), (10.0, 20.0), (20.0, 30.0)]:
            pp, mm, yy, _ = run(rng, cars, GRID_REPS, p, tr)
            s = summ(pp, mm, yy)
            grid.append({"topup_p": p, "topup_L": f"{tr[0]:g}〜{tr[1]:g}",
                         "topup_ratio_mean": s["topup_interval_ratio_mean"], "after_ratio_mean": s["after_interval_ratio_mean"],
                         "merged_sd_pct": s["merged_ratio_sd_pct"],
                         "mean_bias_city_pct": s["year_mean_of_fills_bias_pct"]["街中"], "mean_bias_suburb_pct": s["year_mean_of_fills_bias_pct"]["郊外"],
                         "median_bias_city_pct": s["year_median_of_fills_bias_pct"]["街中"],
                         "total_bias_city_pct": s["year_total_bias_pct"]["街中"], "total_bias_suburb_pct": s["year_total_bias_pct"]["郊外"],
                         "lastfull_bias_city_pct": s["year_total_lastfull_bias_pct"]["街中"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 区間の種類ごと
    kinds = per.groupby("kind")["ratio"].agg(n="size", mean="mean", p5=lambda a: np.percentile(a, 5),
                                              p95=lambda a: np.percentile(a, 95)).reset_index().round(4)
    kinds.to_csv(RES / "by_interval_kind.csv", index=False)

    # データ：1回目の記録
    recs = []
    for i, f in enumerate(first):
        for j in range(len(f["x"])):
            recs.append({"car": cars["id"][i], "group": cars["group"][i], "fill_no": j, "odometer_km": int(f["odo"][j]),
                         "fill_L": None if j == 0 else float(f["amt"][j]), "full": bool(f["full"][j]),
                         "true_km_since_prev": None if j == 0 else round(float(f["x"][j] - f["x"][j - 1]), 3),
                         "true_fuel_since_prev_L": None if j == 0 else round(float(f["u"][j] - f["u"][j - 1]), 3)})
    pd.DataFrame(recs).to_csv(DATA / "fill_records_year1.csv", index=False)
    pd.DataFrame({"car": cars["id"], "group": cars["group"], "true_eff_warm_km_per_L": cars["eff"],
                  "odometer_start_km": cars["odo0"]}).to_csv(DATA / "cars.csv", index=False)

    # 図1：継ぎ足しのある1台（街中、1回目）
    ci = next(i for i in range(12) if (~first[i]["full"][1:-1]).sum() >= 3)
    f = first[ci]
    econ, ratio, kind, merged, *_ = analyse(f)
    xs = np.arange(1, len(econ) + 1)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.plot(xs, econ, color=BLUE, marker="o", ms=3, lw=1.2, label="継ぎ足しも満タンと同じに数えた燃費")
    tp = kind == "topup"; af = kind == "after"
    ax.scatter(xs[tp], econ[tp], color=ORANGE, s=40, zorder=3, label="継ぎ足しの回（高く出る）")
    ax.scatter(xs[af], econ[af], color=INK, marker="v", s=40, zorder=3, label="継ぎ足しの次の回（低く出る）")
    fidx = np.flatnonzero(f["full"])
    for s, e in zip(fidx[:-1], fidx[1:]):
        if e - s > 1:
            v = (f["odo"][e] - f["odo"][s]) / f["amt"][s + 1: e + 1].sum()
            ax.hlines(v, s + 0.6, e + 0.4, color=GREEN, lw=2.6, label="次の満タンまでまとめた燃費" if s == fidx[np.flatnonzero(np.diff(fidx) > 1)[0]] else None)
    ax.set_ylim(0, None)
    ax.set_xlabel("その年の何回目の給油か"); ax.set_ylabel("給油ごとの燃費（km/L）")
    ax.set_title(f"車{cars['id'][ci]}（街中の配送）：継ぎ足しの回は高く、次の回は低く出る")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left", ncol=2)
    save(fig, "a1598_one_car_topups.png", SRC)

    # 図2：区間の種類ごとの本当との比（平均と5〜95%）
    order = [("normal", "満タンから満タン"), ("topup", "継ぎ足しの回"), ("after", "継ぎ足しの次の回")]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    vals = [kinds.set_index("kind").loc[k] for k, _ in order]
    mrow = {"mean": mer[mer.span > 1].ratio.mean(), "p5": np.percentile(mer[mer.span > 1].ratio, 5), "p95": np.percentile(mer[mer.span > 1].ratio, 95)}
    labels = [l for _, l in order] + ["次の満タンまで\nまとめた区間"]
    means = [v["mean"] for v in vals] + [mrow["mean"]]
    lo = [v["mean"] - v["p5"] for v in vals] + [mrow["mean"] - mrow["p5"]]
    hi = [v["p95"] - v["mean"] for v in vals] + [mrow["p95"] - mrow["mean"]]
    ax.bar(labels, means, color=[GRAY, ORANGE, INK, GREEN], yerr=[lo, hi], capsize=5, ecolor="#555555")
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    for xi, m in enumerate(means):
        ax.text(xi, 0.15, f"{m:.4f}倍", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_ylim(0, None)
    ax.set_ylabel("記録の燃費÷本当の燃費（平均、線は5〜95%）")
    ax.set_title("継ぎ足しを満タンと数えた区間の狂いと、まとめたときの戻り")
    save(fig, "a1598_ratio_by_kind.png", SRC)

    # 図3：9通りの1年の燃費のずれ（給油ごとの燃費の平均 と 合計÷合計）
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    xx = np.arange(len(grid))
    ax.bar(xx - 0.2, grid.mean_bias_city_pct, 0.4, color=BLUE, label="給油ごとの燃費の平均（街中の配送）")
    ax.bar(xx + 0.2, grid.total_bias_city_pct, 0.4, color=ORANGE, label="1年の距離の合計÷給油の量の合計（街中の配送）")
    ax.set_xticks(xx); ax.set_xticklabels([f"割合{int(r.topup_p*100)}%\n{r.topup_L}L" for r in grid.itertuples()], fontsize=8.5)
    for xi, v in zip(xx, grid.total_bias_city_pct):
        ax.text(xi + 0.22, v + 0.5, f"{v:.4f}", ha="center", fontsize=7, color=ORANGE)
    ax.set_ylim(0, None)
    ax.set_ylabel("本当の1年の燃費とのずれ（%、100回の平均）")
    ax.set_title("継ぎ足しの割合と量を変えた9通り：平均は良く出て、合計で割るとほぼずれない")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1598_grid_year_bias.png", SRC)

    out = {"reps": REPS, "topup_p": P_TOP, "topup_L": list(TOP_RNG),
           "fills_per_year_mean": {g: round(float(d.fills.mean()), 1) for g, d in yrs.groupby("group")},
           "topups_per_year_mean": {g: round(float(d.topups.mean()), 2) for g, d in yrs.groupby("group")},
           "base": base, "control_no_topup": ctrl,
           "example_car": {"car": cars["id"][ci], "fills": int(len(econ)), "topups": int(tp.sum()),
                           "topup_km_per_L": [round(float(v), 2) for v in econ[tp]],
                           "after_km_per_L": [round(float(v), 2) for v in econ[af]],
                           "normal_median_km_per_L": round(float(np.median(econ[kind == "normal"])), 2)},
           "grid_summary": {"mean_bias_city_range": [float(grid.mean_bias_city_pct.min()), float(grid.mean_bias_city_pct.max())],
                            "mean_bias_suburb_range": [float(grid.mean_bias_suburb_pct.min()), float(grid.mean_bias_suburb_pct.max())],
                            "total_bias_city_range": [float(grid.total_bias_city_pct.min()), float(grid.total_bias_city_pct.max())],
                            "total_bias_suburb_range": [float(grid.total_bias_suburb_pct.min()), float(grid.total_bias_suburb_pct.max())],
                            "topup_ratio_range": [float(grid.topup_ratio_mean.min()), float(grid.topup_ratio_mean.max())],
                            "after_ratio_range": [float(grid.after_ratio_mean.min()), float(grid.after_ratio_mean.max())],
                            "merged_sd_range": [float(grid.merged_sd_pct.min()), float(grid.merged_sd_pct.max())]}}
    with open(RES / "a1598_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(kinds.to_string()); print(grid.to_string())
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
