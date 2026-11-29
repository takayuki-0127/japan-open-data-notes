"""1330 平均の注文の数で立てた作る量の計画は、注文が振れると、見込んだ使い残しと足りない個数からどれだけ外れるのか？（架空のデータ）

作成者が置いた架空の工場。品A〜Eの5品を、材料X・Yを使って1か月分まとめて作る（作った品は翌月に持ち越さない）。
  1個あたりの材料：X＝3,2,4,1,2　Y＝1,3,2,4,2（品A〜E）
  平均の注文の数：120,100,80,60,40個
  材料の上限：平均の注文をちょうど作るのに要る量の90%（基本）
計画：平均の注文の数を注文とみなし、足りない個数がいちばん少なくなる作る量（整数）を計算で選ぶ（作る量は平均の注文まで）。
見込み：足りない個数＝Σ（平均の注文−作る量）、使い残し（作って注文が来なかった個数）＝0。
実際：毎月の注文を、平均のまわりに振らせて（基本は振れの大きさ＝平均の20%）、足りない個数と使い残しを数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1330
SRC = "架空の工場の作る量の計画（作成者が置いた注文の平均と振れからの乱数、seed 1330）"
PRODUCTS = ["品A", "品B", "品C", "品D", "品E"]
USE = np.array([[3, 2, 4, 1, 2], [1, 3, 2, 4, 2]])
MEAN = np.array([120, 100, 80, 60, 40])
PHI0 = 0.3989  # 平均どおり作った品の、足りない個数の目安（振れの大きさ×0.3989、山が1つで左右対称の分布のとき）


def plan(tight):
    limit = np.floor(USE @ MEAN * tight)
    r = milp(c=-np.ones(5), constraints=LinearConstraint(USE, -np.inf, limit), integrality=np.ones(5),
             bounds=Bounds(0, MEAN))
    q = np.round(r.x).astype(int)
    return q, limit


def demand(rng, R, cv, shape):
    if shape == "左右対称":
        d = rng.normal(MEAN, cv * MEAN, (R, 5))
    else:  # 右に長い（平均と振れの大きさは同じ）
        k = 1 / cv ** 2
        d = rng.gamma(k, MEAN / k, (R, 5))
    return np.clip(np.round(d), 0, None).astype(int)


def evaluate(q, d):
    short = np.clip(d - q, 0, None)
    left = np.clip(q - d, 0, None)
    return short, left


def main():
    t0 = time.time()
    R = 20000
    q, limit = plan(0.9)
    rng = np.random.default_rng([SEED, 1])
    d = demand(rng, R, 0.2, "左右対称")
    short, left = evaluate(q, d)
    pred_short = int((MEAN - q).sum())
    sh_m, lf_m = short.sum(1), left.sum(1)
    cut = q < MEAN
    base = {
        "plan_make": dict(zip(PRODUCTS, q.tolist())), "material_limit": {"X": int(limit[0]), "Y": int(limit[1])},
        "material_use_of_plan": {"X": int(USE[0] @ q), "Y": int(USE[1] @ q)},
        "mean_orders_total": int(MEAN.sum()), "make_total": int(q.sum()),
        "predicted_short": pred_short, "predicted_leftover": 0,
        "predicted_filled": int(q.sum()),
        "actual_short_mean": round(float(sh_m.mean()), 2), "actual_short_p10": float(np.quantile(sh_m, 0.1)),
        "actual_short_p90": float(np.quantile(sh_m, 0.9)),
        "actual_leftover_mean": round(float(lf_m.mean()), 2), "actual_leftover_p10": float(np.quantile(lf_m, 0.1)),
        "actual_leftover_p90": float(np.quantile(lf_m, 0.9)),
        "actual_filled_mean": round(float(np.minimum(d, q).sum(1).mean()), 2),
        "short_over_prediction": round(float(sh_m.mean() - pred_short), 2),
        "short_over_prediction_pct": round(float((sh_m.mean() / pred_short - 1) * 100), 2),
        "months_short_above_prediction_pct": round(float((sh_m > pred_short).mean() * 100), 2),
        "months_with_leftover_pct": round(float((lf_m > 0).mean() * 100), 2),
        "months_both_short_and_leftover_pct": round(float(((lf_m > 0) & (sh_m > 0)).mean() * 100), 2),
        "guide_short_uncut_products": round(float(PHI0 * (0.2 * MEAN[~cut]).sum()), 2),
        "guide_leftover_uncut_products": round(float(PHI0 * (0.2 * MEAN[~cut]).sum()), 2),
        "months": R,
    }
    prod = pd.DataFrame({"product": PRODUCTS, "mean_orders": MEAN, "make": q, "cut_in_plan": cut,
                         "predicted_short": MEAN - q, "actual_short_mean": short.mean(0).round(2),
                         "actual_leftover_mean": left.mean(0).round(2),
                         "guide_if_make_equals_mean": np.where(cut, np.nan, (PHI0 * 0.2 * MEAN).round(2))})
    prod.to_csv(RES / "by_product.csv", index=False)
    pd.DataFrame({"month": np.arange(1, 25), **{f"orders_{c}": d[:24, i] for i, c in enumerate("ABCDE")},
                  "short": sh_m[:24], "leftover": lf_m[:24]}).to_csv(DATA / "months_first24.csv", index=False)

    # 確かめ：振れの大きさ4通り×材料の足り方4通り×分布の形2通り＝32通り
    grid = []
    for shape in ["左右対称", "右に長い"]:
        for tight in [0.8, 0.9, 1.0, 1.1]:
            qq, _ = plan(tight)
            for cv in [0.1, 0.2, 0.3, 0.4]:
                rg = np.random.default_rng([SEED, 2, int(tight * 10), int(cv * 10), shape == "右に長い"])
                dd = demand(rg, 10000, cv, shape)
                s_, l_ = evaluate(qq, dd)
                ps = int((MEAN - qq).sum())
                grid.append({"shape": shape, "material_vs_need": tight, "swing_vs_mean": cv, "make_total": int(qq.sum()),
                             "predicted_short": ps, "actual_short_mean": round(float(s_.sum(1).mean()), 2),
                             "short_over_prediction": round(float(s_.sum(1).mean() - ps), 2),
                             "predicted_leftover": 0, "actual_leftover_mean": round(float(l_.sum(1).mean()), 2),
                             "leftover_vs_make_pct": round(float(l_.sum(1).mean() / qq.sum() * 100), 2),
                             "actual_filled_mean": round(float(np.minimum(dd, qq).sum(1).mean()), 2),
                             "predicted_filled": int(qq.sum())})
    gdf = pd.DataFrame(grid)
    gdf["filled_below_prediction_pct"] = ((1 - gdf.actual_filled_mean / gdf.predicted_filled) * 100).round(2)
    gdf.to_csv(RES / "grid.csv", index=False)
    plans = pd.DataFrame([{"material_vs_need": t, **dict(zip(PRODUCTS, plan(t)[0].tolist()))} for t in [0.8, 0.9, 1.0, 1.1]])
    plans.to_csv(RES / "plans_by_material.csv", index=False)

    main_json = {
        "setting": {"products": PRODUCTS, "use_per_unit": {"X": USE[0].tolist(), "Y": USE[1].tolist()},
                    "mean_orders": MEAN.tolist(), "material_need_at_mean": {"X": int(USE[0] @ MEAN), "Y": int(USE[1] @ MEAN)},
                    "guide_factor_short_if_make_equals_mean": PHI0, "material_vs_need_base": 0.9, "swing_vs_mean_base": 0.2,
                    "shape_base": "左右対称", "months": R},
        "base": base,
        "grid_summary": {"settings": len(gdf),
                         "short_over_prediction_min": float(gdf.short_over_prediction.min()),
                         "short_over_prediction_max": float(gdf.short_over_prediction.max()),
                         "leftover_min": float(gdf.actual_leftover_mean.min()),
                         "leftover_max": float(gdf.actual_leftover_mean.max()),
                         "filled_below_prediction_pct_min": float(gdf.filled_below_prediction_pct.min()),
                         "filled_below_prediction_pct_max": float(gdf.filled_below_prediction_pct.max())},
    }
    with open(RES / "a1330_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：月ごとの足りない個数・使い残しの分かれ方
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, v, pr, lab, col in [(axes[0], sh_m, pred_short, "足りない個数", ORANGE), (axes[1], lf_m, 0, "使い残し（作って注文が来なかった個数）", BLUE)]:
        bins = np.arange(0, max(v.max(), 1) + 6, 5)
        ax.hist(v, bins=bins, color=col, alpha=0.8, edgecolor="white")
        ax.axvline(pr, color=INK, lw=1.4, ls="--")
        ax.set_title(f"{lab}\n見込み{pr}個（点線）・実際の平均{round(float(v.mean()), 2)}個", fontsize=10.5)
        ax.set_xlabel("1か月の個数")
    axes[0].set_ylabel("月の数（20,000か月のうち）")
    fig.suptitle("平均の注文で立てた計画の、見込みと実際（振れの大きさ＝平均の20%）", fontsize=12.5, y=1.05)
    save(fig, "a1330_month_hist.png", "出典：" + SRC + "。材料は平均の注文に要る量の90%")

    # 図2：品ごと
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(5)
    w = 0.27
    ax.bar(x - w, prod.predicted_short, w, color=LIGHT, label="見込みの足りない個数")
    ax.bar(x, prod.actual_short_mean, w, color=ORANGE, label="実際の足りない個数（平均）")
    ax.bar(x + w, prod.actual_leftover_mean, w, color=BLUE, label="実際の使い残し（平均、見込みは0）")
    for i in range(5):
        for dx, v in [(-w, prod.predicted_short[i]), (0, prod.actual_short_mean[i]), (w, prod.actual_leftover_mean[i])]:
            ax.text(i + dx, v + 0.4, f"{v:g}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{p}\n平均{m}個\n作る{k}個" for p, m, k in zip(PRODUCTS, MEAN, q)], fontsize=9)
    ax.set_ylim(0, max(prod.actual_short_mean.max(), prod.predicted_short.max()) * 1.2)
    ax.set_ylabel("1か月の個数")
    ax.set_title("削った品は見込みに近く、平均どおり作った品は見込み0から外れる")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a1330_by_product.png", "出典：" + SRC + "。20,000か月の平均。振れの大きさ＝平均の20%", y=-0.08)

    # 図3：32通り
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    cols = {0.8: ORANGE, 0.9: BLUE, 1.0: GREEN, 1.1: GRAY}
    for ax, (shape, gs) in zip(axes, gdf.groupby("shape", sort=False)):
        for t, g in gs.groupby("material_vs_need"):
            ax.plot(range(4), g.short_over_prediction, marker="o", color=cols[t], label=f"材料は要る量の{int(round(t * 100))}%")
        ax.set_xticks(range(4), ["10%", "20%", "30%", "40%"])
        ax.set_xlabel("注文の振れの大きさ（平均に対する%）")
        ax.set_title(f"注文の分布：{shape}", fontsize=11)
    axes[0].set_ylabel("足りない個数：実際の平均−見込み（個）")
    axes[0].set_ylim(0, gdf.short_over_prediction.max() * 1.12)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("材料が平均の注文に足りる（100%・110%）とき、外れはいちばん大きい（32通り）", fontsize=12.5, y=1.04)
    save(fig, "a1330_grid.png", "出典：" + SRC + "。各10,000か月の平均。100%と110%は同じ計画（平均どおり作る）なので線が重なる")
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print(prod.to_string()); print(gdf.to_string()); print(plans.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
