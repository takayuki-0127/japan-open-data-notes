"""1331 小数で出た作る量の答えを四捨五入すると、材料の上限を超える計画はどれだけ出て、初めから整数で選んだいちばん良い計画とどれだけ離れるのか？（架空のデータ）

作成者が置いた架空の工房の1日の計画。品4つ・材料3種類（基本）。日ごとに条件を乱数で作る：
  1個あたりの材料：1〜9の整数（一様）
  注文の上限（作っても出せるのはここまで）：1日の目安の個数Sに対して S/2〜3S/2 の整数（基本 S＝5）
  材料の上限：「全部の品を注文の上限まで作るのに要る量」の40〜70%（一様、切り捨て）
良さ：作る品の個数の合計（大きいほど良い）。
①小数を許して計算した答え ②①を四捨五入 ③①を切り捨て ④初めから整数で選んだいちばん良い計画、を比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1331
SRC = "架空の工房の1日の計画（作成者が置いた材料・注文の上限からの乱数、seed 1331）"


def make_day(rng, n, m, S):
    a = rng.integers(1, 10, (m, n))
    u = rng.integers(max(1, S // 2), max(2, (3 * S) // 2) + 1, n)
    b = np.floor(a @ u * rng.uniform(0.4, 0.7, m))
    return a, u, b


def solve_day(a, u, b, enum=False):
    n = a.shape[1]
    con = LinearConstraint(a, -np.inf, b)
    x = milp(-np.ones(n), constraints=con, bounds=Bounds(0, u)).x          # 小数を許した計算
    x = np.where(np.abs(x - np.round(x)) < 1e-7, np.round(x), x)
    xr = np.floor(x + 0.5)
    xf = np.floor(x)
    Q = None
    if enum or np.prod(u.astype(float) + 1) <= 50_000:                    # 小さければ全部数え上げる
        Q = np.indices([int(k) + 1 for k in u]).reshape(n, -1).T
        Q = Q[(Q @ a.T <= b).all(1)]
        xi = Q[Q.sum(1).argmax()]
    else:
        xi = np.round(milp(-np.ones(n), constraints=con, integrality=np.ones(n), bounds=Bounds(0, u)).x)
    over = a @ xr - b
    d = {"fractional_total": float(x.sum()), "round_total": float(xr.sum()), "floor_total": float(xf.sum()),
         "int_best_total": float(xi.sum()),
         "frac_products": int((np.abs(x - np.round(x)) > 1e-7).sum()),
         "round_over_any": bool((over > 1e-9).any()), "round_over_count": int((over > 1e-9).sum()),
         "round_over_pct_max": float(np.max(np.where(over > 1e-9, over / b * 100, 0))),
         "round_over_units": float(over.clip(0).sum())}
    if enum:
        tot = Q.sum(1)
        best = Q[tot == tot.max()]
        d["int_best_plans"] = int(len(best))
        d["floor_dist"] = float(np.abs(best - xf).sum(1).min())
        d["round_dist"] = float(np.abs(best - xr).sum(1).min())
        d["floor_is_int_best"] = bool(d["floor_dist"] == 0)
    return d


def summarize(df):
    s = {"days": len(df),
         "fractional_total_mean": round(df.fractional_total.mean(), 3), "int_best_total_mean": round(df.int_best_total.mean(), 3),
         "round_total_mean": round(df.round_total.mean(), 3), "floor_total_mean": round(df.floor_total.mean(), 3),
         "days_fractional_not_integer_pct": round((df.frac_products > 0).mean() * 100, 2),
         "frac_products_mean": round(df.frac_products.mean(), 3),
         "round_over_days_pct": round(df.round_over_any.mean() * 100, 2),
         "round_over_count_mean_when_over": round(df.loc[df.round_over_any, "round_over_count"].mean(), 3) if df.round_over_any.any() else 0.0,
         "round_over_pct_max_mean_when_over": round(df.loc[df.round_over_any, "round_over_pct_max"].mean(), 2) if df.round_over_any.any() else 0.0,
         "floor_below_int_best_mean": round((df.int_best_total - df.floor_total).mean(), 3),
         "floor_below_int_best_pct": round(((df.int_best_total - df.floor_total) / df.int_best_total).mean() * 100, 2),
         "floor_equals_int_best_total_pct": round((df.floor_total == df.int_best_total).mean() * 100, 2),
         "round_ok_days_equals_int_best_total_pct": round(((df.round_total == df.int_best_total) & ~df.round_over_any).mean() * 100, 2),
         "fractional_minus_int_best_mean": round((df.fractional_total - df.int_best_total).mean(), 3)}
    if "floor_dist" in df:
        s.update({"floor_is_int_best_pct": round(df.floor_is_int_best.mean() * 100, 2),
                  "floor_dist_mean": round(df.floor_dist.mean(), 3),
                  "floor_dist_p90": float(np.quantile(df.floor_dist, 0.9)),
                  "round_dist_mean": round(df.round_dist.mean(), 3),
                  "int_best_plans_mean": round(df.int_best_plans.mean(), 2),
                  "int_best_plans_multiple_pct": round((df.int_best_plans > 1).mean() * 100, 2)})
    return s


def main():
    t0 = time.time()
    # 基本：品4・材料3・目安S＝5、2,000日。整数のいちばん良い計画は全部数え上げて確かめる
    rng = np.random.default_rng([SEED, 1])
    rows, days, caps = [], [], []
    for i in range(2000):
        a, u, b = make_day(rng, 4, 3, 5)
        caps.append(u)
        d = solve_day(a, u, b, enum=True)
        rows.append(d)
        if i < 30:
            days.append({"day": i + 1, **{f"order_cap_{k + 1}": int(u[k]) for k in range(4)},
                         **{f"limit_m{j + 1}": int(b[j]) for j in range(3)},
                         **{f"use_m{j + 1}_p{k + 1}": int(a[j, k]) for j in range(3) for k in range(4)}})
    df = pd.DataFrame(rows)
    df.insert(0, "day", np.arange(1, len(df) + 1))
    df.round(4).to_csv(RES / "base_days.csv", index=False)
    pd.DataFrame(days).to_csv(DATA / "days_first30.csv", index=False)
    base = summarize(df)

    # 確かめ：1日の目安の個数S×品の数（材料は3種類）。計画の数が多いときは整数の計算で選ぶ
    grid = []
    for n in [3, 4, 6]:
        for S in [2, 5, 20, 100]:
            rg = np.random.default_rng([SEED, 2, n, S])
            rr = [solve_day(*make_day(rg, n, 3, S)) for _ in range(300)]
            grid.append({"products": n, "units_per_product_guide": S, **summarize(pd.DataFrame(rr))})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    main_json = {"setting": {"products": 4, "materials": 3, "units_per_product_guide": 5,
                             "use_per_unit": "1〜9の整数", "order_cap": "S/2〜3S/2の整数",
                             "order_cap_range_base": [int(np.min(caps)), int(np.max(caps))],
                             "material_limit": "注文の上限まで作るのに要る量の40〜70%", "goal": "作る品の個数の合計"},
                 "base": base,
                 "grid_summary": {"settings": len(gdf),
                                  "round_over_days_pct_min": float(gdf.round_over_days_pct.min()),
                                  "round_over_days_pct_max": float(gdf.round_over_days_pct.max()),
                                  "floor_below_int_best_pct_min": float(gdf.floor_below_int_best_pct.min()),
                                  "floor_below_int_best_pct_max": float(gdf.floor_below_int_best_pct.max()),
                                  "floor_below_int_best_mean_min": float(gdf.floor_below_int_best_mean.min()),
                                  "floor_below_int_best_mean_max": float(gdf.floor_below_int_best_mean.max())}}
    with open(RES / "a1331_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：4つの答えの個数の合計（平均）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = ["①小数のまま", "②四捨五入", "③切り捨て", "④初めから整数で\nいちばん良い計画"]
    vals = [base["fractional_total_mean"], base["round_total_mean"], base["floor_total_mean"], base["int_best_total_mean"]]
    cols = [GRAY, ORANGE, LIGHT, BLUE]
    ax.bar(range(4), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, f"{v}", ha="center", fontsize=9.5)
    ax.text(1, vals[1] / 2, f"{base['round_over_days_pct']}%\nの日で\n材料の\n上限を\n超える", ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks(range(4), labs)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("1日に作る品の個数の合計（2,000日の平均）")
    ax.set_title("四捨五入は半分ほどの日で上限を超え、切り捨ては整数の最良に届かない")
    save(fig, "a1331_totals.png", "出典：" + SRC + "。品4つ・材料3種類・品ごとの注文の上限は2〜7個", y=-0.06)

    # 図2：切り捨てと整数のいちばん良い計画の差（個数・中身）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    gap = (df.int_best_total - df.floor_total).astype(int)
    vc = gap.value_counts().sort_index()
    axes[0].bar(vc.index, vc.values / len(df) * 100, color=BLUE, width=0.6)
    for k, v in zip(vc.index, vc.values / len(df) * 100):
        axes[0].text(k, v + 1, f"{v:.2f}%", ha="center", fontsize=9)
    axes[0].set_xticks(vc.index)
    axes[0].set_xlabel("整数のいちばん良い計画 − 切り捨て\n（個数の合計、個）")
    axes[0].set_ylabel("日の割合（%）")
    axes[0].set_title("個数の合計の差", fontsize=11)
    dc = df.floor_dist.astype(int).value_counts().sort_index()
    ks = sorted(set(vc.index) | set(dc.index))
    pd.DataFrame({"difference_units": ks,
                  "total_gap_days_pct": [round(vc.get(k, 0) / len(df) * 100, 2) for k in ks],
                  "content_gap_days_pct": [round(dc.get(k, 0) / len(df) * 100, 2) for k in ks]}).to_csv(RES / "floor_gap_dist.csv", index=False)
    axes[1].bar(dc.index, dc.values / len(df) * 100, color=GREEN, width=0.6)
    for k, v in zip(dc.index, dc.values / len(df) * 100):
        axes[1].text(k, v + 1, f"{v:.2f}%", ha="center", fontsize=8)
    axes[1].set_xticks(dc.index)
    axes[1].set_xlabel("いちばん近い整数のいちばん良い計画との\n品ごとの個数の差の合計（個）")
    axes[1].set_title("作る量の中身の差", fontsize=11)
    axes[0].set_ylim(0, max(vc.max(), dc.max()) / len(df) * 100 * 1.15)
    fig.suptitle("切り捨てた計画と、初めから整数で選んだいちばん良い計画の差（2,000日）", fontsize=12.5, y=1.04)
    save(fig, "a1331_floor_gap.png", "出典：" + SRC + "。整数のいちばん良い計画は、材料の上限に収まる計画を全部数え上げて確かめた", y=-0.1)

    # 図3：確かめ12通り（四捨五入で上限を超える日の割合、切り捨ての差の%）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    cl = {3: ORANGE, 4: BLUE, 6: GREEN}
    for n, g in gdf.groupby("products"):
        axes[0].plot(range(4), g.round_over_days_pct, marker="o", color=cl[n], label=f"品{n}つ")
        axes[1].plot(range(4), g.floor_below_int_best_pct, marker="o", color=cl[n], label=f"品{n}つ")
    for ax in axes:
        ax.set_xticks(range(4), ["2個", "5個", "20個", "100個"])
        ax.set_xlabel("品ごとの注文の上限の目安")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("%")
    axes[0].set_title("四捨五入で材料の上限を超える日の割合", fontsize=11)
    axes[1].set_ylim(0, gdf.floor_below_int_best_pct.max() * 1.15)
    axes[1].set_title("切り捨てが整数のいちばん良い計画より\n少ない分（個数の合計に対する%、平均）", fontsize=11)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("作る数が大きいと差は小さくなるが、上限を超える日は減らない（12通り）", fontsize=12.5, y=1.06)
    save(fig, "a1331_grid.png", "出典：" + SRC + "。各300日。材料は3種類")
    print(json.dumps(main_json, ensure_ascii=False, indent=1)); print(gdf.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
