"""1332 「1日に作る品は3種類まで」という条件を1つ足すと、いちばん良い計画の材料の使い残しはどれだけ増えるのか？（架空のデータ）

作成者が置いた架空の工場。品A〜Hの8品を、材料1〜4の4種類から作る（作る量は個で数え、小数のままとした）。
  1日ごとに、品ごとの注文の数（40〜120個）・品1個に要る材料の量（1〜4kg、品ごとに使わない材料もある）・
  その日に届く材料の量（注文を全部作るのに要る量の20〜50%。材料ごとに違う）を乱数で置く。
計画：注文を超えない範囲で、届いた材料の使い残し（kg）がいちばん少なくなる作る量を計算で選ぶ。
条件：「1日に作る品は K 種類まで」（K＝1〜8。8は条件なし）。
使い残し＝届いた材料の合計−使った材料の合計。届いた材料の合計に対する%でも数える。
確かめ：材料の種類 2・4・6 × 届く量の範囲（注文に要る量の10〜30%・20〜50%・50〜90%）× 品の数 6・8・12。seed 1332
"""
import json
import time
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1332
SRC = "架空の工場の1日の作る量の計画（作成者が置いた注文の数・材料の量からの乱数、seed 1332）"
BASE = {"n": 8, "m": 4, "lo": 0.2, "hi": 0.5}
N_BASE, N_GRID = 150, 30
KS = [1, 2, 3, 4]
EPS = 1e-6


def r(x, d=4):
    return round(float(x), d) + 0.0


def make(rng, n, m, lo, hi):
    while True:
        mask = rng.random((m, n)) < 0.6
        if mask.any(axis=0).all() and (mask.sum(axis=1) >= 2).all():
            break
    A = np.round(rng.uniform(1, 4, (m, n)), 2) * mask
    d = rng.integers(40, 121, n).astype(float)
    b = np.round(A @ d * rng.uniform(lo, hi, m), 1)
    return A, d, b


def solve_free(A, d, b):
    """条件なし（作る品の種類に上限なし）"""
    res = linprog(-A.sum(axis=0), A_ub=A, b_ub=b, bounds=list(zip(np.zeros(len(d)), d)), method="highs")
    x = np.clip(res.x, 0, d)
    return x


def solve_k(A, d, b, K):
    m, n = A.shape
    c = np.concatenate([-A.sum(axis=0), np.zeros(n)])
    cons = [LinearConstraint(np.hstack([A, np.zeros((m, n))]), -np.inf, b),
            LinearConstraint(np.hstack([np.eye(n), -np.diag(d)]), -np.inf, 0),
            LinearConstraint(np.concatenate([np.zeros(n), np.ones(n)])[None, :], -np.inf, K)]
    res = milp(c, constraints=cons, integrality=np.concatenate([np.zeros(n), np.ones(n)]),
               bounds=Bounds(0, np.concatenate([d, np.ones(n)])), options={"mip_rel_gap": 1e-9})
    x = np.clip(res.x[:n], 0, d)
    x[res.x[n:] < 0.5] = 0.0
    return x


def day(A, d, b, ks):
    """K ごとの使い残し（kg）と、条件なしの計画で作った品の種類の数"""
    tot = b.sum()
    xf = solve_free(A, d, b)
    lf = tot - (A @ xf).sum()
    nf = int((xf > EPS).sum())
    out = {}
    for K in ks:
        if K >= nf:
            out[K] = lf       # 条件なしの計画がそのまま守れる
        else:
            x = solve_k(A, d, b, K)
            out[K] = tot - (A @ x).sum()
    return lf, nf, out, xf


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n, m = BASE["n"], BASE["m"]
    rows, ex = [], None
    for i in range(N_BASE):
        A, d, b = make(rng, n, m, BASE["lo"], BASE["hi"])
        lf, nf, out, xf = day(A, d, b, KS)
        tot = b.sum()
        row = {"day": i + 1, "supply_kg": r(tot, 1), "free_types": nf, "leftover_free_kg": r(lf, 2)}
        for K in KS:
            row[f"leftover_k{K}_kg"] = r(out[K], 2)
        minK = next((K for K in KS if out[K] - lf <= 1e-6 * tot), None)
        row["min_types_same"] = "5以上" if minK is None else str(minK)
        rows.append(row)
        if i == 0:
            x3 = solve_k(A, d, b, 3) if nf > 3 else xf
            ex = (A, d, b, xf, x3)
    days = pd.DataFrame(rows)
    days.to_csv(DATA / "days_base.csv", index=False)

    tot = days["supply_kg"]
    by = []
    for K in KS + [n]:
        col = "leftover_free_kg" if K == n else f"leftover_k{K}_kg"
        pct = days[col] / tot * 100
        inc = (days[col] - days["leftover_free_kg"]) / tot * 100
        by.append({"k": K, "label": "条件なし" if K == n else f"{K}種類まで",
                   "leftover_kg_mean": r(days[col].mean(), 1), "leftover_pct_mean": r(pct.mean(), 2),
                   "leftover_pct_median": r(pct.median(), 2), "leftover_pct_p90": r(pct.quantile(0.9), 2),
                   "increase_kg_mean": r((days[col] - days["leftover_free_kg"]).mean(), 1),
                   "increase_pt_mean": r(inc.mean(), 2), "increase_pt_max": r(inc.max(), 2),
                   "days_increased_pct": r((inc > 1e-4).mean() * 100, 1)})
    byk = pd.DataFrame(by)
    byk.to_csv(RES / "by_k.csv", index=False)
    mt = days["min_types_same"].value_counts().sort_index()
    min_types = {str(k): r(v / len(days) * 100, 1) for k, v in mt.items()}

    # 1日目の例
    A1, d1, b1, xf, x3 = ex
    exdf = pd.DataFrame({"material": [f"材料{k + 1}" for k in range(m)], "supply_kg": b1,
                         "used_free_kg": np.round(A1 @ xf, 2), "used_k3_kg": np.round(A1 @ x3, 2)})
    exdf.to_csv(DATA / "day1_materials.csv", index=False)
    pd.DataFrame({"product": [f"品{c}" for c in "ABCDEFGH"], "order": d1, "make_free": np.round(xf, 2),
                  "make_k3": np.round(x3, 2), **{f"use_mat{k + 1}_kg": A1[k] for k in range(m)}}
                 ).to_csv(DATA / "day1_products.csv", index=False)

    # 確かめ
    grid = []
    rng2 = np.random.default_rng(SEED + 1)
    ranges = [(0.1, 0.3), (0.2, 0.5), (0.5, 0.9)]
    settings = [(8, mm, lo, hi) for mm, (lo, hi) in product([2, 4, 6], ranges)] + \
               [(nn, 4, 0.2, 0.5) for nn in (6, 12)]
    for nn, mm, lo, hi in settings:
        inc, l3, lfr, nfs = [], [], [], []
        for _ in range(N_GRID):
            A, d, b = make(rng2, nn, mm, lo, hi)
            lf, nf, out, _ = day(A, d, b, [3])
            T = b.sum()
            inc.append((out[3] - lf) / T * 100); l3.append(out[3] / T * 100); lfr.append(lf / T * 100); nfs.append(nf)
        inc = np.array(inc)
        grid.append({"n_products": nn, "n_materials": mm, "supply_range": f"{int(lo * 100)}〜{int(hi * 100)}%",
                     "leftover_free_pct": r(np.mean(lfr), 2), "leftover_k3_pct": r(np.mean(l3), 2),
                     "increase_pt_mean": r(inc.mean(), 2), "increase_pt_median": r(np.median(inc), 2),
                     "days_increased_pct": r((inc > 1e-4).mean() * 100, 1), "free_types_mean": r(np.mean(nfs), 2)})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    b3 = byk[byk.k == 3].iloc[0]; bf = byk[byk.k == n].iloc[0]
    main_res = {"base": {"n_products": n, "n_materials": m, "days": N_BASE,
                         "leftover_free_pct_mean": bf.leftover_pct_mean, "leftover_k3_pct_mean": b3.leftover_pct_mean,
                         "increase_k3_pt_mean": b3.increase_pt_mean, "increase_k3_kg_mean": b3.increase_kg_mean,
                         "increase_k3_pt_max": b3.increase_pt_max, "days_increased_k3_pct": b3.days_increased_pct,
                         "supply_kg_mean": r(tot.mean(), 1), "free_types_mean": r(days["free_types"].mean(), 2),
                         "min_types_same_pct": min_types},
                "example_day1": {"supply_kg": r(b1.sum(), 1), "leftover_free_kg": r(b1.sum() - (A1 @ xf).sum(), 2),
                                 "leftover_k3_kg": r(b1.sum() - (A1 @ x3).sum(), 2),
                                 "types_free": int((xf > EPS).sum()), "types_k3": int((x3 > EPS).sum())},
                "grid_summary": {"increase_pt_mean_min": r(gdf.increase_pt_mean.min(), 2),
                                 "increase_pt_mean_max": r(gdf.increase_pt_mean.max(), 2),
                                 "m2_increase_pt_mean_max": r(gdf[gdf.n_materials == 2].increase_pt_mean.max(), 2),
                                 "m6_increase_pt_mean_min": r(gdf[gdf.n_materials == 6].increase_pt_mean.min(), 2),
                                 "m6_increase_pt_mean_max": r(gdf[gdf.n_materials == 6].increase_pt_mean.max(), 2)}}

    # 図1：K ごとの使い残し
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = list(byk.label)
    vals = list(byk.leftover_pct_mean)
    cols = [GRAY, GRAY, ORANGE, GRAY, BLUE]
    bars = ax.bar(labels, vals, color=cols)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("材料の使い残し（届いた量に対する%、150日の平均）")
    ax.set_title("1日に作る品の種類の上限と、いちばん良い計画の使い残し")
    save(fig, "a1332_by_k.png", "出典：" + SRC)

    # 図2：1日目の例
    fig, ax = plt.subplots(figsize=(7, 4))
    xx = np.arange(m); w = 0.27
    ax.bar(xx - w, exdf.supply_kg, w, color=LIGHT, label="届いた量")
    ax.bar(xx, exdf.used_free_kg, w, color=BLUE, label=f"使った量（条件なし、{int((xf > EPS).sum())}種類）")
    ax.bar(xx + w, exdf.used_k3_kg, w, color=ORANGE, label=f"使った量（3種類まで）")
    ax.set_xticks(xx); ax.set_xticklabels(exdf.material)
    ax.set_ylabel("材料の量（kg）"); ax.set_ylim(0, exdf.supply_kg.max() * 1.25)
    ax.set_title("1日目の例：材料ごとの届いた量と使った量")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
    save(fig, "a1332_day1.png", "出典：" + SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.5, 4))
    g8 = gdf[gdf.n_products == 8]
    xx = np.arange(3); w = 0.27
    for j, (rg, c) in enumerate(zip(["10〜30%", "20〜50%", "50〜90%"], [LIGHT, BLUE, INK])):
        v = [g8[(g8.n_materials == mm) & (g8.supply_range == rg)].increase_pt_mean.iloc[0] for mm in (2, 4, 6)]
        bs = ax.bar(xx + (j - 1) * w, v, w, color=c, label=f"届く量：注文に要る量の{rg}")
        for bb, vv in zip(bs, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.3, f"{vv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(["材料2種類", "材料4種類", "材料6種類"])
    ax.set_ylim(0, gdf.increase_pt_mean.max() * 1.2 + 0.5)
    ax.set_ylabel("「3種類まで」で増えた使い残し（ポイント）")
    ax.set_title("材料の種類と届く量で、3種類までの条件の重さは変わる（品8種類、各30日）")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "a1332_grid.png", "出典：" + SRC)

    main_res["run_sec"] = r(time.time() - t0, 1)
    json.dump({k: v for k, v in main_res.items() if k != "run_sec"},
              open(RES / "a1332_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(main_res, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
