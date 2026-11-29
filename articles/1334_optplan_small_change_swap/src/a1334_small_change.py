"""1334 見込みの数字の1つを少し変えただけでいちばん良い計画が別の計画に入れかわるとき、作る量の中身はどれだけ入れかわり、良さはどれだけ変わるのか？（架空のデータ）

作成者が置いた架空の工場。品A〜Hの8品を、材料1〜4の4種類から作る（作る量は個で数え、小数のままとした）。
  工場ごとに、品ごとの注文の数（40〜120個）・品1個に要る材料の量（1〜4kg、品ごとに使わない材料もある）・
  届く材料の量（注文を全部作るのに要る量の20〜50%。材料ごとに違う）を乱数で置く。
計画の良さ＝作れた個数の合計（注文を超えては作らない）。足りない個数＝注文の合計−作れた個数。
いちばん良い計画＝材料の上限の中で、作れた個数の合計がいちばん多い作る量（計算で選ぶ）。
見込みの数字（品1個に要る材料の量のうち0でないもの、届く材料の量）を1つだけ ±1%・±5% 変えて選び直し、
  ・いちばん良い計画が入れかわったか（品ごとの「作らない／途中まで作る／注文いっぱいまで作る」の形が1品でも変わったら「入れかわった」）
  ・動いた量＝作る量の差の絶対値の合計の半分÷元の作る量の合計
  ・良さの変化＝作れた個数の合計の変化÷元の作れた個数の合計
を数える。いちばん良い計画が1つに決まらない工場は除いた（計算の目的を1e-6だけ乱数でずらして2回解き直し、作る量が0.01個より大きく変わったら「1つに決まらない」）。
入れかわった場合は、変えた後の計画も同じ方法で1つに決まることを確かめた。
基本は100工場。確かめ：品の数 5・8・12 × 材料の種類 2・4・6（+1%・+5%、各20工場）。seed 1334
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1334
SRC = "架空の工場の作る量の計画（作成者が置いた注文の数・材料の量からの乱数、seed 1334）"
N_BASE, N_GRID = 100, 20
SIZES = [-0.05, -0.01, 0.01, 0.05]
EPS = 1e-6
TIE = 1e-2


def r(x, d=4):
    return round(float(x), d) + 0.0


def make(rng, n, m):
    while True:
        mask = rng.random((m, n)) < 0.6
        if mask.any(axis=0).all() and (mask.sum(axis=1) >= 2).all():
            break
    A = np.round(rng.uniform(1, 4, (m, n)), 2) * mask
    d = rng.integers(40, 121, n).astype(float)
    b = np.round(A @ d * rng.uniform(0.2, 0.5, m), 1)
    return A, d, b


def solve(A, d, b, c=None):
    n = len(d)
    c = -np.ones(n) if c is None else c
    res = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(np.zeros(n), d)), method="highs")
    return np.clip(res.x, 0, d)


def state(x, d):
    """品ごとの形：0＝作らない、1＝途中まで、2＝注文いっぱいまで"""
    return np.where(x <= EPS, 0, np.where(x >= d - EPS, 2, 1))


def unique(A, d, b, x, rng):
    for _ in range(2):
        c = -np.ones(len(d)) + rng.uniform(-1e-6, 1e-6, len(d))
        if np.abs(solve(A, d, b, c) - x).sum() > TIE:
            return False
    return True


def factory_changes(A, d, b, x0, sizes, rng, fid):
    rows = []
    m, n = A.shape
    tot0 = x0.sum()
    st0 = state(x0, d)
    targets = [("use", k, i) for k in range(m) for i in range(n) if A[k, i] > 0] + [("supply", k, -1) for k in range(m)]
    for kind, k, i in targets:
        for s in sizes:
            A2, b2 = A.copy(), b.copy()
            if kind == "use":
                A2[k, i] *= 1 + s
            else:
                b2[k] *= 1 + s
            x1 = solve(A2, d, b2)
            switched = bool((state(x1, d) != st0).any())
            uniq = unique(A2, d, b2, x1, rng) if switched else True
            rows.append({"factory": fid, "kind": "1個に要る材料の量" if kind == "use" else "届く材料の量",
                         "material": k + 1, "product": "" if i < 0 else "ABCDEFGHIJKL"[i], "change_pct": r(s * 100, 0),
                         "switched": switched, "unique_after": uniq,
                         "moved_pct": r(0.5 * np.abs(x1 - x0).sum() / tot0 * 100),
                         "good_change_pct": r((x1.sum() - tot0) / tot0 * 100),
                         "products_changed": int((np.abs(x1 - x0) > 0.01).sum())})
    return rows


def run(rng, n, m, nf, sizes, keep_example=False):
    rows, made, ex, skipped = [], 0, None, 0
    while made < nf:
        A, d, b = make(rng, n, m)
        x0 = solve(A, d, b)
        if not unique(A, d, b, x0, rng):
            skipped += 1
            continue
        made += 1
        rr = factory_changes(A, d, b, x0, sizes, rng, made)
        rows += rr
        if keep_example and ex is None:
            sw5 = [q for q in rr if abs(q["change_pct"]) == 5 and q["switched"] and q["unique_after"] and q["moved_pct"] >= 10]
            if sw5:
                ex = (A, d, b, x0, rr, made)
    return pd.DataFrame(rows), ex, skipped


def summ(df):
    ok = df[df.unique_after]
    sw = ok[ok.switched]
    ns = ok[~ok.switched]
    ratio = sw.moved_pct / sw.good_change_pct.abs().clip(lower=1e-9)
    return {"changes": len(df), "excluded_not_unique": int((~df.unique_after).sum()),
            "switched_count": int(len(sw)), "switched_pct": r(ok.switched.mean() * 100, 2),
            "moved_over_good_median_switched": r(ratio.median(), 1) if len(sw) else None,
            "moved_pct_median_switched": r(sw.moved_pct.median(), 2) if len(sw) else None,
            "moved_pct_p90_switched": r(sw.moved_pct.quantile(0.9), 2) if len(sw) else None,
            "moved_pct_max_switched": r(sw.moved_pct.max(), 2) if len(sw) else None,
            "absgood_pct_median_switched": r(sw.good_change_pct.abs().median(), 3) if len(sw) else None,
            "absgood_pct_max_switched": r(sw.good_change_pct.abs().max(), 3) if len(sw) else None,
            "moved_pct_median_not_switched": r(ns.moved_pct.median(), 2),
            "absgood_pct_median_not_switched": r(ns.good_change_pct.abs().median(), 3),
            "moved_ge10_pct_of_switched": r((sw.moved_pct >= 10).mean() * 100, 1) if len(sw) else None}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, ex, skipped = run(rng, 8, 4, N_BASE, SIZES, keep_example=True)
    df.to_csv(DATA / "base_changes.csv", index=False)
    by = []
    for s in SIZES:
        v = summ(df[df.change_pct == r(s * 100, 0)])
        by.append({"change_pct": r(s * 100, 0), **v})
    for lab, sub in (("±1%", df[df.change_pct.abs() == 1]), ("±5%", df[df.change_pct.abs() == 5])):
        by.append({"change_pct": lab, **summ(sub)})
    bdf = pd.DataFrame(by)
    bdf.to_csv(RES / "base_by_size.csv", index=False)
    s1 = summ(df[df.change_pct.abs() == 1]); s5 = summ(df[df.change_pct.abs() == 5])
    ok = df[df.unique_after]
    sw1 = ok[(ok.change_pct.abs() == 1) & ok.switched]
    kinds = {}
    for kd in ("1個に要る材料の量", "届く材料の量"):
        sub = df[(df.kind == kd) & (df.change_pct.abs() == 1)]
        kinds[kd] = summ(sub)

    # 例：±1% で入れかわった中で動いた量がいちばん大きい場合
    A, d, b, x0, rr, exfid = ex
    exr = pd.DataFrame(rr)
    exr = exr[(exr.change_pct.abs() == 5) & exr.switched & exr.unique_after]
    pick = exr.sort_values(["moved_pct", "material"], ascending=[False, True]).iloc[0] if len(exr) else None
    exinfo = {}
    if pick is not None:
        A2, b2 = A.copy(), b.copy()
        if pick.kind == "届く材料の量":
            b2[pick.material - 1] *= 1 + pick.change_pct / 100
        else:
            A2[pick.material - 1, "ABCDEFGH".index(pick["product"])] *= 1 + pick.change_pct / 100
        x1 = solve(A2, d, b2)
        pd.DataFrame({"product": [f"品{c}" for c in "ABCDEFGH"], "order": d, "make_before": np.round(x0, 2),
                      "make_after": np.round(x1, 2), **{f"use_mat{k + 1}_kg": A[k] for k in range(4)}}
                     ).to_csv(DATA / "example_factory_plans.csv", index=False)
        pd.DataFrame({"material": [f"材料{k + 1}" for k in range(4)], "supply_kg": b}).to_csv(DATA / "example_factory_supply.csv", index=False)
        exinfo = {"factory": int(exfid), "kind": pick.kind, "material": int(pick.material), "product": pick["product"], "change_pct": r(pick.change_pct, 0),
                  "moved_pct": r(pick.moved_pct, 2), "good_change_pct": r(pick.good_change_pct, 3),
                  "made_before": r(x0.sum(), 2), "made_after": r(x1.sum(), 2), "orders_total": r(d.sum(), 0),
                  "types_before": int((x0 > EPS).sum()), "types_after": int((x1 > EPS).sum()),
                  "products_changed": int(pick.products_changed)}

    # 確かめ
    rng2 = np.random.default_rng(SEED + 1)
    grid = []
    for n in (5, 8, 12):
        for m in (2, 4, 6):
            g, _, sk = run(rng2, n, m, N_GRID, [0.01, 0.05])
            for s in (1, 5):
                grid.append({"n_products": n, "n_materials": m, "change_pct": s, "skipped_not_unique_factories": sk,
                             **summ(g[g.change_pct == s])})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    g1 = gdf[gdf.change_pct == 1]
    g5 = gdf[gdf.change_pct == 5]

    main_res = {"base": {"factories": N_BASE, "skipped_not_unique_factories": skipped,
                         "numbers_per_factory_mean": r(len(df) / len(SIZES) / N_BASE, 2),
                         "pm1": s1, "pm5": s5, "pm1_by_kind": kinds,
                         "pm1_switched_count": int(len(sw1))},
                "example": exinfo,
                "grid_summary": {"pm1_switched_pct_min": r(g1.switched_pct.min(), 2), "pm1_switched_pct_max": r(g1.switched_pct.max(), 2),
                                 "pm1_switched_count_total": int(g1.switched_count.sum()),
                                 "pm1_absgood_max_switched_max": r(g1.absgood_pct_max_switched.max(), 3),
                                 "pm5_switched_pct_min": r(g5.switched_pct.min(), 2), "pm5_switched_pct_max": r(g5.switched_pct.max(), 2),
                                 "pm5_moved_p90_switched_min": r(g5.moved_pct_p90_switched.min(), 2),
                                 "pm5_moved_p90_switched_max": r(g5.moved_pct_p90_switched.max(), 2),
                                 "pm5_moved_max_switched_max": r(g5.moved_pct_max_switched.max(), 2),
                                 "pm5_absgood_median_switched_min": r(g5.absgood_pct_median_switched.min(), 3),
                                 "pm5_absgood_median_switched_max": r(g5.absgood_pct_median_switched.max(), 3),
                                 "pm5_absgood_max_switched_max": r(g5.absgood_pct_max_switched.max(), 3)}}

    # 図1：例
    if pick is not None:
        fig, ax = plt.subplots(figsize=(8, 4))
        xx = np.arange(8); w = 0.38
        b1 = ax.bar(xx - w / 2, x0, w, color=BLUE, label=f"元の計画（合計{x0.sum():.2f}個）")
        b2_ = ax.bar(xx + w / 2, x1, w, color=ORANGE, label=f"変えた後の計画（合計{x1.sum():.2f}個）")
        ax.set_xticks(xx); ax.set_xticklabels([f"品{c}" for c in "ABCDEFGH"])
        ax.set_ylabel("作る量（個）"); ax.set_ylim(0, max(x0.max(), x1.max()) * 1.25)
        tgt = f"材料{exinfo['material']}の届く量" if exinfo["kind"] == "届く材料の量" else f"品{exinfo['product']}1個に要る材料{exinfo['material']}"
        ax.set_title(f"例（工場{exinfo['factory']}）：{tgt}を{exinfo['change_pct']:+.0f}%変えると（動いた量{exinfo['moved_pct']:.2f}%）", fontsize=12)
        ax.legend(fontsize=9, frameon=False, loc="upper left")
        save(fig, "a1334_example.png", "出典：" + SRC)

    # 図2：動いた量と良さの変化
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for s, c, mk in ((5, ORANGE, "s"), (1, BLUE, "o")):
        sub = ok[(ok.change_pct.abs() == s)]
        ax.scatter(sub[~sub.switched].moved_pct, sub[~sub.switched].good_change_pct.abs(), s=8, color=c, alpha=0.25, marker=mk,
                   label=f"±{s}%：入れかわらない")
        ax.scatter(sub[sub.switched].moved_pct, sub[sub.switched].good_change_pct.abs(), s=22, facecolor="white", edgecolor=c,
                   marker=mk, label=f"±{s}%：入れかわった")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("作る量の動いた割合（%）")
    ax.set_ylabel("良さ（作れた個数の合計）の変化の大きさ（%）")
    ax.set_title("見込みの数字を1つ変えたときの、作る量の動きと良さの変化（100工場）", fontsize=12)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1334_moved_vs_good.png", "出典：" + SRC)

    # 図3：確かめ（+5%）
    g5 = gdf[gdf.change_pct == 5]
    fig, ax = plt.subplots(figsize=(8, 4))
    xx = np.arange(3); w = 0.27
    for j, (n, c) in enumerate(zip((5, 8, 12), (LIGHT, BLUE, INK))):
        v = [g5[(g5.n_products == n) & (g5.n_materials == m)].moved_pct_p90_switched.iloc[0] for m in (2, 4, 6)]
        v = [0 if (vv is None or pd.isna(vv)) else vv for vv in v]
        bs = ax.bar(xx + (j - 1) * w, v, w, color=c, label=f"品{n}種類")
        for bb, vv in zip(bs, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.5, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(["材料2種類", "材料4種類", "材料6種類"])
    ax.set_ylim(0, g5.moved_pct_p90_switched.max() * 1.25)
    ax.set_ylabel("動いた量の90%点（%、入れかわった場合）")
    ax.set_title("+5%で計画が入れかわったときの、作る量の動いた割合（各20工場）", fontsize=12)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1334_grid.png", "出典：" + SRC)

    json.dump(main_res, open(RES / "a1334_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(main_res, ensure_ascii=False, default=float))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
