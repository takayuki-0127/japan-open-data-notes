"""1336 先月の数字でいちばん良かった計画を今月もそのまま使うと、今月の数字で選び直した計画より、使い残しや足りない量はどれだけ増えるのか？（架空のデータ）

作成者が置いた架空の工場。重さで量る品8種類（品A〜H）を、材料3種類で作る。品1kgあたりの材料（0.1〜0.6kg）と、月ごとに届く材料の量（決まった量）を置く。
品ごとの月の注文の量は、品ごとの平均（50〜150kg）のまわりで振れ、前の月と関係を持つ（前の月との関係の強さと、振れの大きさを置く）。
作る量の計画：作る量は注文の量まで（注文を超えて作らない）、材料の量の中で、足りない量（注文の量 − 作る量の合計）がいちばん少ない計画を選ぶ。
同じ足りない量の計画が複数あるときは、材料の使い残しが少ない方を選ぶ。
今月の計画の比べ方：
 ①選び直し：今月の注文の量でいちばん良い計画
 ②使い回し：先月の注文の量でいちばん良かった計画をそのまま作る（注文を超えた分は作りすぎ）
 ③使い回し・注文で頭打ち：先月の計画を、今月の注文の量を超えない所で止める
物差し：足りない量・作りすぎた量・材料の使い残し（3種類の合計kg）
(1) 基本（前の月との関係0.5、振れ20%、材料は平均の注文の85%分）：60工場×25か月（24回の使い回し）
(2) 確かめ：前の月との関係 0・0.5・0.8・0.95・1.0 × 振れ 10・20・30%（各20工場×13か月）、材料 70・100%（基本の関係と振れ）
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1336
SRC = "架空の工場の作る量の計画（作成者が置いた材料・注文の振れからの乱数、seed 1336）"
J, I = 8, 3
ITEMS = [f"品{c}" for c in "ABCDEFGH"]
EPS = 1e-4


def r(x, d=4):
    return None if x is None else round(float(x), d)


def factory(rng, tight):
    A = rng.integers(1, 7, size=(I, J)) / 10.0
    mu = rng.integers(50, 151, size=J).astype(float)
    b = np.floor(A @ mu * tight)
    return A, mu, b


def orders(rng, mu, months, rho, sd):
    z = np.zeros((months, J))
    z[0] = rng.standard_normal(J)
    for t in range(1, months):
        z[t] = rho * z[t - 1] + np.sqrt(max(0.0, 1 - rho ** 2)) * rng.standard_normal(J)
    s = np.sqrt(np.log(1 + sd ** 2))  # 振れ（変動係数）sd になる対数の標準偏差
    return np.round(mu * np.exp(s * z - s ** 2 / 2), 1)


def best_plan(A, b, d):
    # 作る量を最大（足りない量を最小）、同じなら使う材料を最大（使い残しを最小）。
    # 材料の重みは EPS と小さく、作る量を1kg減らして材料を多く使う計画は選ばれない
    c = -(1.0 + EPS * A.sum(0))
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.c_[np.zeros(J), d], method="highs")
    return np.round(res.x, 6)


def measure(A, b, d, x):
    short = np.maximum(d - x, 0).sum()
    over = np.maximum(x - d, 0).sum()
    left = (b - A @ x).sum()
    return short, over, left


def run(rng, factories, months, rho, sd, tight, keep_rows=False):
    rows = []
    for f in range(factories):
        A, mu, b = factory(rng, tight)
        D = orders(rng, mu, months, rho, sd)
        plans = [best_plan(A, b, D[t]) for t in range(months)]
        for t in range(1, months):
            d, prev, now = D[t], plans[t - 1], plans[t]
            s1, o1, l1 = measure(A, b, d, now)
            s2, o2, l2 = measure(A, b, d, prev)
            s3, o3, l3 = measure(A, b, d, np.minimum(prev, d))
            rows.append({"factory": f + 1, "month": t + 1, "orders": d.sum(),
                         "short_new": s1, "over_new": o1, "left_new": l1,
                         "short_reuse": s2, "over_reuse": o2, "left_reuse": l2,
                         "short_capped": s3, "over_capped": o3, "left_capped": l3,
                         "made_new": now.sum(), "made_prev": prev.sum(),
                         "items_changed": int((np.abs(now - prev) > 1e-6).sum()),
                         "kg_moved": float(np.abs(now - prev).sum()) / 2})
    return pd.DataFrame(rows)


def summarize(df):
    m = df.mean(numeric_only=True)
    worse_short = (df["short_reuse"] > df["short_new"]).mean() * 100
    return {
        "months": int(len(df)),
        "orders_mean": r(m["orders"], 2),
        "short_new_mean": r(m["short_new"], 2), "short_reuse_mean": r(m["short_reuse"], 2),
        "short_increase_kg": r(m["short_reuse"] - m["short_new"], 2),
        "short_increase_pct": r((m["short_reuse"] / m["short_new"] - 1) * 100, 2) if m["short_new"] > 0 else None,
        "over_reuse_mean": r(m["over_reuse"], 2),
        "left_new_mean_kg": r(m["left_new"], 2), "left_reuse_mean_kg": r(m["left_reuse"], 2),
        "left_capped_mean_kg": r(m["left_capped"], 2),
        "left_capped_increase_kg": r(m["left_capped"] - m["left_new"], 2),
        "left_capped_over_new_ratio": r(m["left_capped"] / m["left_new"], 3) if m["left_new"] > 0 else None,
        "reuse_more_short_months_pct": r(worse_short, 2),
        "reuse_same_short_months_pct": r((df["short_reuse"] == df["short_new"]).mean() * 100, 2),
        "short_increase_median_kg": r(np.median(df["short_reuse"] - df["short_new"]), 2),
        "short_increase_p90_kg": r(np.percentile(df["short_reuse"] - df["short_new"], 90), 2),
        "made_now_minus_prev_mean_kg": r(m["made_new"] - m["made_prev"], 2),
        "identity_holds": bool(np.allclose(df["short_reuse"] - df["short_new"], df["over_reuse"] + df["made_new"] - df["made_prev"], atol=1e-4)),
        "items_changed_mean": r(m["items_changed"], 3),
        "kg_moved_mean": r(m["kg_moved"], 2),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base = run(rng, 60, 25, 0.5, 0.2, 0.85)
    base.to_csv(DATA / "months_base.csv", index=False)
    bsum = summarize(base)

    grid = []
    for rho in [0.0, 0.5, 0.8, 0.95, 1.0]:
        for sd in [0.1, 0.2, 0.3]:
            g = run(rng, 20, 13, rho, sd, 0.85)
            grid.append({"rho": rho, "spread_pct": int(sd * 100), "material_pct": 85, **summarize(g)})
    for tight in [0.7, 1.0]:
        g = run(rng, 20, 13, 0.5, 0.2, tight)
        grid.append({"rho": 0.5, "spread_pct": 20, "material_pct": int(tight * 100), **summarize(g)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g85 = grid[(grid["material_pct"] == 85) & (grid["rho"] < 1.0)]
    g1 = grid[grid["rho"] == 1.0]

    main_json = {
        "setting": {"items": J, "materials": I, "material_kg_per_kg": "0.1〜0.6kg（0.1刻み、工場ごと）", "mean_orders_kg": "品ごとに50〜150kg（工場ごと）",
                    "link_to_last_month": 0.5, "spread_pct": 20, "material_pct_of_mean_orders": 85,
                    "factories": 60, "months": 25, "grid_factories": 20, "grid_months": 13, "seed": SEED},
        "base": bsum,
        "grid_rho_lt1_material85": {
            "short_increase_pct_range": [r(g85["short_increase_pct"].min(), 2), r(g85["short_increase_pct"].max(), 2)],
            "short_increase_kg_range": [r(g85["short_increase_kg"].min(), 2), r(g85["short_increase_kg"].max(), 2)],
            "over_reuse_range": [r(g85["over_reuse_mean"].min(), 2), r(g85["over_reuse_mean"].max(), 2)],
            "left_capped_over_new_ratio_range": [r(g85["left_capped_over_new_ratio"].min(), 3), r(g85["left_capped_over_new_ratio"].max(), 3)],
        },
        "grid_rho1_all_zero": bool((g1["short_increase_kg"] == 0).all() and (g1["over_reuse_mean"] == 0).all()),
    }
    with open(RES / "a1336_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：基本の3つの計画の比べ
    lab = ["①選び直し", "②使い回し", "③使い回し・\n注文で頭打ち"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    vals = [(["short_new_mean", "short_reuse_mean", "short_reuse_mean"], "足りない量（kg／月）", "{:.2f}"),
            ([None, "over_reuse_mean", None], "作りすぎた量（kg／月）", "{:.2f}"),
            (["left_new_mean_kg", "left_reuse_mean_kg", "left_capped_mean_kg"], "材料の使い残し（kg／月）", "{:.2f}")]
    for ax, (keys, title, fmt) in zip(axes, vals):
        v = [bsum[k] if k else 0.0 for k in keys]
        bars = ax.bar(range(3), v, color=[BLUE, ORANGE, GRAY])
        for bb, vv in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + max(v) * 0.02, fmt.format(vv), ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(3), lab, fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(v) * 1.18)
    fig.suptitle("今月の計画の比べ（基本：60工場×24か月の平均）", y=1.02)
    save(fig, "a1336_base.png", SRC)

    # 図2：関係の強さと振れで、足りない量の増え方
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rhos = [0.0, 0.5, 0.8, 0.95, 1.0]
    xx = np.arange(len(rhos))
    for i, (sd, col) in enumerate([(10, GREEN), (20, BLUE), (30, ORANGE)]):
        sub = grid[(grid["spread_pct"] == sd) & (grid["material_pct"] == 85)].set_index("rho").loc[rhos]
        bars = ax.bar(xx + (i - 1) * 0.27, sub["short_increase_pct"], 0.27, color=col, label=f"振れ{sd}%")
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.5, f"{bb.get_height():.2f}", ha="center", fontsize=6.3, color=INK)
    ax.set_xticks(xx, [f"{x:g}" for x in rhos])
    ax.set_xlabel("今月の注文と先月の注文の関係の強さ（1は毎月同じ）")
    ax.set_ylabel("使い回しで増えた足りない量（%）")
    ax.set_ylim(0, g85["short_increase_pct"].max() * 1.15)
    ax.set_title("足りない量の増え方（選び直しに対して、各20工場×12か月）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1336_grid_short.png", SRC)

    # 図3：作りすぎた量
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, (sd, col) in enumerate([(10, GREEN), (20, BLUE), (30, ORANGE)]):
        sub = grid[(grid["spread_pct"] == sd) & (grid["material_pct"] == 85)].set_index("rho").loc[rhos]
        bars = ax.bar(xx + (i - 1) * 0.27, sub["over_reuse_mean"], 0.27, color=col, label=f"振れ{sd}%")
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{bb.get_height():.2f}", ha="center", fontsize=6.3, color=INK)
    ax.set_xticks(xx, [f"{x:g}" for x in rhos])
    ax.set_xlabel("今月の注文と先月の注文の関係の強さ（1は毎月同じ）")
    ax.set_ylabel("使い回しで作りすぎた量（kg／月）")
    ax.set_ylim(0, g85["over_reuse_mean"].max() * 1.15)
    ax.set_title("注文を超えて作った量（各20工場×12か月）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1336_grid_over.png", SRC)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
