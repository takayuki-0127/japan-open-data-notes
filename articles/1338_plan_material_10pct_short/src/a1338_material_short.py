"""1338 材料の上限ぎりぎりまで使ういちばん良い計画は、材料が1割少なく届いたとき、守れなくなる条件が何本出て、良さはどれだけ下がるのか？（架空のデータ）

作成者が置いた架空の工場（品6種類・材料4種類）。品ごとの注文の数と、品1個に要る材料の量を乱数で置く。
材料の上限は「注文を全部作るのに要る量÷T」（T は材料ごとに基本1.5の前後）とし、注文を全部は作れないようにする。
計画の良さ＝作れた個数の合計（注文を超えては作らない）。足りない個数＝注文の合計−作れた個数。
計画は2つ：
  ①いちばん良い計画：材料の上限の中で、作れた個数の合計がいちばん多くなる計画を計算で選ぶ（個数は小数のまま）
  ②注文の比でそろえる計画（比べるための参考）：どの品も注文の同じ割合だけ作り、割合は上限の中でいちばん大きくする
材料が少なく届く場合：(a) 4種類とも1割少ない (b) 1種類だけ1割少ない（4種類それぞれで数えて平均）
届いた材料で計画を守れない（使う量＞届いた量）材料の数を「守れなくなる条件の本数」とする。
守れないときの直し方：
  ・同じ割合で減らす：計画のすべての品を、届いた量に収まるまで同じ割合で減らす
  ・選び直す：届いた量でいちばん良い計画を計算し直す
確かめ：少なく届く割合 5%・10%・20% × 材料の種類 2・4・6 × T 1.2・1.5・2.0 の27通り（各40工場）。seed 1338
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1338
SRC = "架空の工場の作る量の計画（作成者が置いた注文の数・材料の量からの乱数、seed 1338）"
P = 6
BASE = {"short": 0.10, "n_mat": 4, "T": 1.5}
N_BASE, N_GRID = 400, 40
EPS = 1e-7


def r(x, d=4):
    return round(float(x), d)


def make(rng, n_mat, T):
    while True:
        use = rng.random((n_mat, P)) < 0.6
        if use.any(axis=0).all() and (use.sum(axis=1) >= 2).all():
            break
    A = np.where(use, rng.uniform(0.5, 2.0, (n_mat, P)), 0.0)
    d = rng.integers(200, 601, P).astype(float)
    Tm = T * np.exp(rng.uniform(-0.2, 0.2, n_mat))
    b = A @ d / Tm
    return A, d, b


def best(A, d, b):
    res = linprog(-np.ones(P), A_ub=A, b_ub=b, bounds=list(zip(np.zeros(P), d)), method="highs")
    assert res.status == 0
    return res.x


def evaluate(A, d, b, short):
    """1つの工場で、2つの計画と2つの少なく届く場合を数える"""
    x1 = best(A, d, b)
    s = min(1.0, float(np.min(b / (A @ d))))
    x2 = s * d
    v1 = x1.sum()
    out = {"orders": d.sum(), "best_planned": v1, "ratio_planned": x2.sum()}
    u1 = A @ x1
    v_all = best(A, d, b * (1 - short)).sum()  # 届いた量でのいちばん良い計画（4種類とも少ない）
    v_one = []
    for m in range(len(b)):
        b3 = b.copy(); b3[m] *= 1 - short
        # ①が届いた量で守れるなら、①がそのままいちばん良い計画
        v_one.append(v1 if u1[m] <= b3[m] * (1 + EPS) else best(A, d, b3).sum())

    for name, x in [("best", x1), ("ratio", x2)]:
        u = A @ x
        out[f"{name}_tight"] = int((u >= b * (1 - EPS)).sum())
        out[f"{name}_used_pct_mean"] = float((u / b).mean() * 100)
        # (a) 全部の材料が少ない
        b2 = b * (1 - short)
        out[f"{name}_all_viol"] = int((u > b2 * (1 + EPS)).sum())
        f = min(1.0, float(np.min(b2 / np.maximum(u, 1e-12))))
        out[f"{name}_all_scaled"] = f * x.sum()
        # (b) 1種類だけ少ない（種類ごとに数えて平均）
        vs, sc = [], []
        for m in range(len(b)):
            lim = b[m] * (1 - short)
            vs.append(int(u[m] > lim * (1 + EPS)))
            sc.append((min(1.0, lim / u[m]) if u[m] > 0 else 1.0) * x.sum())
        out[f"{name}_one_viol"] = float(np.mean(vs))
        out[f"{name}_one_scaled"] = float(np.mean(sc))
    out["replan_all"] = v_all  # 届いた量でのいちばん良い計画（どちらの計画から直しても同じ）
    out["replan_one"] = float(np.mean(v_one))
    # 選び直した計画は、同じ割合で減らした計画より少なくならない（作りどおり）
    assert v_all >= out["best_all_scaled"] - 1e-6 and v_all >= (1 - short) * v1 - 1e-6
    assert out["replan_one"] >= out["best_one_scaled"] - 1e-6
    return out, x1, x2


def summarize(rows):
    df = pd.DataFrame(rows)
    o = {}
    for name in ["best", "ratio"]:
        planned = df[f"{name}_planned"]
        o[name] = {
            "tight_mean": r(df[f"{name}_tight"].mean(), 3),
            "used_pct_mean": r(df[f"{name}_used_pct_mean"].mean(), 2),
            "all_viol_mean": r(df[f"{name}_all_viol"].mean(), 3),
            "one_viol_share_pct": r(df[f"{name}_one_viol"].mean() * 100, 2),
            "planned_made_pct_of_orders": r((planned / df.orders).mean() * 100, 2),
            # 計画の見込みからの下がり方（%）
            "all_scaled_drop_pct": r(((1 - df[f"{name}_all_scaled"] / planned) * 100).mean(), 2),
            "one_scaled_drop_pct": r(((1 - df[f"{name}_one_scaled"] / planned) * 100).mean(), 2),
            # ①の見込み（いちばん良い計画の見込み）からの下がり方（%）
            "planned_vs_best_planned_pct": r(((1 - planned / df.best_planned) * 100).mean(), 2),
            "all_scaled_vs_best_planned_pct": r(((1 - df[f"{name}_all_scaled"] / df.best_planned) * 100).mean(), 2),
            "one_scaled_vs_best_planned_pct": r(((1 - df[f"{name}_one_scaled"] / df.best_planned) * 100).mean(), 2),
        }
    ra = (1 - df.replan_all / df.best_planned) * 100
    ro = (1 - df.replan_one / df.best_planned) * 100
    o["best"]["all_replan_drop_pct"] = r(ra.mean(), 2)
    o["best"]["one_replan_drop_pct"] = r(ro.mean(), 2)
    o["best"]["all_replan_drop_min_max_pct"] = [r(ra.min(), 2), r(ra.max(), 2)]
    o["best"]["one_replan_drop_min_max_pct"] = [r(ro.min(), 2), r(ro.max(), 2)]
    return o, df


def main():
    t0 = time.time()
    # (1) 基本：400工場
    rows, ex = [], None
    for k in range(N_BASE):
        rng = np.random.default_rng([SEED, 1, k])
        A, d, b = make(rng, BASE["n_mat"], BASE["T"])
        o, x1, x2 = evaluate(A, d, b, BASE["short"])
        rows.append(o)
        if k == 0:
            ex = (A, d, b, x1, x2, o)
    base, bdf = summarize(rows)
    bdf.round(4).rename_axis("factory").to_csv(RES / "base_factories.csv")
    tight_dist = {name: {str(t): r((bdf[f"{name}_tight"] == t).mean() * 100, 2) for t in range(0, BASE["n_mat"] + 1)}
                  for name in ["best", "ratio"]}
    viol_dist = {name: {str(t): r((bdf[f"{name}_all_viol"] == t).mean() * 100, 2) for t in range(0, BASE["n_mat"] + 1)}
                 for name in ["best", "ratio"]}
    # 品が注文どおり作れる（注文の上限に当たる）品の数（①）
    # 1工場目（data）
    A, d, b, x1, x2, o1 = ex
    prod = pd.DataFrame({"item": [f"品{c}" for c in "ABCDEF"], "orders": d.astype(int),
                         "best_plan": np.round(x1, 2), "ratio_plan": np.round(x2, 2)})
    for m in range(len(b)):
        prod[f"mat{m + 1}_per_item_kg"] = np.round(A[m], 3)
    prod.to_csv(DATA / "factory1_items.csv", index=False)
    mats = pd.DataFrame({"material": [f"材料{m + 1}" for m in range(len(b))], "limit_kg": np.round(b, 2),
                         "best_used_kg": np.round(A @ x1, 2), "ratio_used_kg": np.round(A @ x2, 2),
                         "best_used_pct": np.round(A @ x1 / b * 100, 2), "ratio_used_pct": np.round(A @ x2 / b * 100, 2)})
    mats.to_csv(DATA / "factory1_materials.csv", index=False)
    example = {k: (r(v, 2) if isinstance(v, float) else v) for k, v in o1.items()}

    # (2) 確かめ：27通り
    grid = []
    for short in [0.05, 0.10, 0.20]:
        for n_mat in [2, 4, 6]:
            for T in [1.2, 1.5, 2.0]:
                rr = []
                for k in range(N_GRID):
                    rng = np.random.default_rng([SEED, 2, int(short * 100), n_mat, int(T * 10), k])
                    A, d, b = make(rng, n_mat, T)
                    rr.append(evaluate(A, d, b, short)[0])
                s, _ = summarize(rr)
                grid.append({"short_pct": int(short * 100), "n_mat": n_mat, "T": T,
                             "best_tight_mean": s["best"]["tight_mean"], "ratio_tight_mean": s["ratio"]["tight_mean"],
                             "best_all_viol_mean": s["best"]["all_viol_mean"], "ratio_all_viol_mean": s["ratio"]["all_viol_mean"],
                             "best_one_viol_share_pct": s["best"]["one_viol_share_pct"],
                             "ratio_one_viol_share_pct": s["ratio"]["one_viol_share_pct"],
                             "best_all_scaled_drop_pct": s["best"]["all_scaled_drop_pct"],
                             "best_all_replan_drop_pct": s["best"]["all_replan_drop_pct"],
                             "best_one_scaled_drop_pct": s["best"]["one_scaled_drop_pct"],
                             "best_one_replan_drop_pct": s["best"]["one_replan_drop_pct"],
                             "ratio_one_scaled_drop_pct": s["ratio"]["one_scaled_drop_pct"],
                             "ratio_planned_vs_best_pct": s["ratio"]["planned_vs_best_planned_pct"],
                             "best_all_scaled_vs_ratio_planned_pct": r((1 - s["best"]["all_scaled_vs_best_planned_pct"] / 100) / (1 - s["ratio"]["planned_vs_best_planned_pct"] / 100) * 100 - 100, 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(col, sub=None):
        g = grid if sub is None else sub
        return [r(g[col].min(), 2), r(g[col].max(), 2)]

    base["best_all_scaled_vs_ratio_planned_pct"] = r((1 - base["best"]["all_scaled_vs_best_planned_pct"] / 100) / (1 - base["ratio"]["planned_vs_best_planned_pct"] / 100) * 100 - 100, 2)
    out = {"base": {**BASE, "n_factories": N_BASE, **base, "tight_dist_pct": tight_dist, "all_viol_dist_pct": viol_dist},
           "example_factory1": example,
           "grid_summary": {
               "n_configs": int(len(grid)),
               "best_tight_mean_range": rg("best_tight_mean"),
               "ratio_tight_mean_range": rg("ratio_tight_mean"),
               "best_one_viol_share_range": rg("best_one_viol_share_pct"),
               "ratio_one_viol_share_range": rg("ratio_one_viol_share_pct"),
               "best_all_replan_drop_range": rg("best_all_replan_drop_pct"),
               "best_one_replan_drop_range": rg("best_one_replan_drop_pct"),
               "best_one_scaled_drop_range": rg("best_one_scaled_drop_pct"),
               "by_short_best_all_replan_drop": {str(s): rg("best_all_replan_drop_pct", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "by_short_best_one_replan_drop": {str(s): rg("best_one_replan_drop_pct", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "by_short_best_one_scaled_drop": {str(s): rg("best_one_scaled_drop_pct", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "configs_one_replan_less_than_scaled": int((grid.best_one_replan_drop_pct < grid.best_one_scaled_drop_pct).sum()),
               "configs_best_tight_more_than_ratio": int((grid.best_tight_mean > grid.ratio_tight_mean).sum()),
               "best_all_viol_mean_range": rg("best_all_viol_mean"),
               "ratio_all_viol_mean_range": rg("ratio_all_viol_mean"),
               "ratio_planned_vs_best_range": rg("ratio_planned_vs_best_pct"),
               "by_short_best_all_scaled_vs_ratio_planned": {str(s): rg("best_all_scaled_vs_ratio_planned_pct", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "by_short_best_all_viol_mean": {str(s): rg("best_all_viol_mean", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "by_short_ratio_all_viol_mean": {str(s): rg("ratio_all_viol_mean", grid[grid.short_pct == s]) for s in [5, 10, 20]},
               "configs_best_all_viol_more_than_ratio": int((grid.best_all_viol_mean > grid.ratio_all_viol_mean).sum())}}
    json.dump(out, open(RES / "a1338_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：1工場目の材料ごとの使う量（上限に対する%）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    nb = len(mats)
    xs = np.arange(nb); w = 0.38
    ax.bar(xs - w / 2, mats.best_used_pct, w, color=BLUE, label="①いちばん良い計画")
    ax.bar(xs + w / 2, mats.ratio_used_pct, w, color=LIGHT, label="②注文の比でそろえる計画")
    ax.axhline(100, color=GRAY, lw=1, ls="--"); ax.axhline(90, color=ORANGE, lw=1, ls="--")
    ax.text(nb - 0.45, 88, "1割少なく\n届いた量", color=ORANGE, fontsize=8, ha="left", va="top")
    ax.text(nb - 0.45, 101, "上限", color=GRAY, fontsize=8, ha="left")
    ax.set_xlim(-0.6, nb + 0.4)
    ax.set_xticks(xs, mats.material); ax.set_ylim(0, 115); ax.set_ylabel("使う量÷材料の上限（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"1工場目：①は{o1['best_tight']}種類、②は{o1['ratio_tight']}種類の材料を上限まで使う")
    save(fig, "a1338_factory1_materials.png", SRC + "。1工場目（品6種類・材料4種類）", y=-0.05)

    # 図2：基本の400工場で、作れた個数の下がり方
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labs = ["4種類とも1割少ない", "1種類だけ1割少ない"]
    bb = base["best"]
    vals = {"①を同じ割合で減らす": [bb["all_scaled_drop_pct"], bb["one_scaled_drop_pct"]],
            "選び直す": [bb["all_replan_drop_pct"], bb["one_replan_drop_pct"]]}
    xs = np.arange(2); w = 0.36
    for i, (k, v) in enumerate(vals.items()):
        bars = ax.bar(xs + (i - 0.5) * w, v, w, color=[ORANGE, BLUE][i], label=k)
        for xx, vv in zip(xs + (i - 0.5) * w, v):
            ax.text(xx, vv + 0.2, f"{vv}%", ha="center", fontsize=9)
    ax.set_xticks(xs, labs); ax.set_ylim(0, 12); ax.set_ylabel("①の見込みから下がった作れた個数（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("1種類だけ少ないとき、選び直すと下がり方は同じ割合で減らすより小さい")
    save(fig, "a1338_drop.png", SRC + f"。基本の{N_BASE}工場の平均", y=-0.05)

    # 図3：材料の種類の数と、4種類とも1割少ないときに守れなくなる材料の数（T1.5）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    sub = grid[(grid.short_pct == 10) & (grid["T"] == 1.5)]
    ax.plot(sub.n_mat, sub.best_all_viol_mean, marker="o", color=BLUE, label="①いちばん良い計画")
    ax.plot(sub.n_mat, sub.ratio_all_viol_mean, marker="s", color=GRAY, label="②注文の比でそろえる計画")
    ax.plot(sub.n_mat, sub.n_mat, ls=":", color=GRAY, lw=1, label="材料の種類の数")
    for xx, yy in zip(sub.n_mat, sub.best_all_viol_mean):
        ax.text(xx, yy + 0.25, f"{yy:.3f}", ha="center", fontsize=8, color=BLUE)
    for xx, yy in zip(sub.n_mat, sub.ratio_all_viol_mean):
        ax.text(xx, yy - 0.45, f"{yy:.3f}", ha="center", fontsize=8, color=GRAY)
    ax.set_xticks([2, 4, 6]); ax.set_xlabel("材料の種類の数"); ax.set_ylim(0, 6.5)
    ax.set_ylabel("守れなくなる材料の数（平均）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("どの材料も1割少ないとき、①は②より多くの材料で計画を守れない")
    save(fig, "a1338_viol_by_mats.png", SRC + f"。品6種類・T1.5・各{N_GRID}工場の平均", y=-0.05)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
