"""1339 注文の多い場合・ふつうの場合・少ない場合のそれぞれでいちばん良い計画を立てて平均した計画は、3つの場合をまとめて考えて選んだ計画より、どれだけ悪いのか？（架空のデータ）

作成者が置いた架空の工場（品6種類・材料3種類）。作る量は注文が分かる前に決める。
注文は3つの場合のどれかになる：多い（ふつうの1.5倍、確率25%）・ふつう（確率50%）・少ない（0.7倍、確率25%）。
品ごとの注文＝品ごとのふつうの注文×場合の倍率×品ごとの振れ（対数で標準偏差0.15）。
材料の上限＝ふつうの注文を全部作るのに要る量×1.1（注文の多い場合は全部は作れない）。
計画の悪さ＝外れた個数＝足りない個数＋作りすぎた個数（どちらも1個を同じ1個と数える）。3つの場合の確率で重みを付けた平均で比べる。
計画は3つ：
  ①場合ごとの計画の平均：3つの場合のそれぞれで、外れた個数がいちばん少ない計画を計算で選び、確率の重みで平均する
  ②まとめて選んだ計画：3つの場合の外れた個数の重み付きの平均がいちばん少ない計画を、計算で1つ選ぶ
  ③ふつうの場合だけの計画（参考）
②は①を含むすべての計画の中で重み付きの平均がいちばん少ないものなので、①が②より良くなることはない（作りどおり）。
確かめ：多い場合の倍率 1.2・1.5・2.0 × 多い場合の確率 10%・25%・40% × 材料の上限の倍率 0.9・1.1・1.4 の27通り（各40工場）。
少ない場合は0.7倍・確率25%のまま。①を確率の重みでなく単純に平均した場合も数える。seed 1339
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1339
SRC = "架空の工場の作る量の計画（作成者が置いた注文の場合・材料の量からの乱数、seed 1339）"
P, M = 6, 3
BASE = {"high": 1.5, "p_high": 0.25, "low": 0.7, "p_low": 0.25, "K": 1.1, "noise": 0.15}
N_BASE, N_GRID = 300, 40
SC = ["多い", "ふつう", "少ない"]


def r(x, d=4):
    return round(float(x), d)


def make(rng, cfg):
    while True:
        use = rng.random((M, P)) < 0.6
        if use.any(axis=0).all() and (use.sum(axis=1) >= 2).all():
            break
    A = np.where(use, rng.uniform(0.5, 2.0, (M, P)), 0.0)
    base = rng.uniform(200, 600, P)
    f = np.array([cfg["high"], 1.0, cfg["low"]])
    D = base[None, :] * f[:, None] * np.exp(rng.normal(0, cfg["noise"], (3, P)))  # 場合×品
    b = A @ base * cfg["K"]
    p = np.array([cfg["p_high"], 1 - cfg["p_high"] - cfg["p_low"], cfg["p_low"]])
    return A, D, b, p


def best_one(A, d, b):
    """1つの場合の注文 d に対して、外れた個数がいちばん少ない計画（注文を超えて作らない方が少ないので、作れた個数を最大に）"""
    res = linprog(-np.ones(P), A_ub=A, b_ub=b, bounds=list(zip(np.zeros(P), d)), method="highs")
    assert res.status == 0
    return res.x


def best_joint(A, D, b, p, w=1.0):
    """3つの場合の外れた個数の重み付き平均がいちばん少ない計画。変数：x（P）、場合ごとの不足 sp・作りすぎ ov（3×P）"""
    S = len(p)
    nv = P + 2 * S * P
    c = np.concatenate([np.zeros(P), w * np.repeat(p, P), np.repeat(p, P)])
    Aeq = np.zeros((S * P, nv)); beq = np.zeros(S * P)
    for s in range(S):
        for i in range(P):
            row = s * P + i
            Aeq[row, i] = 1.0
            Aeq[row, P + s * P + i] = 1.0          # 不足 sp：x + sp − ov = d
            Aeq[row, P + S * P + s * P + i] = -1.0  # 作りすぎ ov
            beq[row] = D[s, i]
    Aub = np.zeros((M, nv)); Aub[:, :P] = A
    res = linprog(c, A_ub=Aub, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method="highs")
    assert res.status == 0
    return res.x[:P]


def miss(x, D):
    short = np.maximum(D - x[None, :], 0).sum(axis=1)
    over = np.maximum(x[None, :] - D, 0).sum(axis=1)
    return short, over


def evaluate(A, D, b, p, w=1.0):
    """w は足りない1個を作りすぎ何個分と数えるか（基本は1）"""
    xs = np.array([best_one(A, D[s], b) for s in range(3)])
    plans = {"avg": p @ xs, "avg_equal": xs.mean(axis=0), "joint": best_joint(A, D, b, p, w), "normal": xs[1]}
    out = {"orders_exp": float(p @ D.sum(axis=1))}
    for k, x in plans.items():
        sh, ov = miss(x, D)
        out[f"{k}_miss"] = float(p @ (w * sh + ov))
        out[f"{k}_short"] = float(p @ sh)
        out[f"{k}_over"] = float(p @ ov)
        out[f"{k}_made"] = float(x.sum())
        for s in range(3):
            out[f"{k}_miss_s{s}"] = float(w * sh[s] + ov[s])
    # 平均した計画で、材料の上限まで使う材料の数（平均は上限を超えない：作りどおり）
    out["avg_tight"] = int((A @ plans["avg"] >= b * (1 - 1e-7)).sum())
    out["joint_tight"] = int((A @ plans["joint"] >= b * (1 - 1e-7)).sum())
    return out, plans, xs


def summarize(rows):
    df = pd.DataFrame(rows)
    o = {}
    for k in ["avg", "avg_equal", "joint", "normal"]:
        o[k] = {"miss_mean": r(df[f"{k}_miss"].mean(), 2), "short_mean": r(df[f"{k}_short"].mean(), 2),
                "over_mean": r(df[f"{k}_over"].mean(), 2), "made_mean": r(df[f"{k}_made"].mean(), 2),
                "miss_by_scenario": {SC[s]: r(df[f"{k}_miss_s{s}"].mean(), 2) for s in range(3)}}
        if k != "joint":
            g = (df[f"{k}_miss"] / df.joint_miss - 1) * 100
            o[k]["worse_than_joint_pct_mean"] = r(g.mean(), 2)
            o[k]["worse_than_joint_pct_p10_p90"] = [r(np.quantile(g, .1), 2), r(np.quantile(g, .9), 2)]
            o[k]["worse_than_joint_units_mean"] = r((df[f"{k}_miss"] - df.joint_miss).mean(), 2)
            o[k]["share_worse_by_1pct_or_more"] = r((g >= 1).mean() * 100, 2)
            o[k]["min_gap_units"] = r((df[f"{k}_miss"] - df.joint_miss).min(), 4)
    o["orders_exp_mean"] = r(df.orders_exp.mean(), 2)
    o["avg_tight_mean"] = r(df.avg_tight.mean(), 3)
    o["joint_tight_mean"] = r(df.joint_tight.mean(), 3)
    return o, df


def main():
    t0 = time.time()
    # (1) 基本
    rows, ex = [], None
    for k in range(N_BASE):
        A, D, b, p = make(np.random.default_rng([SEED, 1, k]), BASE)
        o, plans, xs = evaluate(A, D, b, p)
        rows.append(o)
        if k == 0:
            ex = (A, D, b, p, plans, xs, o)
    base, bdf = summarize(rows)
    bdf.round(4).rename_axis("factory").to_csv(RES / "base_factories.csv")

    A, D, b, p, plans, xs, o1 = ex
    items = pd.DataFrame({"item": [f"品{c}" for c in "ABCDEF"]})
    for s in range(3):
        items[f"orders_s{s}"] = np.round(D[s], 2)
    for s in range(3):
        items[f"plan_s{s}"] = np.round(xs[s], 2)
    items["plan_avg"] = np.round(plans["avg"], 2)
    items["plan_joint"] = np.round(plans["joint"], 2)
    for m in range(M):
        items[f"mat{m + 1}_per_item_kg"] = np.round(A[m], 3)
    items.to_csv(DATA / "factory1_items.csv", index=False)
    pd.DataFrame({"material": [f"材料{m + 1}" for m in range(M)], "limit_kg": np.round(b, 2),
                  "avg_used_kg": np.round(A @ plans["avg"], 2), "joint_used_kg": np.round(A @ plans["joint"], 2)}
                 ).to_csv(DATA / "factory1_materials.csv", index=False)
    example = {k: r(v, 2) for k, v in o1.items()}

    # (2) 確かめ：27通り
    grid = []
    for hi in [1.2, 1.5, 2.0]:
        for ph in [0.10, 0.25, 0.40]:
            for K in [0.9, 1.1, 1.4]:
                cfg = {**BASE, "high": hi, "p_high": ph, "K": K}
                rr = [evaluate(*make(np.random.default_rng([SEED, 2, int(hi * 10), int(ph * 100), int(K * 10), k]), cfg))[0]
                      for k in range(N_GRID)]
                s, _ = summarize(rr)
                grid.append({"high": hi, "p_high_pct": int(ph * 100), "K": K,
                             "joint_miss": s["joint"]["miss_mean"], "avg_miss": s["avg"]["miss_mean"],
                             "avg_worse_pct": s["avg"]["worse_than_joint_pct_mean"],
                             "avg_equal_worse_pct": s["avg_equal"]["worse_than_joint_pct_mean"],
                             "normal_worse_pct": s["normal"]["worse_than_joint_pct_mean"],
                             "avg_over": s["avg"]["over_mean"], "joint_over": s["joint"]["over_mean"],
                             "avg_short": s["avg"]["short_mean"], "joint_short": s["joint"]["short_mean"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # (3) 確かめ：足りない1個を作りすぎ何個分と数えるか（基本の置き方、各40工場）
    wrows = []
    for w in [0.5, 1.0, 2.0, 3.0]:
        rr = [evaluate(*make(np.random.default_rng([SEED, 3, int(w * 10), k]), BASE), w=w)[0] for k in range(N_GRID)]
        s, _ = summarize(rr)
        wrows.append({"short_weight": w, "joint_miss": s["joint"]["miss_mean"], "avg_miss": s["avg"]["miss_mean"],
                      "avg_worse_pct": s["avg"]["worse_than_joint_pct_mean"],
                      "normal_worse_pct": s["normal"]["worse_than_joint_pct_mean"],
                      "avg_equal_worse_pct": s["avg_equal"]["worse_than_joint_pct_mean"]})
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(RES / "short_weight.csv", index=False)

    def rg(col, sub=None):
        g = grid if sub is None else sub
        return [r(g[col].min(), 2), r(g[col].max(), 2)]

    out = {"base": {**BASE, "n_factories": N_BASE, **base},
           "example_factory1": example,
           "grid_summary": {"n_configs": int(len(grid)),
                            "avg_worse_pct_range": rg("avg_worse_pct"),
                            "avg_equal_worse_pct_range": rg("avg_equal_worse_pct"),
                            "normal_worse_pct_range": rg("normal_worse_pct"),
                            "by_high_avg_worse": {str(h): rg("avg_worse_pct", grid[grid.high == h]) for h in [1.2, 1.5, 2.0]},
                            "by_K_avg_worse": {str(k): rg("avg_worse_pct", grid[grid.K == k]) for k in [0.9, 1.1, 1.4]},
                            "by_p_high_avg_worse": {str(q): rg("avg_worse_pct", grid[grid.p_high_pct == q]) for q in [10, 25, 40]},
                            "configs_avg_over_more_than_joint": int((grid.avg_over > grid.joint_over).sum()),
                            "configs_avg_worse_than_normal": int((grid.avg_worse_pct > grid.normal_worse_pct).sum())},
           "short_weight": wdf.to_dict("records")}
    json.dump(out, open(RES / "a1339_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：1工場目の品ごとの計画
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xx = np.arange(P); w = 0.2
    ax.bar(xx - 1.5 * w, xs[0], w, color=ORANGE, label="多い場合の計画")
    ax.bar(xx - 0.5 * w, xs[2], w, color=GREEN, label="少ない場合の計画")
    ax.bar(xx + 0.5 * w, plans["avg"], w, color=GRAY, label="①場合ごとの計画の平均")
    ax.bar(xx + 1.5 * w, plans["joint"], w, color=BLUE, label="②まとめて選んだ計画")
    ax.scatter(xx + 1.5 * w, D[1], marker="_", s=160, color=INK, zorder=3, label="ふつうの場合の注文")
    ax.set_xticks(xx, items["item"]); ax.set_ylabel("作る量（個）"); ax.set_ylim(0, D.max() * 1.25)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_title("1工場目：多い場合の計画は品Fを大きく減らし、平均にもそれが残る")
    save(fig, "a1339_factory1_plans.png", SRC + "。1工場目（品6種類・材料3種類）", y=-0.05)

    # 図2：基本の300工場で、外れた個数（足りない＋作りすぎ）
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    names = {"joint": "②まとめて選んだ計画", "normal": "③ふつうの場合だけの計画", "avg": "①場合ごとの計画の平均（確率の重み）",
             "avg_equal": "①'場合ごとの計画の単純な平均"}
    keys = list(names)[::-1]
    sh = [base[k]["short_mean"] for k in keys]; ov = [base[k]["over_mean"] for k in keys]
    ax.barh([names[k] for k in keys], sh, color=ORANGE, label="足りない個数")
    ax.barh([names[k] for k in keys], ov, left=sh, color=LIGHT, label="作りすぎた個数")
    for i, k in enumerate(keys):
        ax.text(base[k]["miss_mean"] + 10, i, f"{base[k]['miss_mean']}個", va="center", fontsize=9)
    ax.set_xlim(0, max(base[k]["miss_mean"] for k in keys) * 1.25)
    ax.set_xlabel("外れた個数（3つの場合の確率で重みを付けた平均、個）")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"①は②より外れた個数が{base['avg']['worse_than_joint_pct_mean']}%多い（300工場の平均）")
    save(fig, "a1339_miss.png", SRC + f"。基本の{N_BASE}工場の平均", y=-0.05)

    # 図3：27通りの①の悪さ
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for j, (K, c, mk) in enumerate(zip([0.9, 1.1, 1.4], [ORANGE, BLUE, GREEN], ["o", "s", "^"])):
        sub = grid[grid.K == K]
        xpos = sub.high.map({1.2: 0, 1.5: 1, 2.0: 2}) + (sub.p_high_pct.map({10: -0.18, 25: 0, 40: 0.18})) + (j - 1) * 0.05
        ax.scatter(xpos, sub.avg_worse_pct, color=c, marker=mk, label=f"材料の上限＝ふつうの{K}倍")
    ax.set_xticks([0, 1, 2], ["多い場合＝1.2倍", "1.5倍", "2.0倍"])
    ax.set_ylim(0, 40); ax.set_ylabel("①が②より多く外れた割合（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    lo, hi = rg("avg_worse_pct")
    ax.set_title(f"27通りで、①は②より{lo}〜{hi}%多く外れた")
    save(fig, "a1339_grid.png", SRC + f"。各{N_GRID}工場の平均。同じ倍率の中の3点は左から多い場合の確率10%・25%・40%", y=-0.05)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
