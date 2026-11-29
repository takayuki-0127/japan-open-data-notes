"""1340 1か月の合計の数字でいちばん良い計画を立てると、週ごとの材料の置き場の上限を超える週はどれだけ出るのか？（架空のデータ）

作成者が置いた架空の工場（品5種類・材料3種類、1か月＝4週）。
週ごとの注文＝品ごとの週の注文の目安×その週の全体の振れ×品ごとの振れ（どちらも対数で標準偏差 s、基本0.3）。
1か月の材料の上限＝その月の注文を全部作るのに要る量÷T（基本 T＝1.2：注文を全部は作れない）。
月の計画：1か月の合計の数字（品ごとの月の注文・材料の月の上限）だけで、作れた個数の合計がいちばん多くなる作る量を計算で選ぶ。
  週への割り振り：品ごとの月の作る量を、その品の週ごとの注文の比で4週に分ける（注文の週に作る）。
  材料の届き方：月の計画で使う量を、毎週の初めに4分の1ずつ届ける。
材料の置き場：材料ごとに上限があり、基本は「1か月の材料の上限の4分の1（1週分）×c」（c＝1.5）。
  週の初めに届いた直後の置き場の量＝それまでに届いた量−前の週までに使った量。これが上限を超えた週を数える。
  あわせて、使う量がそれまでに届いた量を超えた週（届く前に使う週）も数える。
週ごとの計画（比べるための参考）：週ごとの置き場の上限と届き方（毎週同じ量）を入れて、作れた個数の合計がいちばん多くなる計画。
  (a) 作り置きできる：前の週に作った品を後の週の注文に回せる (b) 作り置きしない：その週の注文の分だけ作る
  注文はその週までに作った分からしか渡せず、渡せなかった注文は足りない個数とする。
確かめ：置き場の上限 c 1.25・1.5・2.0 × 週ごとの振れ s 0.15・0.3・0.5 × T 1.0・1.2・1.5 の27通り（各40か月）。seed 1340
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1340
SRC = "架空の工場の作る量の計画（作成者が置いた週ごとの注文・材料の量からの乱数、seed 1340）"
P, M, W = 5, 3, 4
BASE = {"c": 1.5, "s": 0.3, "T": 1.2}
N_BASE, N_GRID = 300, 40
EPS = 1e-7


def r(x, d=4):
    return round(float(x), d)


def make(rng, cfg):
    while True:
        use = rng.random((M, P)) < 0.6
        if use.any(axis=0).all() and (use.sum(axis=1) >= 2).all():
            break
    A = np.where(use, rng.uniform(0.5, 2.0, (M, P)), 0.0)
    base = rng.uniform(50, 150, P)
    week = np.exp(rng.normal(0, cfg["s"], W))
    d = base[:, None] * week[None, :] * np.exp(rng.normal(0, cfg["s"], (P, W)))  # 品×週
    lim = A @ d.sum(axis=1) / cfg["T"]
    cap = cfg["c"] * lim / W
    return A, d, lim, cap


def monthly(A, d, lim):
    D = d.sum(axis=1)
    res = linprog(-np.ones(P), A_ub=A, b_ub=lim, bounds=list(zip(np.zeros(P), D)), method="highs")
    assert res.status == 0
    X = res.x
    x = X[:, None] * d / D[:, None]  # 週への割り振り（注文の比）
    return X, x


def storage(A, x):
    """週の初めに届いた直後の置き場の量と、届いた量の累計−使った量の累計（材料×週）"""
    u = A @ x  # 材料×週の使う量
    U = u.sum(axis=1)
    arrived = U[:, None] * np.arange(1, W + 1)[None, :] / W
    used_before = np.concatenate([np.zeros((M, 1)), np.cumsum(u, axis=1)[:, :-1]], axis=1)
    stock = arrived - used_before
    balance = arrived - np.cumsum(u, axis=1)
    return stock, balance, u


def weekly(A, d, lim, cap, carry=True):
    """週ごとの置き場の上限を入れた計画。変数：作る量 x(P×W)・渡す量 y(P×W)・毎週届く量 R(M)"""
    nx = P * W
    nv = 2 * nx + M
    ix = lambda i, w: i * W + w
    iy = lambda i, w: nx + i * W + w
    iR = lambda m: 2 * nx + m
    c = np.zeros(nv); c[nx:2 * nx] = -1.0
    rows, rhs = [], []
    for m in range(M):
        for w in range(W):
            # 届く前に使わない：sum_{k<=w} A x_k − (w+1)R <= 0
            row = np.zeros(nv)
            for k in range(w + 1):
                for i in range(P):
                    row[ix(i, k)] += A[m, i]
            row[iR(m)] -= w + 1
            rows.append(row); rhs.append(0.0)
            # 置き場：(w+1)R − sum_{k<w} A x_k <= cap
            row = np.zeros(nv)
            row[iR(m)] = w + 1
            for k in range(w):
                for i in range(P):
                    row[ix(i, k)] -= A[m, i]
            rows.append(row); rhs.append(cap[m])
        row = np.zeros(nv); row[iR(m)] = W  # 月の上限
        rows.append(row); rhs.append(lim[m])
    for i in range(P):
        for w in range(W):
            # 渡す量は、その週までに作った量を超えない
            row = np.zeros(nv)
            for k in range(w + 1):
                row[iy(i, k)] += 1.0
                row[ix(i, k)] -= 1.0
            rows.append(row); rhs.append(0.0)
    bounds = []
    for i in range(P):
        for w in range(W):
            bounds.append((0, None if carry else d[i, w]))
    for i in range(P):
        for w in range(W):
            bounds.append((0, d[i, w]))
    bounds += [(0, None)] * M
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
    assert res.status == 0
    return -res.fun


def evaluate(A, d, lim, cap):
    X, x = monthly(A, d, lim)
    stock, balance, u = storage(A, x)
    over = stock > cap[:, None] * (1 + EPS)          # 材料×週
    early = balance < -EPS * (1 + np.abs(balance))    # 届く前に使う
    made = X.sum()
    o = {"orders": float(d.sum()), "monthly_made": float(made),
         "weeks_over": int(over.any(axis=0).sum()), "matweeks_over": int(over.sum()),
         "any_over": int(over.any()), "max_stock_per_cap": float((stock / cap[:, None]).max()),
         "weeks_early": int(early.any(axis=0).sum()), "any_early": int(early.any()),
         "any_problem": int(over.any() or early.any())}
    for w in range(W):
        o[f"over_w{w + 1}"] = int(over[:, w].any())
        o[f"early_w{w + 1}"] = int(early[:, w].any())
    o["weekly_carry_made"] = float(weekly(A, d, lim, cap, True))
    o["weekly_nocarry_made"] = float(weekly(A, d, lim, cap, False))
    return o, X, x, stock


def summarize(rows):
    df = pd.DataFrame(rows)
    o = {"weeks_over_mean": r(df.weeks_over.mean(), 3),
         "weeks_over_share_pct": r(df.weeks_over.mean() / W * 100, 2),
         "matweeks_over_share_pct": r(df.matweeks_over.mean() / (M * W) * 100, 2),
         "months_any_over_pct": r(df.any_over.mean() * 100, 2),
         "max_stock_per_cap_mean": r(df.max_stock_per_cap.mean(), 4),
         "max_stock_per_cap_p90": r(np.quantile(df.max_stock_per_cap, .9), 4),
         "weeks_early_share_pct": r(df.weeks_early.mean() / W * 100, 2),
         "months_any_early_pct": r(df.any_early.mean() * 100, 2),
         "months_any_problem_pct": r(df.any_problem.mean() * 100, 2),
         "over_by_week_pct": {str(w + 1): r(df[f"over_w{w + 1}"].mean() * 100, 2) for w in range(W)},
         "early_by_week_pct": {str(w + 1): r(df[f"early_w{w + 1}"].mean() * 100, 2) for w in range(W)},
         "monthly_made_pct_of_orders": r((df.monthly_made / df.orders).mean() * 100, 2),
         "weekly_carry_drop_pct": r(((1 - df.weekly_carry_made / df.monthly_made) * 100).mean(), 2),
         "weekly_nocarry_drop_pct": r(((1 - df.weekly_nocarry_made / df.monthly_made) * 100).mean(), 2)}
    return o, df


def main():
    t0 = time.time()
    rows, ex = [], None
    for k in range(N_BASE):
        A, d, lim, cap = make(np.random.default_rng([SEED, 1, k]), BASE)
        o, X, x, stock = evaluate(A, d, lim, cap)
        rows.append(o)
        if ex is None and o["any_over"]:
            ex = (k, A, d, lim, cap, X, x, stock, o)
    base, bdf = summarize(rows)
    bdf.round(4).rename_axis("month").to_csv(RES / "base_months.csv")

    k1, A, d, lim, cap, X, x, stock, o1 = ex
    it = pd.DataFrame({"item": [f"品{c}" for c in "ABCDE"]})
    for w in range(W):
        it[f"orders_w{w + 1}"] = np.round(d[:, w], 2)
    it["month_plan"] = np.round(X, 2)
    for w in range(W):
        it[f"make_w{w + 1}"] = np.round(x[:, w], 2)
    for m in range(M):
        it[f"mat{m + 1}_per_item_kg"] = np.round(A[m], 3)
    it.to_csv(DATA / "example_month_items.csv", index=False)
    mt = pd.DataFrame({"material": [f"材料{m + 1}" for m in range(M)], "month_limit_kg": np.round(lim, 2),
                       "storage_cap_kg": np.round(cap, 2), "month_use_kg": np.round((A @ X), 2)})
    for w in range(W):
        mt[f"stock_w{w + 1}_kg"] = np.round(stock[:, w], 2)
    mt.to_csv(DATA / "example_month_materials.csv", index=False)
    example = {"month": int(k1 + 1), **{kk: (r(v, 3) if isinstance(v, float) else v) for kk, v in o1.items()}}

    grid = []
    for c in [1.25, 1.5, 2.0]:
        for s in [0.15, 0.3, 0.5]:
            for T in [1.0, 1.2, 1.5]:
                cfg = {"c": c, "s": s, "T": T}
                rr = [evaluate(*make(np.random.default_rng([SEED, 2, int(c * 100), int(s * 100), int(T * 10), k]), cfg))[0]
                      for k in range(N_GRID)]
                sm, _ = summarize(rr)
                grid.append({"c": c, "s": s, "T": T, **{kk: v for kk, v in sm.items() if not isinstance(v, dict)}})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(col, sub=None):
        g = grid if sub is None else sub
        return [r(g[col].min(), 2), r(g[col].max(), 2)]

    out = {"base": {**BASE, "n_months": N_BASE, **base},
           "example_month": example,
           "grid_summary": {"n_configs": int(len(grid)),
                            "weeks_over_share_range": rg("weeks_over_share_pct"),
                            "months_any_over_range": rg("months_any_over_pct"),
                            "months_any_problem_range": rg("months_any_problem_pct"),
                            "by_c_months_any_over": {str(c): rg("months_any_over_pct", grid[grid.c == c]) for c in [1.25, 1.5, 2.0]},
                            "by_s_months_any_over": {str(s): rg("months_any_over_pct", grid[grid.s == s]) for s in [0.15, 0.3, 0.5]},
                            "by_s_weeks_over_share": {str(s): rg("weeks_over_share_pct", grid[grid.s == s]) for s in [0.15, 0.3, 0.5]},
                            "weekly_carry_drop_range": rg("weekly_carry_drop_pct"),
                            "weekly_nocarry_drop_range": rg("weekly_nocarry_drop_pct"),
                            "configs_zero_over": int((grid.months_any_over_pct == 0).sum())}}
    json.dump(out, open(RES / "a1340_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：例の月の、材料ごとの置き場の量（上限に対する%）
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    wk = np.arange(1, W + 1)
    for m, (col, mk) in enumerate(zip([BLUE, ORANGE, GREEN], ["o", "s", "^"])):
        v = stock[m] / cap[m] * 100
        ax.plot(wk, v, marker=mk, color=col, label=f"材料{m + 1}")
        for xx, yy in zip(wk, v):
            if yy > 100:
                if m == 0:
                    ax.annotate(f"{yy:.1f}%", (xx, yy), xytext=(xx - 0.45, 120), fontsize=8, color=col, ha="center",
                                arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
                else:
                    ax.text(xx + 0.08, yy, f"{yy:.1f}%", fontsize=8, color=col, va="center", ha="left")
    ax.axhline(100, color=INK, lw=1, ls="--")
    ax.text(0.85, 102, "置き場の上限", fontsize=8, color=INK)
    ax.set_xticks(wk, [f"{w}週目" for w in wk]); ax.set_xlim(0.7, 4.5)
    ax.set_ylim(0, 130); ax.set_ylabel("週の初めの置き場の量÷上限（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"例の月（{k1 + 1}か月目）：月の計画では3週目に置き場の上限を超える")
    save(fig, "a1340_example_month.png", SRC + f"。基本の置き方で上限を超えた最初の月。置き場の上限＝1か月の材料の上限の4分の1×{BASE['c']}", y=-0.05)

    # 図2：週ごとの、置き場の上限を超えた月・届く前に使う月の割合
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    xx = np.arange(W); w = 0.38
    ov = [base["over_by_week_pct"][str(i + 1)] for i in range(W)]
    ea = [base["early_by_week_pct"][str(i + 1)] for i in range(W)]
    ax.bar(xx - w / 2, ov, w, color=ORANGE, label="置き場の上限を超えた")
    ax.bar(xx + w / 2, ea, w, color=LIGHT, label="届く前に使う量があった")
    for a, b2 in zip(xx, ov):
        ax.text(a - w / 2, b2 + 1, f"{b2}%", ha="center", fontsize=8)
    for a, b2 in zip(xx, ea):
        ax.text(a + w / 2, b2 + 1, f"{b2}%", ha="center", fontsize=8)
    ax.set_xticks(xx, [f"{i + 1}週目" for i in xx]); ax.set_ylim(0, 80)
    ax.set_ylabel("その週にそうなった月の割合（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"月の計画で置き場の上限を超えたのは、全部の週の{base['weeks_over_share_pct']}%")
    save(fig, "a1340_by_week.png", SRC + f"。基本の{N_BASE}か月", y=-0.05)

    # 図3：週ごとの振れと、上限を超える週が1つでもある月の割合（T1.2）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for c, col, mk in zip([1.25, 1.5, 2.0], [ORANGE, BLUE, GREEN], ["o", "s", "^"]):
        sub = grid[(grid.c == c) & (grid["T"] == 1.2)]
        ax.plot(sub.s, sub.months_any_over_pct, marker=mk, color=col, label=f"置き場の上限＝1週分の{c}倍")
        for a, b2 in zip(sub.s, sub.months_any_over_pct):
            if c == 2.0:
                ax.text(a + 0.02, b2 + 2, f"{b2}%", ha="left", va="bottom", fontsize=8, color=col)
            else:
                ax.text(a, b2 + 2.5, f"{b2}%", ha="center", fontsize=8, color=col)
    ax.set_xticks([0.15, 0.3, 0.5]); ax.set_xlabel("週ごとの注文の振れ（対数の標準偏差）")
    ax.set_ylim(0, 100); ax.set_ylabel("上限を超える週が1つでもある月（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("週ごとの振れが大きく、置き場が狭いほど、上限を超える月が増える")
    save(fig, "a1340_grid.png", SRC + f"。T1.2・各{N_GRID}か月", y=-0.05)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
