"""1558 段が3つから4つになると、いちばん上の段（メーカー）が受ける注文の振れは、3段のときの何倍になるのか
架空の日用品1つ。3段：店10軒→卸1社→メーカー1社。4段：店10軒→卸1社→二次の卸1社→メーカー1社。
注文の決まりは企画64の共通の場のまま（全部の段で同じ）。seed 1558
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1558
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES, L, W, SAFETY = 20.0, 10, 2, 7, 1
CVS = [1 / 8, 1 / 4, 1 / 2]
STORES_GRID = [5, 10, 20]
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1558）"


def simulate(rng, runs, n_stores, n_upper, cv=0.25, clip=True, days=DAYS):
    """店の注文と、上の段の注文を1日ずつ進める。注文は「見込み×(届くまでの日数+1)+安全分（見込みの1日分）」から
    在庫の位置（手元の在庫＋頼んだがまだ届いていない分−届けられていない分）を引いた数。
    在庫の位置は、届く日によらず「前の位置＋頼んだ数−出た数（受けた注文）」で動く。
    戻り値の uo[k] は、店から数えて k+1 番目の上の段（0＝卸、1＝二次の卸）が出した注文"""
    D = np.maximum(rng.normal(MU, MU * cv, (runs, days, n_stores)), 0.0)
    mult = L + 1 + SAFETY
    hist = np.full((runs, W, n_stores), MU)
    P = np.full((runs, n_stores), MU * mult)
    so = np.zeros((runs, days, n_stores))
    up_hist = [np.full((runs, W), MU * n_stores) for _ in range(n_upper)]
    up_P = [np.full(runs, MU * n_stores * mult) for _ in range(n_upper)]
    uo = np.zeros((n_upper, runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        F = hist.mean(1)
        P -= d
        q = F * mult - P
        if clip:
            q = np.maximum(q, 0.0)
        P += q
        so[:, t] = q
        inc = q.sum(1)
        for k in range(n_upper):
            up_hist[k][:, t % W] = inc
            Fk = up_hist[k].mean(1)
            up_P[k] -= inc
            qk = Fk * mult - up_P[k]
            if clip:
                qk = np.maximum(qk, 0.0)
            up_P[k] += qk
            uo[k, :, t] = qk
            inc = qk
    return D, so, uo


def vr(x, base):
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def formula(n):
    """負の注文も許すとき、店の売れた数から n 段ぶん注文の決まりを通した注文の分散÷売れた数の分散（日ごとに関係のない売れ方）"""
    k = (L + 1 + SAFETY) / W
    c = np.array([1.0])
    for _ in range(n):
        c = np.convolve(c, np.r_[1 + k, np.zeros(W - 1), -k])
    return float((c ** 2).sum())


def level_stats(x, sales):
    v = vr(x, sales)
    flat = x[:, WARM:].ravel()
    return {"ratio_var_mean": r(v.mean()), "ratio_var_p10": r(np.percentile(v, 10)), "ratio_var_p90": r(np.percentile(v, 90)),
            "ratio_sd_mean": r(np.sqrt(v).mean()), "mean": r(flat.mean(), 2), "sd": r(flat.std(), 2),
            "p10": r(np.percentile(flat, 10), 1), "p90": r(np.percentile(flat, 90), 1),
            "max": r(flat.max(), 1), "zero_day_pct": r((flat == 0).mean() * 100, 2)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    # 上の段を3つまで流す：uo[0]＝卸の注文、uo[1]＝二次の卸の注文、uo[2]＝4段のメーカーが作る量
    # 3段のメーカーが受ける注文＝卸の注文（uo[0]）、4段のメーカーが受ける注文＝二次の卸の注文（uo[1]）
    D, so, uo = simulate(rng, RUNS, N_STORES, 3)
    sales = D.sum(2)
    st = {"store_orders": level_stats(so.sum(2), sales), "wholesale_orders": level_stats(uo[0], sales),
          "second_wholesale_orders": level_stats(uo[1], sales), "maker4_make": level_stats(uo[2], sales),
          "sales": level_stats(sales, sales)}
    top3, top4 = vr(uo[0], sales), vr(uo[1], sales)
    four_over_three = top4 / top3
    # 負の注文も許すとき
    rng2 = np.random.default_rng(SEED + 1)
    D2, so2, uo2 = simulate(rng2, RUNS, N_STORES, 3, clip=False)
    s2 = D2.sum(2)
    noclip = {"store_orders": r(vr(so2.sum(2), s2).mean()), "wholesale_orders": r(vr(uo2[0], s2).mean()),
              "second_wholesale_orders": r(vr(uo2[1], s2).mean()), "maker4_make": r(vr(uo2[2], s2).mean()),
              "four_over_three": r((vr(uo2[1], s2) / vr(uo2[0], s2)).mean())}
    form = {f"stages_{n}": r(formula(n)) for n in range(1, 5)}
    form["four_over_three"] = r(formula(3) / formula(2))

    by_level = pd.DataFrame([
        {"level": "店の売れた数の合計", "who_receives": "", **st["sales"]},
        {"level": "店10軒の注文の合計", "who_receives": "卸", **st["store_orders"], "noclip_ratio": noclip["store_orders"], "formula_ratio": form["stages_1"]},
        {"level": "卸の注文", "who_receives": "3段のメーカー／4段の二次の卸", **st["wholesale_orders"], "noclip_ratio": noclip["wholesale_orders"], "formula_ratio": form["stages_2"]},
        {"level": "二次の卸の注文", "who_receives": "4段のメーカー", **st["second_wholesale_orders"], "noclip_ratio": noclip["second_wholesale_orders"], "formula_ratio": form["stages_3"]},
        {"level": "4段のメーカーが作る量", "who_receives": "", **st["maker4_make"], "noclip_ratio": noclip["maker4_make"], "formula_ratio": form["stages_4"]},
    ])
    by_level.to_csv(RES / "by_level.csv", index=False)

    grid = []
    for cv in CVS:
        for ns in STORES_GRID:
            if cv == 0.25 and ns == N_STORES:
                Dg, sog, uog = D, so, uo
            else:
                g = np.random.default_rng(SEED + int(cv * 1000) + ns)
                Dg, sog, uog = simulate(g, RUNS, ns, 2, cv=cv)
            sg = Dg.sum(2)
            a, b = vr(uog[0], sg), vr(uog[1], sg)
            grid.append({"cv": r(cv, 4), "stores": ns, "total_sales_cv": r(cv / np.sqrt(ns), 4),
                         "top3_ratio": r(a.mean()), "top4_ratio": r(b.mean()), "four_over_three": r((b / a).mean()),
                         "four_over_three_p10": r(np.percentile(b / a, 10)), "four_over_three_p90": r(np.percentile(b / a, 90)),
                         "top3_zero_day_pct": r((uog[0][:, WARM:] == 0).mean() * 100, 2),
                         "top4_zero_day_pct": r((uog[1][:, WARM:] == 0).mean() * 100, 2)})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    main_res = {
        "runs": RUNS, "days_counted": DAYS - WARM,
        "top3_receive_ratio_var": st["wholesale_orders"]["ratio_var_mean"],
        "top4_receive_ratio_var": st["second_wholesale_orders"]["ratio_var_mean"],
        "four_over_three_var_mean": r(four_over_three.mean()),
        "four_over_three_var_p10": r(np.percentile(four_over_three, 10)),
        "four_over_three_var_p90": r(np.percentile(four_over_three, 90)),
        "four_over_three_var_min": r(four_over_three.min()), "four_over_three_var_max": r(four_over_three.max()),
        "four_over_three_sd_mean": r(np.sqrt(four_over_three).mean()),
        "levels": st, "noclip": noclip, "formula_noclip": form,
        "grid_four_over_three_range": [r(gdf.four_over_three.min()), r(gdf.four_over_three.max())],
        "grid_top4_ratio_range": [r(gdf.top4_ratio.min()), r(gdf.top4_ratio.max())],
    }
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": sales[0].round(2), "store_orders_total": so[0].sum(1).round(2),
                  "wholesale_orders": uo[0, 0].round(2), "second_wholesale_orders": uo[1, 0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：段ごとの倍率（3段と4段）
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    names = ["店10軒の注文\n（卸が受ける）", "卸の注文\n（3段のメーカーが受ける）", "二次の卸の注文\n（4段のメーカーが受ける）"]
    vals = [st["store_orders"]["ratio_var_mean"], st["wholesale_orders"]["ratio_var_mean"], st["second_wholesale_orders"]["ratio_var_mean"]]
    cols = [LIGHT, BLUE, ORANGE]
    xs = np.arange(3)
    ax.bar(xs, vals, color=cols, width=0.6)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.6, f"{v:.3f}倍", ha="center", fontsize=10)
    ax.set_xticks(xs, names, fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("注文の分散÷店の売れた数の分散")
    ax.set_title(f"メーカーが受ける注文の分散：3段で{vals[1]:.3f}倍、4段で{vals[2]:.3f}倍（200回の平均）")
    save(fig, "a1558_level_ratio.png", SRC, y=-0.06)

    # 図2：1回目の100日
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(61, 161)
    ax.plot(x, uo[1, 0, 60:160], color=ORANGE, lw=1.5, label="4段のメーカーが受ける注文（二次の卸の注文）")
    ax.plot(x, uo[0, 0, 60:160], color=BLUE, lw=1.5, label="3段のメーカーが受ける注文（卸の注文）")
    ax.plot(x, sales[0, 60:160], color=INK, lw=1.2, label="店10軒の売れた数の合計")
    ax.set_ylim(0, None)
    ax.set_xlabel("日（温まる期間の60日のあと）")
    ax.set_ylabel("個／日")
    ax.set_title("同じ売れ方でも、段が1つ増えるとメーカーが受ける注文はさらに大きく振れる（1回目の100日）")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=1)
    ax.set_ylim(0, max(uo[1, 0, 60:160].max(), 1) * 1.35)
    save(fig, "a1558_daily_lines.png", SRC)

    # 図3：確かめの9通り（4段÷3段）
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = np.arange(len(gdf))
    cols = [BLUE if (c == 0.25 and n == 10) else LIGHT for c, n in zip(gdf.cv, gdf.stores)]
    ax.bar(xs, gdf.four_over_three, color=cols, width=0.62)
    for xi, v in zip(xs, gdf.four_over_three):
        ax.text(xi, v / 2, f"{v:.3f}", ha="center", fontsize=9, color=INK)
    cvlab = {0.125: "1/8", 0.25: "1/4", 0.5: "1/2"}
    ax.set_xticks(xs, [f"{cvlab[c]}\n{n}軒" for c, n in zip(gdf.cv, gdf.stores)], fontsize=9)
    ax.axhline(form["four_over_three"], color=ORANGE, lw=1.1, ls="--", label=f"負の注文も許すときの式の値 {form['four_over_three']:.3f}倍")
    ax.set_ylim(0, 4.4)
    ax.set_xlabel("1軒の売れ方の標準偏差÷平均／店の数（青が基本）")
    ax.set_ylabel("4段のメーカー÷3段のメーカー（分散）")
    ax.set_title(f"4段÷3段は9通りで{gdf.four_over_three.min():.3f}〜{gdf.four_over_three.max():.3f}倍。振れが大きく店が少ないほど小さい")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "a1558_grid.png", SRC, y=-0.08)

    with open(RES / "a1558_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in main_res.items() if k != "levels"}, ensure_ascii=False, indent=1))
    print(gdf.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
