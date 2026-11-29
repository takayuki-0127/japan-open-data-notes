"""1565 店の売れた数を卸と分け合い、卸が店からの注文ではなく店の売れた数の合計から見込むと、メーカーへの注文の振れはどれだけ小さくなるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。変えるのは卸の見込みのもとだけ。seed 1565
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1565
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES = 20.0, 10
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1565）"


def simulate(rng, shared, L=2, W=7, cv=0.25, clip=True, runs=RUNS, days=DAYS):
    """店と卸の注文を1日ずつ進める。注文＝見込み×(届くまでの日数+1)+安全分（見込みの1日分）−在庫の位置（手元の在庫＋まだ届いていない分−あとで届ける約束の分）。
    shared=True のときだけ、卸の「1日の見込み」を、受けた注文ではなく店10軒の売れた数の合計の直近W日の平均にする。
    メーカーは頼まれた数をそのまま作る。注文は在庫の位置だけで決まるので、届く日の細かい決め方は注文の数に効かない"""
    D = np.maximum(rng.normal(MU, MU * cv, (runs, days, N_STORES)), 0.0)
    mult = L + 1 + 1
    hist = np.full((runs, W, N_STORES), MU)
    P = np.full((runs, N_STORES), MU * mult)
    w_hist = np.full((runs, W), MU * N_STORES)
    Pw = np.full(runs, MU * N_STORES * mult)
    so = np.zeros((runs, days)); wo = np.zeros((runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        F = hist.mean(1)
        P -= d
        q = F * mult - P
        if clip:
            q = np.maximum(q, 0.0)
        P += q
        inc = q.sum(1)
        so[:, t] = inc
        w_hist[:, t % W] = d.sum(1) if shared else inc
        Fw = w_hist.mean(1)
        Pw -= inc
        qw = Fw * mult - Pw
        if clip:
            qw = np.maximum(qw, 0.0)
        Pw += qw
        wo[:, t] = qw
    return D.sum(2), so, wo


def vr(x, base):
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def formulas(L=2, W=7):
    """負の注文も許すときの式。k＝(L+2)/W。店の注文＝(1+k)D_t−kD_{t−W}。
    基本の卸＝(1+k)²D_t−2k(1+k)D_{t−W}+k²D_{t−2W}、分け合う卸＝(1+2k)D_t−2kD_{t−W}"""
    k = (L + 2) / W
    store = (1 + k) ** 2 + k ** 2
    base = (1 + k) ** 4 + 4 * k ** 2 * (1 + k) ** 2 + k ** 4
    shared = (1 + 2 * k) ** 2 + (2 * k) ** 2
    return store, base, shared


def main():
    t0 = time.time()
    res = {"runs": RUNS, "days_counted": DAYS - WARM}
    out = {}
    for name, sh in [("base", False), ("shared", True)]:
        rng = np.random.default_rng(SEED)        # 2つの置き方で同じ売れ方を使う
        S, so, wo = simulate(rng, sh)
        rs, rw = vr(so, S), vr(wo, S)
        out[name] = (S, so, wo, rw)
        res[name] = {"store_orders_ratio_var_mean": r(rs.mean()), "wholesale_orders_ratio_var_mean": r(rw.mean()),
                     "wholesale_orders_ratio_var_p10": r(np.percentile(rw, 10)), "wholesale_orders_ratio_var_p90": r(np.percentile(rw, 90)),
                     "wholesale_orders_ratio_sd_mean": r(np.sqrt(rw).mean()),
                     "wholesale_orders_sd": r(wo[:, WARM:].std(1).mean(), 2), "sales_sd": r(S[:, WARM:].std(1).mean(), 2),
                     "wholesale_orders_mean": r(wo[:, WARM:].mean(), 2),
                     "wholesale_zero_order_day_pct": r((wo[:, WARM:] == 0).mean() * 100, 2),
                     "wholesale_orders_p10_p90": [r(np.percentile(wo[:, WARM:], 10), 1), r(np.percentile(wo[:, WARM:], 90), 1)]}
    rb, rsh = out["base"][3], out["shared"][3]
    res["shared_over_base_var"] = r(rsh.mean() / rb.mean())
    res["shared_reduction_var_pct"] = r((1 - rsh.mean() / rb.mean()) * 100, 2)
    res["shared_over_base_sd"] = r(np.sqrt(rsh).mean() / np.sqrt(rb).mean())
    res["shared_lower_runs_pct"] = r((rsh < rb).mean() * 100, 1)
    res["shared_minus_store_ratio"] = r(rsh.mean() - res["shared"]["store_orders_ratio_var_mean"])
    fs, fb, fsh = formulas()
    res["formula"] = {"store": r(fs), "base_wholesale": r(fb), "shared_wholesale": r(fsh), "shared_over_base": r(fsh / fb)}
    # 負の注文も許すときの確かめ（式と照らす）
    nc = {}
    for name, sh in [("base", False), ("shared", True)]:
        S, so, wo = simulate(np.random.default_rng(SEED + 7), sh, clip=False)
        nc[name] = r(vr(wo, S).mean())
    res["noclip_wholesale_ratio_var_mean"] = nc

    # 確かめ：届くまでの日数・見込みの日数・売れ方の振れ
    grid = []
    for L in [1, 2, 4]:
        for W in [3, 7, 28]:
            for cv in [0.125, 0.25, 0.5]:
                row = {"lead_days": L, "window_days": W, "cv": cv}
                for name, sh in [("base", False), ("shared", True)]:
                    if L == 2 and W == 7 and cv == 0.25:
                        S, so, wo = out[name][0], out[name][1], out[name][2]
                    else:
                        g = np.random.default_rng(SEED + 100 * L + W + int(cv * 1000))
                        S, so, wo = simulate(g, sh, L=L, W=W, cv=cv)
                    row[f"{name}_store_ratio"] = r(vr(so, S).mean())
                    row[f"{name}_wholesale_ratio"] = r(vr(wo, S).mean())
                row["shared_over_base"] = r(row["shared_wholesale_ratio"] / row["base_wholesale_ratio"])
                f = formulas(L, W)
                row["formula_base_wholesale"] = r(f[1]); row["formula_shared_wholesale"] = r(f[2])
                row["base_over_formula"] = r(row["base_wholesale_ratio"] / f[1]); row["shared_over_formula"] = r(row["shared_wholesale_ratio"] / f[2])
                grid.append(row)
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    res["grid_shared_over_base_min_max"] = [r(gdf.shared_over_base.min()), r(gdf.shared_over_base.max())]
    res["grid_reduction_pct_min_max"] = [r((1 - gdf.shared_over_base.max()) * 100, 2), r((1 - gdf.shared_over_base.min()) * 100, 2)]
    res["grid_shared_lower_all"] = bool((gdf.shared_over_base < 1).all())
    res["grid_n"] = len(gdf)
    near = gdf[(gdf.window_days >= 7) & (gdf.cv <= 0.25)]
    res["grid_w7_28_cv_le_quarter_over_formula_min_max"] = [r(min(near.base_over_formula.min(), near.shared_over_formula.min())),
                                                          r(max(near.base_over_formula.max(), near.shared_over_formula.max()))]
    res["grid_window28_shared_over_base_lead2_cv025"] = r(gdf[(gdf.window_days == 28) & (gdf.lead_days == 2) & (gdf.cv == 0.25)].shared_over_base.iloc[0])
    sub = gdf[(gdf.lead_days == 2) & (gdf.cv == 0.25)]
    res["by_window_lead2"] = {int(w): {"base": float(b), "shared": float(s), "ratio": float(x)} for w, b, s, x in
                              zip(sub.window_days, sub.base_wholesale_ratio, sub.shared_wholesale_ratio, sub.shared_over_base)}
    sub = gdf[(gdf.window_days == 7) & (gdf.cv == 0.25)]
    res["by_lead_window7"] = {int(l): {"base": float(b), "shared": float(s), "ratio": float(x)} for l, b, s, x in
                              zip(sub.lead_days, sub.base_wholesale_ratio, sub.shared_wholesale_ratio, sub.shared_over_base)}

    # データ：1回目の1年分
    S, so, wo_b = out["base"][0], out["base"][1], out["base"][2]
    wo_s = out["shared"][2]
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": S[0].round(2), "store_orders_total": so[0].round(2),
                  "wholesale_orders_base": wo_b[0].round(2), "wholesale_orders_shared": wo_s[0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：1回目の100日
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    x = np.arange(61, 161)
    ax.plot(x, wo_b[0, 60:160], color=ORANGE, lw=1.5, label="卸からメーカーへ（基本：受けた注文から見込む）")
    ax.plot(x, wo_s[0, 60:160], color=GREEN, lw=1.5, label="卸からメーカーへ（店の売れた数の合計から見込む）")
    ax.plot(x, S[0, 60:160], color=BLUE, lw=1.5, label="店10軒の売れた数の合計")
    ax.set_ylim(0, None)
    ax.set_xlabel("日（温まる期間の60日のあと）")
    ax.set_ylabel("個／日")
    ax.set_title("売れた数から見込むと、卸の注文の上下は小さくなるが、売れ方よりは大きい（1回目の100日）")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, ncol=1)
    save(fig, "a1565_daily_lines.png", SRC)

    # 図2：倍率の棒（店の注文・卸の注文の2通り）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    vals = [res["base"]["store_orders_ratio_var_mean"], res["base"]["wholesale_orders_ratio_var_mean"], res["shared"]["wholesale_orders_ratio_var_mean"]]
    labs = ["店→卸の注文", "卸→メーカーの注文\n（基本）", "卸→メーカーの注文\n（売れた数から見込む）"]
    cols = [LIGHT, ORANGE, GREEN]
    xs = np.arange(3)
    ax.bar(xs, vals, color=cols, width=0.6)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.12, f"{v:.3f}倍", ha="center", fontsize=10)
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(xs, labs)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("注文の分散÷店の売れた数の合計の分散")
    ax.set_title("見込みのもとを替えると、メーカーへの注文の振れの倍率は下がる（200回の平均）")
    save(fig, "a1565_ratio_bars.png", SRC, y=-0.12)

    # 図3：27通りの比
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    for W, c in zip([3, 7, 28], [ORANGE, BLUE, GREEN]):
        sub = gdf[gdf.window_days == W]
        ax.scatter(sub.base_wholesale_ratio, sub.shared_wholesale_ratio, color=c, s=30, label=f"見込みの日数 {W}日")
    m = gdf.base_wholesale_ratio.max() * 1.05
    ax.plot([1, m], [1, m], color=GRAY, lw=0.8, ls=":")
    ax.text(60, 75, "同じ倍率の線", color=GRAY, fontsize=9, rotation=33)
    ax.set_xscale("log"); ax.set_yscale("log")
    tk = [1, 2, 5, 10, 20, 50, 100, 200]
    ax.set_xticks(tk, [str(v) for v in tk]); ax.set_yticks(tk, [str(v) for v in tk])
    ax.minorticks_off()
    ax.set_xlabel("基本の卸の注文の倍率（対数の目盛り）")
    ax.set_ylabel("売れた数から見込む卸の注文の倍率（対数）")
    ax.set_title("届くまでの日数・見込みの日数・売れ方の振れの27通りすべてで線の下")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "a1565_grid_scatter.png", SRC)

    with open(RES / "a1565_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
