"""1561 届くまでの日数を0日から8日まで延ばすと、注文の振れの倍率はどれだけ大きくなるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。届くまでの日数だけを0〜8日に変える。seed 1561
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1561
RUNS, DAYS, WARM = 200, 365, 60
MU, SD, N_STORES, W, SAFETY = 20.0, 5.0, 10, 7, 1
LEADS = list(range(0, 9))
CVS = [1 / 8, 1 / 4, 1 / 2]
SRC = "出典：架空の日用品の店と卸（作成者が置いた売れ方と注文の決まりからの乱数、seed 1561）"


def simulate(rng, runs, n_stores, L_store, L_whs, W_store=W, W_whs=W, cv=SD / MU, clip=True, days=DAYS):
    """店と卸の注文を1日ずつ進める。注文は「見込み×(届くまでの日数+1)+安全分（見込みの1日分）」から
    手元の在庫と頼んだがまだ届いていない分（在庫の位置）を引いた数（1個単位に切り上げ、clip=True なら0未満は0）。
    在庫の位置は「前の位置＋頼んだ数−出た数」で動く。足りない分はあとで届けるので、在庫の位置は届く日によらない"""
    D = np.rint(np.maximum(rng.normal(MU, MU * cv, (runs, days, n_stores)), 0.0))
    ms, mw = L_store + 1 + SAFETY, L_whs + 1 + SAFETY
    hist = np.full((runs, W_store, n_stores), MU)
    P = np.full((runs, n_stores), MU * ms)
    so = np.zeros((runs, days, n_stores))
    w_hist = np.full((runs, W_whs), MU * n_stores)
    w_P = np.full(runs, MU * n_stores * mw)
    wo = np.zeros((runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W_store] = d
        P -= d
        q = hist.mean(1) * ms - P
        q = np.ceil((np.maximum(q, 0.0) if clip else q) - 1e-9)
        P += q
        so[:, t] = q
        inc = q.sum(1)
        w_hist[:, t % W_whs] = inc
        w_P -= inc
        qw = w_hist.mean(1) * mw - w_P
        qw = np.ceil((np.maximum(qw, 0.0) if clip else qw) - 1e-9)
        w_P += qw
        wo[:, t] = qw
    return D, so, wo


def formula(stages):
    """負の注文も許すときの式の値。1つの段の注文＝受けた量＋(m/W)×(今日の受けた量−W日前の受けた量)。
    stages は [(m, W), ...]。売れた数が日ごとに関係ないとき、分散の比は係数の2乗の和"""
    h = np.array([1.0])
    for m, w in stages:
        g = np.zeros(w + 1); g[0] = 1 + m / w; g[w] = -m / w
        h = np.convolve(h, g)
    return float((h ** 2).sum())


def var_ratio(x, base):
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def summarize(D, so, wo):
    sales_t, orders_t = D.sum(2), so.sum(2)
    st, wh = var_ratio(orders_t, sales_t), var_ratio(wo, sales_t)
    return {"store_ratio_mean": r(st.mean()), "store_ratio_p10": r(np.percentile(st, 10)), "store_ratio_p90": r(np.percentile(st, 90)),
            "store_sd_ratio_mean": r(np.sqrt(st).mean()),
            "whs_ratio_mean": r(wh.mean()), "whs_ratio_p10": r(np.percentile(wh, 10)), "whs_ratio_p90": r(np.percentile(wh, 90)),
            "whs_sd_ratio_mean": r(np.sqrt(wh).mean()),
            "store_zero_order_day_pct": r((so[:, WARM:] == 0).mean() * 100, 2),
            "whs_zero_order_day_pct": r((wo[:, WARM:] == 0).mean() * 100, 2),
            "whs_order_max_over_mean": r((wo[:, WARM:].max(1) / wo[:, WARM:].mean(1)).mean(), 3)}


def main():
    t0 = time.time()
    rows, keep = [], {}
    for L in LEADS:
        # 同じ売れ方で比べるため、乱数の流れは日数ごとに同じにする
        D, so, wo = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, L)
        row = {"lead_days": L, "multiplier_days": L + 2}
        row.update(summarize(D, so, wo))
        row["formula_store"] = r(formula([(L + 2, W)]))
        row["formula_whs"] = r(formula([(L + 2, W), (L + 2, W)]))
        Dn, son, won = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, L, clip=False)
        row["noclip_store_ratio_mean"] = r(var_ratio(son.sum(2), Dn.sum(2)).mean())
        row["noclip_whs_ratio_mean"] = r(var_ratio(won, Dn.sum(2)).mean())
        # 確かめ：卸の届くまでの日数は2日のまま、店だけを変える
        D2, so2, wo2 = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, 2)
        row["storeonly_whs_ratio_mean"] = r(var_ratio(wo2, D2.sum(2)).mean())
        row["storeonly_formula_whs"] = r(formula([(L + 2, W), (4, W)]))
        rows.append(row)
        keep[L] = (D, so, wo)
    base = pd.DataFrame(rows)
    base["store_ratio_vs_L2"] = (base.store_ratio_mean / base.loc[base.lead_days == 2, "store_ratio_mean"].iloc[0]).round(3)
    base["whs_ratio_vs_L2"] = (base.whs_ratio_mean / base.loc[base.lead_days == 2, "whs_ratio_mean"].iloc[0]).round(3)
    base.to_csv(RES / "by_lead.csv", index=False)

    # 確かめ：売れ方の振れ（1/8・1/4・1/2）×日数（0・2・8）
    grid = []
    for cv in CVS:
        for L in [0, 2, 8]:
            if cv == SD / MU:
                D, so, wo = keep[L]
            else:
                D, so, wo = simulate(np.random.default_rng(SEED + int(cv * 1000)), RUNS, N_STORES, L, L, cv=cv)
            g = {"cv": r(cv, 4), "lead_days": L}; g.update(summarize(D, so, wo)); grid.append(g)
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "check_cv.csv", index=False)

    b = base.set_index("lead_days")
    main_res = {
        "runs": RUNS, "days_counted": DAYS - WARM,
        "store_ratio": {f"L{L}": b.loc[L, "store_ratio_mean"] for L in LEADS},
        "whs_ratio": {f"L{L}": b.loc[L, "whs_ratio_mean"] for L in LEADS},
        "formula_store": {f"L{L}": b.loc[L, "formula_store"] for L in LEADS},
        "formula_whs": {f"L{L}": b.loc[L, "formula_whs"] for L in LEADS},
        "store_ratio_L8_over_L0": r(b.loc[8, "store_ratio_mean"] / b.loc[0, "store_ratio_mean"]),
        "whs_ratio_L8_over_L0": r(b.loc[8, "whs_ratio_mean"] / b.loc[0, "whs_ratio_mean"]),
        "store_ratio_L8_over_L2": b.loc[8, "store_ratio_vs_L2"], "whs_ratio_L8_over_L2": b.loc[8, "whs_ratio_vs_L2"],
        "whs_zero_order_day_pct_L8": b.loc[8, "whs_zero_order_day_pct"], "whs_zero_order_day_pct_L2": b.loc[2, "whs_zero_order_day_pct"],
        "storeonly_whs_ratio_L8": b.loc[8, "storeonly_whs_ratio_mean"],
        "storeonly_whs_ratio_L8_over_L2": r(b.loc[8, "storeonly_whs_ratio_mean"] / b.loc[2, "storeonly_whs_ratio_mean"]),
        "check_cv_store_L8_over_L0": {str(cv): r(gdf[(gdf.cv == cv) & (gdf.lead_days == 8)].store_ratio_mean.iloc[0] /
                                              gdf[(gdf.cv == cv) & (gdf.lead_days == 0)].store_ratio_mean.iloc[0]) for cv in gdf.cv.unique()},
        "check_cv_whs_L8_over_L0": {str(cv): r(gdf[(gdf.cv == cv) & (gdf.lead_days == 8)].whs_ratio_mean.iloc[0] /
                                            gdf[(gdf.cv == cv) & (gdf.lead_days == 0)].whs_ratio_mean.iloc[0]) for cv in gdf.cv.unique()},
    }
    main_res = json.loads(json.dumps(main_res, default=float))

    # データ：1回目の1年分（届くまで0日・2日・8日）
    out = {"day": np.arange(1, DAYS + 1), "sales_total": keep[2][0][0].sum(1).astype(int)}
    for L in [0, 2, 8]:
        out[f"store_orders_total_L{L}"] = keep[L][1][0].sum(1).astype(int)
        out[f"whs_orders_L{L}"] = keep[L][2][0].astype(int)
    pd.DataFrame(out).to_csv(DATA / "run1_daily_L0_L2_L8.csv", index=False)

    # 図1：日数ごとの倍率（店→卸、卸→メーカー）と式の値
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, col, fcol, ttl, c in [(axes[0], "store_ratio_mean", "formula_store", "店10軒から卸への注文", BLUE),
                                  (axes[1], "whs_ratio_mean", "formula_whs", "卸からメーカーへの注文", ORANGE)]:
        ax.bar(base.lead_days, base[col], color=c, width=0.65, label="数えた値（200回の平均、0・2・8日に値）")
        ax.plot(base.lead_days, base[fcol], color=INK, lw=1.0, ls="--", marker="o", ms=3, label="負の注文も許すときの式の値")
        for x in [0, 2, 8]:
            v, fv = base.loc[x, col], base.loc[x, fcol]
            top = max(base[col].max(), base[fcol].max())
            if fv - v > top * 0.08:  # 式の点が棒より離れて上にあるときは、棒の中に書く（式の値と読み違えないように）
                ax.text(x, v - top * 0.03, f"{v:.3f}", ha="center", fontsize=7, va="top", color="white")
            else:
                ax.text(x, max(v, fv) + top * 0.04, f"{v:.3f}", ha="center", fontsize=8.5, va="bottom")
        ax.set_xticks(LEADS); ax.set_xlabel("届くまでの日数（各段）")
        ax.set_ylim(0, max(base[col].max(), base[fcol].max()) * 1.22)
        ax.set_title(ttl, fontsize=11)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    axes[0].set_ylabel("注文の分散÷店10軒の売れた数の分散")
    fig.suptitle("届くまでの日数を延ばすと倍率は大きくなり、上の段ほど伸びが大きい", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1561_by_lead.png", SRC)

    # 図2：1回目の100日（61〜160日目）の卸からメーカーへの注文（0日・2日・8日）
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(61, 161)
    ax.plot(x, keep[8][2][0, 60:160], color=ORANGE, lw=1.3, label="卸の注文（届くまで8日）")
    ax.plot(x, keep[2][2][0, 60:160], color=GREEN, lw=1.3, label="卸の注文（2日、基本）")
    ax.plot(x, keep[0][2][0, 60:160], color=GRAY, lw=1.2, ls="--", label="卸の注文（0日）")
    ax.plot(x, keep[2][0][0, 60:160].sum(1), color=BLUE, lw=1.6, label="店10軒の売れた数の合計")
    ax.set_ylim(0, None); ax.set_xlabel("日（温まる期間の60日のあと、1回目）"); ax.set_ylabel("個／日")
    ax.set_title("同じ売れ方でも、8日では卸の注文が0の日と大きな山をくり返す", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    save(fig, "a1561_daily_whs.png", SRC)

    # 図3：売れ方の振れを変えた確かめ（8日÷0日）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["1/8", "1/4（基本）", "1/2"]
    sv = [main_res["check_cv_store_L8_over_L0"][str(r(cv, 4))] for cv in CVS]
    wv = [main_res["check_cv_whs_L8_over_L0"][str(r(cv, 4))] for cv in CVS]
    xs = np.arange(3)
    ax.bar(xs - 0.18, sv, 0.36, color=BLUE, label="店10軒から卸への注文")
    ax.bar(xs + 0.18, wv, 0.36, color=ORANGE, label="卸からメーカーへの注文")
    for xi, a, c in zip(xs, sv, wv):
        ax.text(xi - 0.18, a + 0.4, f"{a:.3f}倍", ha="center", fontsize=8)
        ax.text(xi + 0.18, c + 0.4, f"{c:.3f}倍", ha="center", fontsize=8)
    ax.set_xticks(xs, labs); ax.set_xlabel("1軒の売れ方の標準偏差÷平均")
    ax.set_ylabel("8日の倍率÷0日の倍率"); ax.set_ylim(0, max(wv) * 1.2)
    ax.set_title("売れ方の振れが大きいと、0で止まる日が増えて伸びは小さく出る", fontsize=11.5)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "a1561_check_cv.png", SRC)

    with open(RES / "a1561_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(base.to_string()); print(gdf.to_string()); print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
