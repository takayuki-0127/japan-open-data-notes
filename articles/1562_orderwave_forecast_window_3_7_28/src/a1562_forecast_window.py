"""1562 見込みを直近の何日分の平均で直すか（3日・7日・28日）で、振れの倍率はどれだけ変わるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。見込みの平均の幅だけを変える。seed 1562
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1562
RUNS, DAYS, WARM = 200, 365, 60
MU, SD, N_STORES, W, SAFETY, L = 20.0, 5.0, 10, 7, 1, 2
WINDOWS = [2, 3, 5, 7, 14, 28, 56]
MAIN_W = [3, 7, 28]
CVS = [1 / 8, 1 / 4, 1 / 2]
SRC = "出典：架空の日用品の店と卸（作成者が置いた売れ方と注文の決まりからの乱数、seed 1562）"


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
    m = L + 1 + SAFETY
    rows, keep = [], {}
    for w in WINDOWS:
        # 同じ売れ方で比べるため、乱数の流れは幅ごとに同じにする
        D, so, wo = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, L, W_store=w, W_whs=w)
        row = {"window_days": w}
        row.update(summarize(D, so, wo))
        row["formula_store"] = r(formula([(m, w)]))
        row["formula_whs"] = r(formula([(m, w), (m, w)]))
        Dn, son, won = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, L, W_store=w, W_whs=w, clip=False)
        row["noclip_store_ratio_mean"] = r(var_ratio(son.sum(2), Dn.sum(2)).mean())
        row["noclip_whs_ratio_mean"] = r(var_ratio(won, Dn.sum(2)).mean())
        # 確かめ：卸は7日のまま、店だけ幅を変える
        D2, so2, wo2 = simulate(np.random.default_rng(SEED), RUNS, N_STORES, L, L, W_store=w, W_whs=W)
        row["storeonly_whs_ratio_mean"] = r(var_ratio(wo2, D2.sum(2)).mean())
        row["storeonly_formula_whs"] = r(formula([(m, w), (m, W)]))
        rows.append(row)
        keep[w] = (D, so, wo)
    base = pd.DataFrame(rows)
    for c in ["store_ratio_mean", "whs_ratio_mean"]:
        base[c.replace("_mean", "_vs_w7")] = (base[c] / base.loc[base.window_days == 7, c].iloc[0]).round(3)
    base.to_csv(RES / "by_window.csv", index=False)

    grid = []
    for cv in CVS:
        for w in MAIN_W:
            if cv == SD / MU:
                D, so, wo = keep[w]
            else:
                D, so, wo = simulate(np.random.default_rng(SEED + int(cv * 1000)), RUNS, N_STORES, L, L, W_store=w, W_whs=w, cv=cv)
            g = {"cv": r(cv, 4), "window_days": w}; g.update(summarize(D, so, wo)); grid.append(g)
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "check_cv.csv", index=False)

    b = base.set_index("window_days")
    def pick(df, cv, w, c):
        return df[(df.cv == r(cv, 4)) & (df.window_days == w)][c].iloc[0]
    main_res = {
        "runs": RUNS, "days_counted": DAYS - WARM, "lead_days": L,
        "main": {f"W{w}": {k: b.loc[w, k] for k in ["store_ratio_mean", "store_ratio_p10", "store_ratio_p90", "whs_ratio_mean",
                                                    "whs_ratio_p10", "whs_ratio_p90", "formula_store", "formula_whs",
                                                    "noclip_store_ratio_mean", "noclip_whs_ratio_mean",
                                                    "store_zero_order_day_pct", "whs_zero_order_day_pct", "storeonly_whs_ratio_mean"]}
                 for w in MAIN_W},
        "store_ratio_W3_over_W28": r(b.loc[3, "store_ratio_mean"] / b.loc[28, "store_ratio_mean"]),
        "whs_ratio_W3_over_W28": r(b.loc[3, "whs_ratio_mean"] / b.loc[28, "whs_ratio_mean"]),
        "formula_store_W3_over_W28": r(b.loc[3, "formula_store"] / b.loc[28, "formula_store"]),
        "formula_whs_W3_over_W28": r(b.loc[3, "formula_whs"] / b.loc[28, "formula_whs"]),
        "check_cv_W3_over_W28": {str(r(cv, 4)): {"store": r(pick(gdf, cv, 3, "store_ratio_mean") / pick(gdf, cv, 28, "store_ratio_mean")),
                                                 "whs": r(pick(gdf, cv, 3, "whs_ratio_mean") / pick(gdf, cv, 28, "whs_ratio_mean"))} for cv in CVS},
    }
    main_res = json.loads(json.dumps(main_res, default=float))

    out = {"day": np.arange(1, DAYS + 1), "sales_total": keep[7][0][0].sum(1).astype(int)}
    for w in MAIN_W:
        out[f"store_orders_total_W{w}"] = keep[w][1][0].sum(1).astype(int)
        out[f"whs_orders_W{w}"] = keep[w][2][0].astype(int)
    pd.DataFrame(out).to_csv(DATA / "run1_daily_W3_W7_W28.csv", index=False)

    # 図1：幅ごとの倍率（店→卸、卸→メーカー）
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    xs = np.arange(len(WINDOWS))
    for ax, col, fcol, ttl, c in [(axes[0], "store_ratio_mean", "formula_store", "店10軒から卸への注文", BLUE),
                                  (axes[1], "whs_ratio_mean", "formula_whs", "卸からメーカーへの注文", ORANGE)]:
        ax.bar(xs, base[col], color=[c if w in MAIN_W else LIGHT for w in WINDOWS], width=0.65, label="数えた値（200回の平均）")
        ax.plot(xs, base[fcol], color=INK, lw=1.0, ls="--", marker="o", ms=3, label="負の注文も許すときの式の値")
        top = max(base[col].max(), base[fcol].max())
        txt = "数えた値\n" + "\n".join(f"直近{w}日：{b_:.3f}" for w, b_ in zip(WINDOWS, base[col]) if w in MAIN_W)
        ax.text(0.97, 0.62, txt, transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.set_xticks(xs, [f"{w}日" for w in WINDOWS]); ax.set_xlabel("見込みに使う直近の日数（各段）")
        ax.set_ylim(0, top * 1.1); ax.set_title(ttl, fontsize=11)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    axes[0].set_ylabel("注文の分散÷店10軒の売れた数の分散")
    fig.suptitle("見込みの幅を短くすると倍率は大きくなり、短い幅では式の値に届かない", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1562_by_window.png", SRC)

    # 図2：1回目の100日の卸からメーカーへの注文
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(61, 161)
    ax.plot(x, keep[3][2][0, 60:160], color=ORANGE, lw=1.3, label="卸の注文（直近3日）")
    ax.plot(x, keep[7][2][0, 60:160], color=GREEN, lw=1.3, label="卸の注文（7日、基本）")
    ax.plot(x, keep[28][2][0, 60:160], color=GRAY, lw=1.2, ls="--", label="卸の注文（28日）")
    ax.plot(x, keep[7][0][0, 60:160].sum(1), color=BLUE, lw=1.6, label="店10軒の売れた数の合計")
    ax.set_ylim(0, None); ax.set_xlabel("日（温まる期間の60日のあと、1回目）"); ax.set_ylabel("個／日")
    ax.set_title("同じ売れ方でも、3日の幅では卸の注文が0の日と大きな山をくり返す", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    save(fig, "a1562_daily_whs.png", SRC)

    # 図3：売れ方の振れを変えた確かめ（3日・7日・28日の倍率）
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for ax, col, ttl in [(axes[0], "store_ratio_mean", "店10軒から卸への注文"), (axes[1], "whs_ratio_mean", "卸からメーカーへの注文")]:
        top = gdf[col].max()
        for j, (w, c) in enumerate(zip(MAIN_W, [ORANGE, GREEN, GRAY])):
            vals = [pick(gdf, cv, w, col) for cv in CVS]
            ax.bar(np.arange(3) + (j - 1) * 0.27, vals, 0.27, color=c, label=f"直近{w}日")
            for i, v in enumerate(vals):
                ax.text(i + (j - 1) * 0.27, v + top * 0.02, f"{v:.3f}", ha="center", fontsize=7, rotation=90, va="bottom")
        ax.set_xticks(range(3), ["1/8", "1/4（基本）", "1/2"]); ax.set_xlabel("1軒の売れ方の標準偏差÷平均")
        ax.set_ylim(0, top * 1.25); ax.set_title(ttl, fontsize=11)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    axes[0].set_ylabel("注文の分散÷店10軒の売れた数の分散")
    fig.suptitle("どの振れでも3日＞7日＞28日の順は変わらない", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1562_check_cv.png", SRC)

    with open(RES / "a1562_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print(base.to_string()); print(gdf.to_string()); print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
