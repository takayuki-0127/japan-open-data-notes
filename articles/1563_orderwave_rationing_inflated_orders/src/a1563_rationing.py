"""1563 在庫が足りないときに卸が頼まれた数の割合で配ると知っている店が、足りなくなりそうな時期に多めに頼むと、
卸から見える注文はどれだけふくらみ、本当の売れ方とどれだけ離れるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。
共通の場から変えた所：①メーカーが作れる量に、151〜180日目の30日だけ上限（1日170個＝平均の85%）を置く
②卸の手元が足りない日は、店の注文の数の割合で配り、配れなかった分は取り消す（店はあらためて頼む）
③「多めに頼む」店は、前の日に頼んだ数のうち届けると言われた割合（配られた割合）が1未満なら、その日の注文をその割合で割り戻して頼む（3倍まで）
seed 1563
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1563
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES, L, W = 20.0, 10, 2, 7
CUT_START, CUT_DAYS, CUT_SHARE = 150, 30, 0.85          # 0始まりの日の番号（150＝151日目）
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文・配り方の決まりからの乱数、seed 1563）"


def simulate(rng, game, cap_mult=3.0, cut_share=CUT_SHARE, cut_days=CUT_DAYS, runs=RUNS, days=DAYS):
    D = np.maximum(rng.normal(MU, MU * 0.25, (runs, days, N_STORES)), 0.0)
    mult = L + 1 + 1
    hist = np.full((runs, W, N_STORES), MU)
    I = np.full((runs, N_STORES), MU * 2)                    # 店の手元（負は客にあとで渡す分）
    arr_s = np.zeros((runs, days + L + 1, N_STORES)); arr_s[:, 1:L + 1] = MU   # 店へ届く途中
    fill = np.ones((runs, N_STORES))                          # 前の日に配られた割合
    w_hist = np.full((runs, W), MU * N_STORES)
    Wh = np.full(runs, MU * N_STORES * 2)                     # 卸の手元
    arr_w = np.zeros((runs, days + L + 1)); arr_w[:, 1:L + 1] = MU * N_STORES   # 卸へ届く途中
    B = np.zeros(runs)                                        # メーカーが作りきれずに残っている分
    cap = np.full(days, np.inf); cap[CUT_START:CUT_START + cut_days] = MU * N_STORES * cut_share
    rec = {k: np.zeros((runs, days)) for k in ["sales", "q_store", "shipped", "q_wh", "wh_stock", "backlog_maker", "short_day", "store_stock", "inflate"]}
    for t in range(days):
        I += arr_s[:, t]
        Wh += arr_w[:, t]
        d = D[:, t]
        I -= d
        hist[:, t % W] = d
        F = hist.mean(1)
        intransit = arr_s[:, t + 1:t + L + 1].sum(1)
        q = np.maximum(F * mult - (I + intransit), 0.0)
        if game:
            boost = np.minimum(1.0 / np.maximum(fill, 1e-9), cap_mult)
            q = q * np.where(fill < 1.0, boost, 1.0)
        Q = q.sum(1)
        short = Wh < Q - 1e-9
        ratio = np.where(short, Wh / np.maximum(Q, 1e-9), 1.0)
        ship = q * ratio[:, None]
        fill = np.where(q > 0, ratio[:, None], 1.0)
        Wh -= ship.sum(1)
        arr_s[:, t + L] += ship
        w_hist[:, t % W] = Q
        Fw = w_hist.mean(1)
        Pw = Wh + arr_w[:, t + 1:t + L + 1].sum(1) + B
        qw = np.maximum(Fw * mult - Pw, 0.0)
        B += qw
        m = np.minimum(B, cap[t])
        B -= m
        arr_w[:, t + L] += m
        rec["sales"][:, t] = d.sum(1); rec["q_store"][:, t] = Q; rec["shipped"][:, t] = ship.sum(1)
        rec["q_wh"][:, t] = qw; rec["wh_stock"][:, t] = Wh; rec["backlog_maker"][:, t] = B
        rec["short_day"][:, t] = short; rec["store_stock"][:, t] = I.sum(1)
    return rec


def r(v, k=3):
    return round(float(v), k)


def ma7(x):
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    out = (c[:, 7:] - c[:, :-7]) / 7
    return np.concatenate([np.full((x.shape[0], 6), np.nan), out], axis=1)


def summarize(rec, cut_days=CUT_DAYS):
    S, Q, qw = rec["sales"], rec["q_store"], rec["q_wh"]
    a, b = CUT_START, CUT_START + cut_days
    after = slice(b, b + 60)
    s7, q7 = ma7(S), ma7(Q)
    gap = np.abs(Q - S)
    short = rec["short_day"]
    # 足りない日がはじめて出た日から、上限が終わって30日後まで
    win = slice(a, b + 30)
    return {
        "short_days_mean": r(short[:, WARM:].sum(1).mean(), 2),
        "short_days_in_cut_mean": r(short[:, a:b].sum(1).mean(), 2),
        "short_days_outside_cut_mean": r(short[:, WARM:].sum(1).mean() - short[:, a:b].sum(1).mean(), 2),
        "first_short_day_mean": r(np.nanmean(np.where(short[:, a:b + 30].any(1), short[:, a:b + 30].argmax(1) + a + 1, np.nan)), 1),
        "orders_over_sales_in_cut": r(Q[:, a:b].sum(1).mean() / S[:, a:b].sum(1).mean()),
        "orders_over_sales_cut_plus30": r(Q[:, win].sum(1).mean() / S[:, win].sum(1).mean()),
        "orders_over_sales_after60": r(Q[:, after].sum(1).mean() / S[:, after].sum(1).mean()),
        "peak_ma7_orders_over_200": r(np.nanmax(q7[:, a:b + 60], 1).mean() / (MU * N_STORES)),
        "peak_day_orders_mean": r(Q[:, a:b + 60].max(1).mean(), 1),
        "low_ma7_orders_after_over_200": r(np.nanmin(q7[:, b:b + 60], 1).mean() / (MU * N_STORES)),
        "days_orders_below_half_sales_after60": r((Q[:, after] < 0.5 * S[:, after]).sum(1).mean(), 2),
        "days_orders_zero_after60": r((Q[:, after] == 0).sum(1).mean(), 2),
        "mean_abs_gap_orders_sales_cut_plus60": r(gap[:, a:b + 60].mean(), 2),
        "mean_abs_gap_orders_sales_quiet": r(gap[:, WARM:a].mean(), 2),
        "ratio_var_orders_year": r((Q[:, WARM:].var(1) / S[:, WARM:].var(1)).mean()),
        "ratio_var_wholesale_orders_year": r((qw[:, WARM:].var(1) / S[:, WARM:].var(1)).mean()),
        "peak_wholesale_order_over_200": r(qw[:, a:b + 60].max(1).mean() / (MU * N_STORES)),
        "peak_maker_backlog": r(rec["backlog_maker"][:, a:b + 60].max(1).mean(), 1),
        "peak_wh_stock_after": r(rec["wh_stock"][:, b:b + 60].max(1).mean(), 1),
        "peak_store_stock_after": r(rec["store_stock"][:, b:b + 60].max(1).mean(), 1),
        "min_store_stock_in_cut": r(rec["store_stock"][:, a:b + 30].min(1).mean(), 1),
        "shipped_over_sales_cut_plus60": r(rec["shipped"][:, a:b + 60].sum(1).mean() / S[:, a:b + 60].sum(1).mean()),
    }


def main():
    t0 = time.time()
    res = {"runs": RUNS, "days_counted": DAYS - WARM, "cut_days": [CUT_START + 1, CUT_START + CUT_DAYS], "cut_cap_per_day": MU * N_STORES * CUT_SHARE,
           "boost_cap": 3.0}
    recs = {}
    for name, g in [("honest", False), ("game", True)]:
        recs[name] = simulate(np.random.default_rng(SEED), g)       # 同じ売れ方で比べる
        res[name] = summarize(recs[name])
    res["game_over_honest_orders_in_cut"] = r(res["game"]["orders_over_sales_in_cut"] / res["honest"]["orders_over_sales_in_cut"])
    res["game_over_honest_ratio_var_year"] = r(res["game"]["ratio_var_orders_year"] / res["honest"]["ratio_var_orders_year"])
    res["game_over_honest_gap"] = r(res["game"]["mean_abs_gap_orders_sales_cut_plus60"] / res["honest"]["mean_abs_gap_orders_sales_cut_plus60"])
    # 上限を置かない年（足りない日がほとんど出ない）
    nocut = {}
    for name, g in [("honest", False), ("game", True)]:
        rc = simulate(np.random.default_rng(SEED), g, cut_share=10.0)
        nocut[name] = {"short_days_mean": r(rc["short_day"][:, WARM:].sum(1).mean(), 2),
                       "ratio_var_orders_year": r((rc["q_store"][:, WARM:].var(1) / rc["sales"][:, WARM:].var(1)).mean())}
    res["no_cut"] = nocut
    res["no_cut_cap_per_day"] = MU * N_STORES * 10.0

    # 確かめ：上限の深さ×割り戻しの上限、上限の長さ
    grid = []
    for share in [0.9, 0.85, 0.75]:
        for days_ in [15, 30, 60]:
            for capm in [None, 1.5, 3.0, 10.0]:
                if share == CUT_SHARE and days_ == CUT_DAYS and capm in (None, 3.0):
                    s = res["honest" if capm is None else "game"]
                else:
                    seed = SEED + int(share * 100) * 10 + days_ * 1000 + (0 if capm is None else int(capm * 10))
                    rc = simulate(np.random.default_rng(seed), capm is not None, cap_mult=capm or 1.0, cut_share=share, cut_days=days_)
                    s = summarize(rc, cut_days=days_)
                grid.append({"cut_share": share, "cut_days": days_, "boost_cap": "honest" if capm is None else capm,
                             "orders_over_sales_in_cut": s["orders_over_sales_in_cut"], "peak_ma7_orders_over_200": s["peak_ma7_orders_over_200"],
                             "low_ma7_orders_after_over_200": s["low_ma7_orders_after_over_200"],
                             "days_orders_below_half_sales_after60": s["days_orders_below_half_sales_after60"],
                             "mean_abs_gap_orders_sales_cut_plus60": s["mean_abs_gap_orders_sales_cut_plus60"],
                             "short_days_mean": s["short_days_mean"], "ratio_var_orders_year": s["ratio_var_orders_year"]})
    gdf = pd.DataFrame(grid)
    hon = gdf[gdf.boost_cap == "honest"].set_index(["cut_share", "cut_days"]).orders_over_sales_in_cut
    gdf["game_over_honest_in_cut"] = [None if b_ == "honest" else r(v / hon[(s_, d_)]) for s_, d_, b_, v in
                                      zip(gdf.cut_share, gdf.cut_days, gdf.boost_cap, gdf.orders_over_sales_in_cut)]
    gdf.to_csv(RES / "grid.csv", index=False)
    gm, hn = gdf[gdf.boost_cap != "honest"], gdf[gdf.boost_cap == "honest"]
    res["grid_summary"] = {"game_cases": len(gm), "honest_cases": len(hn),
                           "game_orders_over_sales_in_cut_min_max": [float(gm.orders_over_sales_in_cut.min()), float(gm.orders_over_sales_in_cut.max())],
                           "honest_orders_over_sales_in_cut_min_max": [float(hn.orders_over_sales_in_cut.min()), float(hn.orders_over_sales_in_cut.max())],
                           "game_over_honest_in_cut_min_max": [float(gm.game_over_honest_in_cut.min()), float(gm.game_over_honest_in_cut.max())],
                           "game_low_ma7_after_min_max": [float(gm.low_ma7_orders_after_over_200.min()), float(gm.low_ma7_orders_after_over_200.max())],
                           "honest_low_ma7_after_min_max": [float(hn.low_ma7_orders_after_over_200.min()), float(hn.low_ma7_orders_after_over_200.max())],
                           "game_days_below_half_after_min_max": [float(gm.days_orders_below_half_sales_after60.min()), float(gm.days_orders_below_half_sales_after60.max())]}
    print(gdf.to_string())

    # データ：1回目の141〜260日目
    h, g = recs["honest"], recs["game"]
    sl = slice(140, 260)
    pd.DataFrame({"day": np.arange(141, 261), "sales_total": h["sales"][0, sl].round(2),
                  "orders_to_wholesale_honest": h["q_store"][0, sl].round(2), "orders_to_wholesale_game": g["q_store"][0, sl].round(2),
                  "shipped_honest": h["shipped"][0, sl].round(2), "shipped_game": g["shipped"][0, sl].round(2),
                  "wholesale_orders_honest": h["q_wh"][0, sl].round(2), "wholesale_orders_game": g["q_wh"][0, sl].round(2),
                  "wholesale_stock_game": g["wh_stock"][0, sl].round(2), "short_day_game": g["short_day"][0, sl].astype(int)}).to_csv(DATA / "run1_days141_260.csv", index=False)
    res["grid_n"] = len(gdf)

    # 図1：200回の平均の動き（店10軒から卸への注文の合計、7日平均）
    x = np.arange(1, DAYS + 1)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.axvspan(CUT_START + 1, CUT_START + CUT_DAYS, color=LIGHT, alpha=0.35, lw=0)
    ax.text(CUT_START + 2, 15, "メーカーの上限の30日", fontsize=9, color=INK)
    ax.plot(x, ma7(g["q_store"]).mean(0), color=ORANGE, lw=1.8, label="多めに頼む店（割り戻し、3倍まで）")
    ax.plot(x, ma7(h["q_store"]).mean(0), color=GREEN, lw=1.6, label="頼み方を変えない店")
    ax.plot(x, ma7(h["sales"]).mean(0), color=BLUE, lw=1.4, ls="--", label="店10軒の売れた数の合計")
    ax.set_xlim(121, 271); ax.set_ylim(0, None)
    ax.set_xlabel("日")
    ax.set_ylabel("個／日（7日平均、200回の平均）")
    ax.set_title("卸から見える注文：足りない時期にふくらみ、そのあと売れた数より下に落ちる")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "a1563_orders_wave.png", SRC)

    # 図2：1回目の日ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    xs = np.arange(141, 261)
    ax.axvspan(CUT_START + 1, CUT_START + CUT_DAYS, color=LIGHT, alpha=0.35, lw=0)
    ax.plot(xs, g["q_store"][0, sl], color=ORANGE, lw=1.4, label="多めに頼む店の注文の合計")
    ax.plot(xs, g["shipped"][0, sl], color=INK, lw=1.0, label="卸が配った数（多めに頼む店）")
    ax.plot(xs, h["sales"][0, sl], color=BLUE, lw=1.2, ls="--", label="売れた数の合計")
    ax.set_ylim(0, None)
    ax.set_xlabel("日")
    ax.set_ylabel("個／日")
    ax.set_title("1回目の120日：配れる日が来ると一度に配られ、そのあと注文が止まる")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "a1563_run1_days.png", SRC)

    # 図3：確かめ（上限30日、深さ×割り戻しの上限）の足りない30日の注文÷売れた数
    sub = gdf[gdf.cut_days == 30]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    caps = ["honest", 1.5, 3.0, 10.0]
    capl = ["変えない", "1.5倍まで", "3倍まで（基本）", "10倍まで"]
    colors = [GREEN, LIGHT, ORANGE, INK]
    xs3 = np.arange(3); wd = 0.2
    for i, (cpm, lab, c) in enumerate(zip(caps, capl, colors)):
        vals = [float(sub[(sub.cut_share == s_) & (sub.boost_cap.astype(str) == str(cpm))].orders_over_sales_in_cut.iloc[0]) for s_ in [0.9, 0.85, 0.75]]
        ax.bar(xs3 + (i - 1.5) * wd, vals, width=wd, color=c, label=lab)
        for xi, v in zip(xs3 + (i - 1.5) * wd, vals):
            ax.text(xi, v + 0.3, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(xs3, ["上限 90%", "上限 85%（基本）", "上限 75%"])
    ax.set_ylim(0, 26)
    ax.set_ylabel("30日の注文の合計÷売れた数の合計（倍）")
    ax.set_title("上限の30日に卸が受けた注文は、売れた数の何倍か（200回の平均）")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    save(fig, "a1563_grid_bars.png", SRC)

    with open(RES / "a1563_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
