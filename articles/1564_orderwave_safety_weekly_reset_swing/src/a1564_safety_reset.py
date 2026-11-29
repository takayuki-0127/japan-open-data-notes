"""1564 安全分を「見込みの1日分」と決めておくのと、毎週の売れ方の振れから決め直すのとで、振れの倍率はさらに大きくなるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま。変えるのは安全分の決め方だけ。seed 1564
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1564
RUNS, DAYS, WARM = 200, 365, 60
MU, N_STORES, L, W = 20.0, 10, 2, 7
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1564）"
RULES = {"day1": "見込みの1日分（基本）", "const": "決まった数（動かさない）", "weekly": "毎週、直近7日の振れから決め直す"}


class Tier:
    """1つの段（店ならN軒をまとめて持つ）。受けた量 x から、見込み・安全分・注文を出す"""

    def __init__(self, runs, n, level, rule, z, sd_win, every):
        self.rule, self.z, self.sd_win, self.every = rule, z, sd_win, every
        self.hist = np.full((runs, W, n), level)                         # 見込み用（直近7日）
        self.sdb = np.full((runs, max(sd_win, 1), n), level)             # 振れ用（直近 sd_win 日）
        self.level = level
        self.ss = np.full((runs, n), level) if rule != "weekly" else np.full((runs, n), 0.0)
        self.P = np.full((runs, n), level * (L + 1) + self.ss[0, 0])

    def step(self, t, x):
        self.hist[:, t % W] = x
        self.sdb[:, t % self.sd_win] = x
        F = self.hist.mean(1)
        if self.rule == "day1":
            self.ss = F
        elif self.rule == "const":
            self.ss = np.full_like(F, self.level)
        elif self.rule == "weekly" and t % self.every == 0:
            self.ss = self.z * self.sdb.std(1, ddof=1) * np.sqrt(L + 1)
        self.P -= x
        q = np.maximum(F * (L + 1) + self.ss - self.P, 0.0)
        self.P += q
        return q


def simulate(rng, rule, z=2.0, sd_win=7, every=7, cv=0.25, runs=RUNS, days=DAYS):
    D = np.maximum(rng.normal(MU, MU * cv, (runs, days, N_STORES)), 0.0)
    st = Tier(runs, N_STORES, MU, rule, z, sd_win, every)
    wh = Tier(runs, 1, MU * N_STORES, rule, z, sd_win, every)
    so = np.zeros((runs, days)); wo = np.zeros((runs, days))
    ss_s = np.zeros((runs, days)); ss_w = np.zeros((runs, days))
    for t in range(days):
        q = st.step(t, D[:, t])
        inc = q.sum(1)
        qw = wh.step(t, inc[:, None])[:, 0]
        so[:, t], wo[:, t] = inc, qw
        ss_s[:, t], ss_w[:, t] = st.ss.sum(1), wh.ss[:, 0]
    return D.sum(2), so, wo, ss_s, ss_w


def vr(x, base):
    return x[:, WARM:].var(1) / base[:, WARM:].var(1)


def r(v, k=3):
    return round(float(v), k)


def summarize(S, so, wo, ss_s, ss_w):
    rs, rw = vr(so, S), vr(wo, S)
    d_s = np.abs(np.diff(ss_s[:, WARM:], axis=1)); d_w = np.abs(np.diff(ss_w[:, WARM:], axis=1))
    return {"store_ratio_var_mean": r(rs.mean()), "store_ratio_var_p10_p90": [r(np.percentile(rs, 10)), r(np.percentile(rs, 90))],
            "wholesale_ratio_var_mean": r(rw.mean()), "wholesale_ratio_var_p10_p90": [r(np.percentile(rw, 10)), r(np.percentile(rw, 90))],
            "store_ratio_sd_mean": r(np.sqrt(rs).mean()), "wholesale_ratio_sd_mean": r(np.sqrt(rw).mean()),
            "safety_store_total_mean": r(ss_s[:, WARM:].mean(), 1), "safety_wholesale_mean": r(ss_w[:, WARM:].mean(), 1),
            "safety_store_total_sd": r(ss_s[:, WARM:].std(1).mean(), 2), "safety_wholesale_sd": r(ss_w[:, WARM:].std(1).mean(), 2),
            "safety_store_total_daily_abs_change_mean": r(d_s.mean(), 2), "safety_wholesale_daily_abs_change_mean": r(d_w.mean(), 2),
            "store_zero_order_day_pct": r((so[:, WARM:] == 0).mean() * 100, 2), "wholesale_zero_order_day_pct": r((wo[:, WARM:] == 0).mean() * 100, 2)}, rs, rw


def main():
    t0 = time.time()
    res = {"runs": RUNS, "days_counted": DAYS - WARM, "z_base": 2.0, "sd_window_base": 7, "reset_every_base": 7}
    keep = {}
    for k in RULES:
        S, so, wo, ss_s, ss_w = simulate(np.random.default_rng(SEED), k)   # 3つの決め方で同じ売れ方を使う
        summ, rs, rw = summarize(S, so, wo, ss_s, ss_w)
        res[k] = summ
        keep[k] = (S, so, wo, ss_s, ss_w, rs, rw)
    b, w = keep["day1"], keep["weekly"]
    res["weekly_over_day1_store"] = r(w[5].mean() / b[5].mean())
    res["weekly_over_day1_wholesale"] = r(w[6].mean() / b[6].mean())
    res["weekly_higher_runs_pct_store"] = r((w[5] > b[5]).mean() * 100, 1)
    res["weekly_higher_runs_pct_wholesale"] = r((w[6] > b[6]).mean() * 100, 1)
    c = keep["const"]
    res["const_over_day1_store"] = r(c[5].mean() / b[5].mean())
    res["const_over_day1_wholesale"] = r(c[6].mean() / b[6].mean())
    res["weekly_over_const_store"] = r(w[5].mean() / c[5].mean())
    res["weekly_over_const_wholesale"] = r(w[6].mean() / c[6].mean())
    res["weekly_higher_than_const_runs_pct_wholesale"] = r((w[6] > c[6]).mean() * 100, 1)
    # 決め直す日とそれ以外の日の、卸の注文の売れた数からのずれ（2乗の平均）
    S, wo = w[0], w[2]
    dev = (wo - S)[:, WARM:] ** 2
    reset_day = (np.arange(DAYS)[WARM:] % 7 == 0)
    # 注文を0で止めないときの式：見込みに掛かる日数を k×7 とすると、店＝(1+k)²+k²、卸＝(1+k)⁴+4k²(1+k)²+k⁴
    fs = lambda k: (1 + k) ** 2 + k ** 2
    fw = lambda k: (1 + k) ** 4 + 4 * k ** 2 * (1 + k) ** 2 + k ** 4
    res["formula"] = {"day1_k": "4/7", "const_k": "3/7", "day1_store": r(fs(4 / 7)), "day1_wholesale": r(fw(4 / 7)),
                      "const_store": r(fs(3 / 7)), "const_wholesale": r(fw(3 / 7))}
    res["weekly_wholesale_sq_dev_reset_day_over_other"] = r(dev[:, reset_day].mean() / dev[:, ~reset_day].mean())
    Sb, wob = b[0], b[2]
    devb = (wob - Sb)[:, WARM:] ** 2
    res["day1_wholesale_sq_dev_reset_day_over_other"] = r(devb[:, reset_day].mean() / devb[:, ~reset_day].mean())

    # 確かめ：z・振れを見る日数・決め直す間隔・売れ方の振れ
    const_by_cv = {}
    for cv in [0.125, 0.25, 0.5]:
        if cv == 0.25:
            const_by_cv[cv] = (c[5].mean(), c[6].mean())
        else:
            S, so, wo, _, _ = simulate(np.random.default_rng(SEED + 50000 + int(cv * 10000)), "const", cv=cv)
            const_by_cv[cv] = (vr(so, S).mean(), vr(wo, S).mean())
    grid = []
    for z in [1.0, 2.0, 3.0]:
        for sd_win, every in [(7, 7), (28, 7), (7, 1), (28, 28)]:
            for cv in [0.125, 0.25, 0.5]:
                if z == 2.0 and sd_win == 7 and every == 7 and cv == 0.25:
                    rs, rw, ssm = w[5], w[6], res["weekly"]["safety_store_total_mean"]
                    rsb, rwb = b[5], b[6]
                else:
                    g = SEED + int(z * 10) + 100 * sd_win + 1000 * every + int(cv * 10000)
                    S, so, wo, ss_s, ss_w = simulate(np.random.default_rng(g), "weekly", z=z, sd_win=sd_win, every=every, cv=cv)
                    rs, rw, ssm = vr(so, S), vr(wo, S), r(ss_s[:, WARM:].mean(), 1)
                    S, so, wo, _, _ = simulate(np.random.default_rng(g), "day1", cv=cv)
                    rsb, rwb = vr(so, S), vr(wo, S)
                grid.append({"z": z, "sd_window_days": sd_win, "reset_every_days": every, "cv": cv,
                             "day1_store_ratio": r(rsb.mean()), "day1_wholesale_ratio": r(rwb.mean()),
                             "reset_store_ratio": r(rs.mean()), "reset_wholesale_ratio": r(rw.mean()),
                             "reset_over_day1_store": r(rs.mean() / rsb.mean()), "reset_over_day1_wholesale": r(rw.mean() / rwb.mean()),
                             "const_store_ratio": r(const_by_cv[cv][0]), "const_wholesale_ratio": r(const_by_cv[cv][1]),
                             "reset_over_const_store": r(rs.mean() / const_by_cv[cv][0]), "reset_over_const_wholesale": r(rw.mean() / const_by_cv[cv][1]),
                             "reset_safety_store_total_mean": ssm})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    res["grid_n"] = len(gdf)
    res["grid_reset_over_day1_wholesale_min_max"] = [r(gdf.reset_over_day1_wholesale.min()), r(gdf.reset_over_day1_wholesale.max())]
    res["grid_reset_over_day1_store_min_max"] = [r(gdf.reset_over_day1_store.min()), r(gdf.reset_over_day1_store.max())]
    res["grid_reset_higher_wholesale_count"] = int((gdf.reset_over_day1_wholesale > 1).sum())
    res["grid_reset_higher_store_count"] = int((gdf.reset_over_day1_store > 1).sum())
    res["grid_reset_over_const_wholesale_min_max"] = [r(gdf.reset_over_const_wholesale.min()), r(gdf.reset_over_const_wholesale.max())]
    res["grid_reset_over_const_store_min_max"] = [r(gdf.reset_over_const_store.min()), r(gdf.reset_over_const_store.max())]
    res["grid_reset_higher_than_const_wholesale_count"] = int((gdf.reset_over_const_wholesale > 1).sum())
    sub = gdf[gdf.cv == 0.25]
    res["grid_cv025"] = sub[["z", "sd_window_days", "reset_every_days", "reset_over_day1_store", "reset_over_day1_wholesale", "reset_over_const_wholesale"]].to_dict("records")

    # データ：1回目の1年分
    S, so_b, wo_b, _, ssw_b = b[:5]
    _, so_w, wo_w, sss_w, ssw_w = w[:5]
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": S[0].round(2),
                  "store_orders_day1": so_b[0].round(2), "wholesale_orders_day1": wo_b[0].round(2), "wholesale_safety_day1": ssw_b[0].round(2),
                  "store_orders_weekly": so_w[0].round(2), "wholesale_orders_weekly": wo_w[0].round(2),
                  "store_safety_total_weekly": sss_w[0].round(2), "wholesale_safety_weekly": ssw_w[0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：卸の安全分の動き（1回目の100日）
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(61, 161)
    ax.plot(x, ssw_b[0, 60:160], color=BLUE, lw=1.5, label="見込みの1日分（基本）")
    ax.step(x, ssw_w[0, 60:160], where="post", color=ORANGE, lw=1.5, label="毎週、直近7日の振れから決め直す（z=2）")
    ax.set_ylim(0, None)
    ax.set_xlabel("日（温まる期間の60日のあと）")
    ax.set_ylabel("卸の安全分（個）")
    ax.set_title("卸の安全分：決め直すと、週ごとに段になって大きく上下する（1回目の100日）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "a1564_safety_steps.png", SRC)

    # 図2：倍率の棒（店→卸、卸→メーカー）×3つの決め方
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    xs = np.arange(2); wd = 0.26
    for i, (k, c) in enumerate(zip(["const", "day1", "weekly"], [LIGHT, BLUE, ORANGE])):
        vals = [res[k]["store_ratio_var_mean"], res[k]["wholesale_ratio_var_mean"]]
        ax.bar(xs + (i - 1) * wd, vals, width=wd, color=c, label=RULES[k])
        for xi, v in zip(xs + (i - 1) * wd, vals):
            ax.text(xi, v + 0.25, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs, ["店10軒→卸の注文", "卸→メーカーの注文"])
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_ylim(0, max(res["weekly"]["wholesale_ratio_var_mean"], res["day1"]["wholesale_ratio_var_mean"]) * 1.2)
    ax.set_ylabel("注文の分散÷店の売れた数の合計の分散（倍）")
    ax.set_title("安全分の決め方ごとの振れの倍率（200回の平均）")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "a1564_ratio_bars.png", SRC)

    # 図3：売れ方の振れ1/4の12通り（卸→メーカー）。比を2つ（÷見込みの1日分、÷決まった数）
    sub = gdf[gdf.cv == 0.25].reset_index(drop=True)
    names = {(7, 7): "7日の振れ・毎週", (28, 7): "28日の振れ・毎週", (7, 1): "7日の振れ・毎日", (28, 28): "28日の振れ・4週ごと"}
    labels = [f"{names[(int(a_), int(b_))]}・z={z_:.0f}" for a_, b_, z_ in zip(sub.sd_window_days, sub.reset_every_days, sub.z)]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ys = np.arange(len(sub))[::-1]
    ax.barh(ys + 0.18, sub.reset_over_day1_wholesale, height=0.36, color=BLUE, label="決め直す÷見込みの1日分（基本）")
    ax.barh(ys - 0.18, sub.reset_over_const_wholesale, height=0.36, color=LIGHT, label="決め直す÷決まった数")
    for y_, v1, v2 in zip(ys, sub.reset_over_day1_wholesale, sub.reset_over_const_wholesale):
        ax.text(v1 + 0.02, y_ + 0.18, f"{v1:.3f}", va="center", fontsize=8)
        ax.text(v2 + 0.02, y_ - 0.18, f"{v2:.3f}", va="center", fontsize=8)
    ax.axvline(1, color=INK, lw=0.9, ls=":")
    ax.set_yticks(ys, labels, fontsize=8.5)
    ax.set_xlim(0, 2.35)
    ax.set_xlabel("卸→メーカーの注文の振れの倍率の比")
    ax.set_title("決め直し方とzの12通り（売れ方の振れ1/4、200回の平均）")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    save(fig, "a1564_grid_ratio.png", SRC)

    with open(RES / "a1564_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "grid_cv025"}, ensure_ascii=False, indent=1))
    print(gdf.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
