"""1568 同じ記録の注文の振れの倍率を、1日の数で数えるか1週間の合計で数えるかで、倍率はどれだけ違って見えるのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま（orderwave.py）。seed 1568
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from orderwave import sales, run_chain

SEED = 1568
RUNS, DAYS, WARM = 200, 365, 60
MU = 20.0
UNITS = [1, 7, 14, 28]
WINDOWS = [3, 5, 7, 14, 28]
DOW = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 1.25, 1.25])   # 曜日の波（週の平均は1.0）。確かめだけに使う
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1568）"


def r(v, k=3):
    return round(float(v), k)


def world(seed, W=7, dow=False):
    rng = np.random.default_rng(seed)
    mu = np.full(DAYS, MU)
    if dow:
        mu = mu * DOW[np.arange(DAYS) % 7]
    D = sales(rng, RUNS, mu)
    so, uo = run_chain(D, n_upper=1, W=W)
    return {"sales": D.sum(2), "wholesaler": so.sum(2), "maker": uo[0]}


def blocks(x, u):
    """温まる期間のあとの日を、頭から u 日ずつの合計にする（端の半端は捨てる）"""
    y = x[:, WARM:]
    n = y.shape[1] // u
    return y[:, :n * u].reshape(y.shape[0], n, u).sum(2)


def ratios(wd, key, u):
    """1回（1年）ごとの倍率（分散の比）と、200回をまとめた倍率（各回の平均からの2乗の和どうしの比）"""
    a, b = blocks(wd[key], u), blocks(wd["sales"], u)
    per = a.var(1) / b.var(1)
    pooled = ((a - a.mean(1, keepdims=True)) ** 2).sum() / ((b - b.mean(1, keepdims=True)) ** 2).sum()
    return per, float(pooled), a.shape[1]


def formula(u, n_tiers, W=7, lead=2):
    """曜日の波なし・負の注文も許すとき、u 日の合計で数えた倍率（式どおり）。
    1段ごとに注文＝受けた量＋k×（受けた量−W日前の受けた量）、k＝(届く日数+2)/W"""
    k = (lead + 2) / W
    h = np.array([1.0])
    for _ in range(n_tiers):
        g = np.zeros(len(h) + W)
        g[:len(h)] += (1 + k) * h
        g[W:W + len(h)] -= k * h
        h = g
    c = np.convolve(h, np.ones(u))
    return float((c ** 2).sum() / u)


def main():
    t0 = time.time()
    base = world(SEED)
    rows = []
    for key, n in [("wholesaler", 1), ("maker", 2)]:
        for u in UNITS:
            per, pooled, nb = ratios(base, key, u)
            rows.append({"tier": key, "unit_days": u, "blocks_per_year": nb, "pooled_ratio": r(pooled),
                         "per_year_mean": r(per.mean()), "per_year_p10": r(np.percentile(per, 10)),
                         "per_year_p90": r(np.percentile(per, 90)), "formula_ratio": r(formula(u, n)),
                         "sd_ratio_pooled": r(np.sqrt(pooled))})
    units_df = pd.DataFrame(rows)
    units_df.to_csv(RES / "by_unit.csv", index=False)

    # 同じ年の1日と1週の倍率の食い違い（基本の置き方）
    gap = {}
    for key in ["wholesaler", "maker"]:
        d, _, _ = ratios(base, key, 1)
        w, _, _ = ratios(base, key, 7)
        rel = (w / d - 1) * 100
        gap[key] = {"weekly_over_daily_pct_mean": r(rel.mean(), 2), "p10": r(np.percentile(rel, 10), 2),
                    "p90": r(np.percentile(rel, 90), 2), "share_off_by_20pct_or_more": r((np.abs(rel) >= 20).mean() * 100, 2),
                    "weekly_below_daily_share_pct": r((w < d).mean() * 100, 2)}

    # 確かめ：見込みの日数（3・5・7・14・28日）×曜日の波（なし・あり）
    rob = []
    i = 0
    for dow in [False, True]:
        for W in WINDOWS:
            i += 1
            wd = base if (W == 7 and not dow) else world(SEED + 100 + i, W, dow)
            for key, n in [("wholesaler", 1), ("maker", 2)]:
                row = {"dow_wave": int(dow), "forecast_days": W, "tier": key}
                for u in [1, 7, 28]:
                    per, pooled, _ = ratios(wd, key, u)
                    row[f"pooled_{u}d"] = r(pooled)
                    row[f"formula_{u}d"] = r(formula(u, n, W)) if not dow else None
                row["weekly_over_daily"] = r(row["pooled_7d"] / row["pooled_1d"])
                row["zero_order_days_pct"] = r((wd[key][:, WARM:] == 0).mean() * 100, 2)
                rob.append(row)
    rob_df = pd.DataFrame(rob)
    rob_df.to_csv(RES / "robust.csv", index=False)

    def u_(key, u, col):
        return units_df[(units_df.tier == key) & (units_df.unit_days == u)][col].iloc[0]

    main_res = {"runs": RUNS, "days_counted": DAYS - WARM, "gap_base": gap,
                "dow_multipliers": DOW.tolist(),
                "robust_weekly_over_daily_range": [r(rob_df.weekly_over_daily.min()), r(rob_df.weekly_over_daily.max())],
                "robust_weekly_over_daily_range_no_dow": [r(rob_df[rob_df.dow_wave == 0].weekly_over_daily.min()), r(rob_df[rob_df.dow_wave == 0].weekly_over_daily.max())],
                "robust_weekly_over_daily_range_dow": [r(rob_df[rob_df.dow_wave == 1].weekly_over_daily.min()), r(rob_df[rob_df.dow_wave == 1].weekly_over_daily.max())],
                "sales_daily_sd_base": r(blocks(base["sales"], 1).std())}

    # データ：基本の置き方の1回目
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_total": base["sales"][0].round(2),
                  "wholesaler_received": base["wholesaler"][0].round(2), "maker_received": base["maker"][0].round(2)}
                 ).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：数える刻みごとの倍率（基本の置き方、200回をまとめた値）
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3))
    labels = ["1日", "1週間", "2週間", "4週間"]
    for ax, key, col, title in [(axes[0], "wholesaler", BLUE, "卸が受けた注文（店10軒の注文）"), (axes[1], "maker", ORANGE, "メーカーが受けた注文（卸の注文）")]:
        s = units_df[units_df.tier == key]
        xs = np.arange(len(UNITS))
        ax.bar(xs, s.pooled_ratio.values, color=col, width=0.6, label="200回をまとめた倍率")
        ax.plot(xs, s.formula_ratio.values, "o", color=INK, label="式どおりの値")
        for xi, v in zip(xs, s.pooled_ratio.values):
            ax.text(xi, v * 1.03 + 0.05, f"{v:.3f}倍", ha="center", fontsize=9)
        ax.set_xticks(xs, labels)
        ax.set_xlabel("何日の合計で数えるか")
        ax.set_ylim(0, s.pooled_ratio.max() * 1.2)
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("注文の分散÷売れた数の分散")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("1日と1週間では同じ倍率、2週間・4週間の合計では小さく見える（基本の置き方）", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1568_units_base.png", SRC)

    # 図2：1年ごとの倍率の散らばり（卸が受けた注文、1日と1週間）
    d, _, _ = ratios(base, "wholesaler", 1)
    w, _, _ = ratios(base, "wholesaler", 7)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bins = np.arange(1.9, 3.8, 0.05)
    ax.hist(w, bins=bins, color=ORANGE, alpha=0.75, label=f"1週間の合計（1年43週）　10〜90%：{np.percentile(w, 10):.3f}〜{np.percentile(w, 90):.3f}倍")
    ax.hist(d, bins=bins, color=BLUE, alpha=0.85, label=f"1日の数（1年305日）　10〜90%：{np.percentile(d, 10):.3f}〜{np.percentile(d, 90):.3f}倍")
    ax.set_xlabel("1年の記録から数えた倍率（卸が受けた注文の分散÷売れた数の分散）")
    ax.set_ylabel("回数（200回のうち）")
    ax.set_title("同じ記録でも、1週間の合計で数えた倍率は1年ごとの散らばりが広い（200回）")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(loc="upper left", frameon=False, fontsize=8.8)
    save(fig, "a1568_year_spread.png", SRC)

    # 図3：確かめ（卸が受けた注文、1日と1週間）
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), sharey=True)
    for ax, dow, title in [(axes[0], 0, "曜日の波なし（共通の場）"), (axes[1], 1, "曜日の波あり（5日0.9倍・2日1.25倍）")]:
        s = rob_df[(rob_df.tier == "wholesaler") & (rob_df.dow_wave == dow)]
        xs = np.arange(len(WINDOWS))
        ax.bar(xs - 0.2, s.pooled_1d.values, 0.4, color=BLUE, label="1日の数で数えた倍率")
        ax.bar(xs + 0.2, s.pooled_7d.values, 0.4, color=ORANGE, label="1週間の合計で数えた倍率")
        for xi, a, b in zip(xs, s.pooled_1d.values, s.pooled_7d.values):
            ax.text(xi - 0.2, a + 0.12, f"{a:.3f}", ha="center", fontsize=6.6)
            ax.text(xi + 0.2, b + 0.12, f"{b:.3f}", ha="center", fontsize=6.6)
        ax.set_xticks(xs, [f"{w_}日" for w_ in WINDOWS])
        ax.set_xlabel("見込みに使う直近の日数（基本は7日）")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("卸が受けた注文の分散÷売れた数の分散")
    axes[0].set_ylim(0, rob_df[rob_df.tier == "wholesaler"][["pooled_1d", "pooled_7d"]].max().max() * 1.15)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("1日と1週間の倍率が食い違うのは、見込みの日数が7の倍数でないときと、曜日の波があるとき", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1568_settings.png", SRC)

    with open(RES / "a1568_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(units_df.to_string())
    print(rob_df.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
