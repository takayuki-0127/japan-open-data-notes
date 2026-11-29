"""1375 「3年連続で過去最高」は、伸びの流れがないときとあるときで、20年のうちどれだけ起きるのか？（架空のデータ）

作成者が置いた架空のC店の年の売上。売上＝平均12,000万円＋伸び×年目＋年ごとの振れ（標準偏差600万円の左右対称の山の形の乱数）。
伸びは「年に標準偏差の何倍か」で置く（0・0.05・0.1・0.2・0.3・0.5・1。0.2は年に120万円）。20年分。
「過去最高」＝2年目以降で、それまでのどの年よりも売上が大きい年。
「3年連続で過去最高」と言える年＝その年と前の2年がどれも過去最高だった年（4年目以降。4年連続の4年目も入る）。
くらべ：「3年連続で前年より上」と言える年（その年と前の2年がどれも前年より上）。
伸びがないとき、過去最高になるかどうかは年ごとに関係なく、t年目が過去最高の確率は1/t（式どおり）。
そこから「3年連続」の回数の平均と、20年に1回以上起きる確率を式で計算し、乱数と照らす。
確かめ：伸び7通り × 年数（10・20・40）× 振れ方3通り（基本・前の年の振れを半分引きつぐ・右に長い振れ）の63通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1375
SRC = "架空のC店の年の売上（作成者が置いた伸び・振れからの乱数、seed 1375）"
MU, SD, N = 12_000.0, 600.0, 20
DS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
REPS, GRID_REPS = 100_000, 20_000


def r(x, d=4):
    return round(float(x), d)


def noise(rng, reps, n, kind):
    if kind == "base":
        return rng.normal(0, 1, (reps, n))
    if kind == "carry":  # 前の年の振れを半分引きつぐ（全体の標準偏差は1のまま）
        z = rng.normal(0, 1, (reps, n))
        e = np.empty_like(z)
        e[:, 0] = z[:, 0]
        for t in range(1, n):
            e[:, t] = 0.5 * e[:, t - 1] + np.sqrt(1 - 0.25) * z[:, t]
        return e
    if kind == "skew":  # 右に長い振れ（平均0・標準偏差1にそろえる）
        s = 0.8
        y = np.exp(s * rng.normal(0, 1, (reps, n)))
        m = np.exp(s * s / 2)
        v = (np.exp(s * s) - 1) * np.exp(s * s)
        return (y - m) / np.sqrt(v)
    raise ValueError(kind)


def count(x):
    n = x.shape[1]
    prev_max = np.maximum.accumulate(x, axis=1)[:, :-1]
    rec = np.zeros_like(x, dtype=bool)
    rec[:, 1:] = x[:, 1:] > prev_max
    up = np.zeros_like(x, dtype=bool)
    up[:, 1:] = x[:, 1:] > x[:, :-1]
    three = np.zeros_like(rec)
    three[:, 3:] = rec[:, 3:] & rec[:, 2:-1] & rec[:, 1:-2]
    up3 = np.zeros_like(up)
    up3[:, 3:] = up[:, 3:] & up[:, 2:-1] & up[:, 1:-2]
    return rec, three, up3


def formula(n, start=4):
    """start 年目以降に「3年連続」と言える年が出る確率など（伸びなし）"""
    e_three = sum(1 / ((t - 2) * (t - 1) * t) for t in range(start, n + 1))
    # 連続の長さ（0・1・2）と「もう起きた」の4つの状態で、1回以上起きる確率を計算
    st = np.array([1.0, 0.0, 0.0, 0.0])
    for t in range(2, n + 1):
        p = 1 / t
        nx = np.zeros(4)
        nx[0] = (st[0] + st[1] + st[2]) * (1 - p)
        nx[1] = st[0] * p
        nx[2] = st[1] * p
        nx[3] = st[3] + (st[2] * p if t >= start else 0.0)
        if t < start:
            nx[2] += st[2] * p
        st = nx
    return {"e_three": e_three, "p_any_three": st[3], "p_last_three": 1 / ((n - 2) * (n - 1) * n),
            "e_records": sum(1 / t for t in range(2, n + 1)), "e_up3": (n - 3) / 24}


def summarize(x):
    rec, three, up3 = count(x)
    late = three[:, 10:].any(1) if x.shape[1] > 10 else np.zeros(len(x), dtype=bool)
    return {"records": rec.sum(1).mean(), "three_years": three.sum(1).mean(),
            "p_any_three": three.any(1).mean(), "p_any_three_year11on": late.mean(),
            "p_last_three": three[:, -1].mean(),
            "up3_years": up3.sum(1).mean(), "p_any_up3": up3.any(1).mean(),
            "p_last_up3": up3[:, -1].mean()}, three


def rr(s):
    return {k: (r(v, 6) if k.startswith("p_") else r(v, 4)) for k, v in s.items()}


def main():
    t0 = time.time()
    f20 = formula(N)
    rows, by_year, raw = [], [], []
    samples = []
    for i, d in enumerate(DS):
        rng = np.random.default_rng([SEED, 1, i])
        x = MU + d * SD * np.arange(N) + SD * noise(rng, REPS, N, "base")
        s, three = summarize(x)
        raw.append(s)
        s = {"trend_sd_per_year": d, "trend_man_yen_per_year": r(d * SD, 1), **rr(s)}
        rows.append(s)
        share = three.mean(0)
        for t in range(3, N):
            by_year.append({"trend_sd_per_year": d, "year": t + 1, "p_three_this_year": r(share[t], 5)})
        if d in (0.0, 0.2):
            k = 200
            samples.append(pd.DataFrame({"trend_sd_per_year": d, "rep": np.repeat(np.arange(1, k + 1), N),
                                         "year": np.tile(np.arange(1, N + 1), k),
                                         "sales_man_yen": np.round(x[:k].ravel(), 2)}))
    base = pd.DataFrame(rows)
    base.to_csv(RES / "by_trend.csv", index=False)
    by_year = pd.DataFrame(by_year)
    by_year.to_csv(RES / "by_year.csv", index=False)
    pd.concat(samples).to_csv(DATA / "store_sales_200.csv", index=False)

    # 確かめ：63通り
    grid = []
    gi = 0
    for kind in ["base", "carry", "skew"]:
        for n in [10, 20, 40]:
            fn = formula(n)
            for d in DS:
                gi += 1
                rng = np.random.default_rng([SEED, 2, gi])
                x = MU + d * SD * np.arange(n) + SD * noise(rng, GRID_REPS, n, kind)
                s, _ = summarize(x)
                row = {"noise": kind, "years": n, "trend_sd_per_year": d, **rr(s)}
                if d == 0:
                    row.update({"formula_three_years": r(fn["e_three"]), "formula_p_any_three": r(fn["p_any_three"], 6)})
                grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    b0 = raw[DS.index(0.0)]
    b2 = raw[DS.index(0.2)]
    f20late = formula(N, start=11)
    g0 = grid[grid.trend_sd_per_year == 0]
    early = by_year[(by_year.trend_sd_per_year == 0) & (by_year.year <= 6)].p_three_this_year.sum()
    out = {
        "setting": {"mean_man_yen": MU, "sd_man_yen": SD, "years": N, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED},
        "formula_no_trend_20y": {k: r(v, 6) for k, v in f20.items()},
        "by_trend": rows,
        "no_trend_share_of_three_in_years4to6": r(early / b0["three_years"], 4),
        "formula_no_trend_20y_year11on": {"p_any_three": r(f20late["p_any_three"], 6), "e_three": r(f20late["e_three"], 6)},
        "trend02_vs_none": {"p_any_three_ratio": r(b2["p_any_three"] / b0["p_any_three"], 4),
                            "three_years_ratio": r(b2["three_years"] / b0["three_years"], 4),
                            "p_any_three_year11on_ratio": r(b2["p_any_three_year11on"] / b0["p_any_three_year11on"], 4),
                            "p_last_three_ratio": r(b2["p_last_three"] / b0["p_last_three"], 4)},
        "grid_summary": {
            "no_trend_p_any_three_min": r(g0.p_any_three.min(), 6), "no_trend_p_any_three_max": r(g0.p_any_three.max(), 6),
            "no_trend_base_skew_max_abs_diff_vs_formula": r((g0[g0.noise != "carry"].p_any_three - g0[g0.noise != "carry"].formula_p_any_three).abs().max(), 6),
            "no_trend_carry_p_any_three": g0[g0.noise == "carry"][["years", "p_any_three", "formula_p_any_three"]].to_dict(orient="records"),
            "trend02_p_any_three": grid[grid.trend_sd_per_year == 0.2][["noise", "years", "p_any_three"]].to_dict(orient="records"),
            "p_any_three_min": r(grid.p_any_three.min(), 6), "p_any_three_max": r(grid.p_any_three.max(), 6),
            "cells_up3_more_than_three": int((grid.p_any_up3 > grid.p_any_three).sum()), "cells": int(len(grid)),
        },
    }
    with open(RES / "a1375_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：伸びごとの「20年に1回以上」
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    xs = np.arange(len(DS))
    w = 0.38
    ax.bar(xs - w / 2, base.p_any_three * 100, w, color=BLUE, label="3年連続で過去最高")
    ax.bar(xs + w / 2, base.p_any_up3 * 100, w, color=LIGHT, label="3年連続で前年より上（くらべ）")
    for i, row in base.iterrows():
        ax.text(i - w / 2, row.p_any_three * 100 + 1, f"{row.p_any_three * 100:.3f}", ha="center", va="bottom", fontsize=6.8, color=BLUE)
        ax.text(i + w / 2, row.p_any_up3 * 100 + 1, f"{row.p_any_up3 * 100:.3f}", ha="center", va="bottom", fontsize=6.8, color=GRAY)
    ax.set_xticks(xs, [f"{d:g}" for d in DS])
    ax.set_xlabel("伸び（年に標準偏差の何倍か。0.2は年に120万円）")
    ax.set_ylabel("20年に1回以上起きる割合（%）")
    ax.set_ylim(0, 112)
    ax.set_title("伸びがないと「3年連続で過去最高」は1割に届かなかった")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1375_by_trend.png", SRC + "。20年、各10万回")

    # 図2：何年目に「3年連続」と言えたか
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for d, c, m in [(0.0, BLUE, "o"), (0.2, ORANGE, "s"), (0.5, GREEN, "^")]:
        sub = by_year[by_year.trend_sd_per_year == d]
        ax.plot(sub.year, sub.p_three_this_year * 100, color=c, marker=m, ms=4, lw=1, label=f"伸び{d:g}")
    ax.set_xticks(range(4, N + 1, 2))
    ax.set_ylim(0, None)
    ax.set_xlabel("年目")
    ax.set_ylabel("その年に「3年連続」と言える割合（%）")
    ax.set_title("伸びがないと、3年連続はほとんど初めの数年に出た")
    ax.legend(frameon=False, fontsize=9, title="年に標準偏差の何倍か", title_fontsize=8.5)
    save(fig, "a1375_by_year.png", SRC + "。20年、各10万回")

    # 図3：63通り
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.7), sharey=True)
    names = {"base": "基本の振れ", "carry": "前の年の振れを半分引きつぐ", "skew": "右に長い振れ"}
    for ax, kind in zip(axes, ["base", "carry", "skew"]):
        for n, c, m in [(10, GREEN, "o"), (20, BLUE, "s"), (40, ORANGE, "^")]:
            sub = grid[(grid.noise == kind) & (grid.years == n)]
            ax.plot(range(len(DS)), sub.p_any_three * 100, color=c, marker=m, ms=4, lw=1, label=f"{n}年")
        ax.set_xticks(range(len(DS)), [f"{d:g}" for d in DS], fontsize=8)
        ax.set_title(names[kind], fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_xlabel("伸び（年に標準偏差の何倍か）", fontsize=9)
    axes[0].set_ylabel("1回以上起きる割合（%）")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("年数・振れ方を変えても、伸びが大きいほど「3年連続」は起きやすかった", fontsize=12, y=1.04)
    save(fig, "a1375_grid.png", SRC + "。63通り、各2万回", y=-0.03)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
