"""1368 毎年少しずつ伸びる流れがあると、20年の「過去最高」の回数は伸びのない場合の何倍になるのか？（架空のデータ）

作成者が置いた架空の店の年の売上。1年目の水準 5,000万円、年ごとの振れ（標準偏差）250万円、毎年の伸び c 万円。
t 年目の売上＝5,000＋c×(t−1)＋250×（振れの乱数）。「過去最高」＝それまでのどの年よりも高い年（1年目も数える）。
伸びのないとき、20年の回数の平均は 1＋1/2＋…＋1/20（式どおり）。
伸びのあるときも、t 年目が過去最高になる確率を、振れの正規分布の式で数値積分して出し、乱数と照らす。
伸び÷振れの比 k を 0〜2 に動かす。確かめ：振れの形（正規・右に長い・ときどき大きく振れる）×
前の年との結びつき（0・0.5）×年数（10・20・40年）の18通りで、k＝0.1・0.3・1 の回数÷伸びのないときの回数。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1368
SRC = "架空の店の年の売上（作成者が置いた伸びと振れからの乱数、seed 1368）"
LEVEL, SD = 5000.0, 250.0
YEARS = 20
N_RUN = 100_000
KS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
N_GRID = 20_000
GRID_KS = [0.1, 0.3, 1.0]
SHAPES = {"normal": "正規", "skew": "右に長い", "spiky": "ときどき大きく振れる"}


def r(x, d=4):
    return round(float(x), d)


def noise(rng, shape, size):
    z = rng.standard_normal(size)
    if shape == "normal":
        return z
    if shape == "skew":  # 対数をとると正規（形の強さ0.5）を、平均0・標準偏差1にそろえる
        s = 0.5
        return (np.exp(s * z) - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
    if shape == "spiky":  # 1割の年は振れが3倍。標準偏差1にそろえる
        big = rng.random(size) < 0.1
        return np.where(big, 3 * z, z) / np.sqrt(0.9 + 0.9)
    raise ValueError(shape)


def ar(e, rho):
    """前の年との結びつき rho。1年目から振れの大きさは同じ（標準偏差1）"""
    if rho == 0:
        return e
    out = np.empty_like(e)
    out[:, 0] = e[:, 0]
    for t in range(1, e.shape[1]):
        out[:, t] = rho * out[:, t - 1] + np.sqrt(1 - rho * rho) * e[:, t]
    return out


def records(x):
    prev = np.maximum.accumulate(x, axis=1)
    rec = np.ones_like(x, dtype=bool)
    rec[:, 1:] = x[:, 1:] > prev[:, :-1]
    return rec


def formula_prob(k, n):
    """t 年目が過去最高になる確率＝∫φ(z)Π_{s<t}Φ(z＋k(t−s))dz（振れが正規・年どうし結びつきなし）"""
    z = np.linspace(-9, 9, 6001)
    dz = z[1] - z[0]
    phi = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    out = []
    for t in range(1, n + 1):
        prod = np.ones_like(z)
        for gap in range(1, t):
            prod *= ndtr(z + k * gap)
        out.append(float((phi * prod).sum() * dz))
    return np.array(out)


def main():
    t0 = time.time()
    out = {"setting": {"level_man_yen": LEVEL, "sd_man_yen": SD, "years": YEARS, "runs": N_RUN, "ratios_k": KS}}
    harmonic = sum(1 / t for t in range(1, YEARS + 1))
    out["harmonic_20"] = r(harmonic, 2)

    # 基本：振れは正規、年どうし結びつきなし
    rows, prob_rows = [], []
    rng = np.random.default_rng([SEED, 1])
    z = rng.standard_normal((N_RUN, YEARS))  # どの k にも同じ振れを使う
    years = np.arange(YEARS)
    base_count = None
    for k in KS:
        x = LEVEL + k * SD * years + SD * z
        rec = records(x)
        cnt = rec.sum(axis=1)
        fp = formula_prob(k, YEARS)
        if k == 0:
            base_count = cnt.mean()
            base_formula = fp.sum()
        rows.append({"k": k, "trend_man_yen": r(k * SD, 1),
                     "count_mean": r(cnt.mean(), 2), "count_formula": r(fp.sum(), 2),
                     "ratio_vs_flat": r(cnt.mean() / base_count, 2), "ratio_formula": r(fp.sum() / base_formula, 2),
                     "count_median": r(np.median(cnt), 1),
                     "count_6plus_pct": r((cnt >= 6).mean() * 100, 2),
                     "count_10plus_pct": r((cnt >= 10).mean() * 100, 2),
                     "years11_20_mean": r(rec[:, 10:].sum(axis=1).mean(), 2),
                     "p_year20_pct": r(rec[:, -1].mean() * 100, 2), "p_year20_formula_pct": r(fp[-1] * 100, 2)})
        for t in range(YEARS):
            prob_rows.append({"k": k, "year": t + 1, "p_sim_pct": r(rec[:, t].mean() * 100, 2),
                              "p_formula_pct": r(fp[t] * 100, 2)})
    main_df = pd.DataFrame(rows)
    main_df.to_csv(RES / "by_ratio.csv", index=False)
    prob_df = pd.DataFrame(prob_rows)
    prob_df.to_csv(RES / "prob_by_year.csv", index=False)
    out["by_ratio"] = rows
    out["max_abs_gap_count_sim_vs_formula"] = r((main_df.count_mean - main_df.count_formula).abs().max(), 2)
    out["max_abs_gap_prob_pct_sim_vs_formula"] = r((prob_df.p_sim_pct - prob_df.p_formula_pct).abs().max(), 2)

    # 比が同じなら回数は同じ：同じ乱数で、振れと伸びをどちらも半分・2倍にする（作りどおり）
    sc = []
    for mult in [0.5, 1.0, 2.0]:
        x = LEVEL + 0.1 * SD * mult * years + SD * mult * z
        cnt = records(x).sum(axis=1)
        sc.append({"sd_man_yen": SD * mult, "trend_man_yen": r(0.1 * SD * mult, 2), "count_mean": r(cnt.mean(), 2)})
    # 伸びだけ同じ25万円で、振れを変える
    for sd in [125.0, 500.0]:
        x = LEVEL + 25.0 * years + sd * z
        cnt = records(x).sum(axis=1)
        sc.append({"sd_man_yen": sd, "trend_man_yen": 25.0, "count_mean": r(cnt.mean(), 2)})
    pd.DataFrame(sc).to_csv(RES / "same_ratio_scale.csv", index=False)
    out["same_ratio_scale"] = sc

    # 回数の分布（k=0 と 0.1）
    dist = []
    for k in [0.0, 0.1, 0.3]:
        cnt = records(LEVEL + k * SD * years + SD * z).sum(axis=1)
        vc = np.bincount(cnt, minlength=YEARS + 1)
        for c in range(1, YEARS + 1):
            dist.append({"k": k, "count": c, "share_pct": r(vc[c] / N_RUN * 100, 3)})
    dist_df = pd.DataFrame(dist)
    dist_df.to_csv(RES / "count_distribution.csv", index=False)
    cnt0 = records(LEVEL + SD * z).sum(axis=1)
    cnt1 = records(LEVEL + 0.1 * SD * years + SD * z).sum(axis=1)
    out["flat_4plus_pct"] = r((cnt0 >= 4).mean() * 100, 2)
    out["k01_le3_pct"] = r((cnt1 <= 3).mean() * 100, 2)

    # 確かめ：形×結びつき×年数
    grid = []
    rng_g = np.random.default_rng([SEED, 2])
    for shape in SHAPES:
        for rho in [0.0, 0.5]:
            for n in [10, 20, 40]:
                e = ar(noise(rng_g, shape, (N_GRID, n)), rho)
                yrs = np.arange(n)
                c0 = records(LEVEL + SD * e).sum(axis=1).mean()
                row = {"shape": shape, "rho": rho, "years": n, "count_flat": r(c0, 2),
                       "harmonic": r(sum(1 / t for t in range(1, n + 1)), 2)}
                for k in GRID_KS:
                    ck = records(LEVEL + k * SD * yrs + SD * e).sum(axis=1).mean()
                    row[f"count_k{k}"] = r(ck, 2)
                    row[f"ratio_k{k}"] = r(ck / c0, 2)
                grid.append(row)
    grid_df = pd.DataFrame(grid)
    grid_df.to_csv(RES / "grid.csv", index=False)
    g20 = grid_df[grid_df.years == 20]
    gs = {}
    for k in GRID_KS:
        col = f"ratio_k{k}"
        gs[f"k{k}_all18"] = [r(grid_df[col].min(), 2), r(grid_df[col].max(), 2)]
        gs[f"k{k}_20years6"] = [r(g20[col].min(), 2), r(g20[col].max(), 2)]
        for n in [10, 20, 40]:
            gn = grid_df[grid_df.years == n]
            gs[f"k{k}_{n}years"] = [r(gn[col].min(), 2), r(gn[col].max(), 2)]
    gs["flat_count_20years"] = [r(g20.count_flat.min(), 2), r(g20.count_flat.max(), 2)]
    gs["flat_count_20years_rho0"] = [r(g20[g20.rho == 0].count_flat.min(), 2), r(g20[g20.rho == 0].count_flat.max(), 2)]
    out["grid_summary"] = gs

    # データ：1回分の20年（k=0, 0.1, 0.3）
    one = []
    for k in [0.0, 0.1, 0.3]:
        x = LEVEL + k * SD * years + SD * z[0]
        rec = records(x[None, :])[0]
        for t in range(YEARS):
            one.append({"k": k, "year": t + 1, "sales_man_yen": r(x[t], 1), "record": int(rec[t])})
    pd.DataFrame(one).to_csv(DATA / "one_run_20years.csv", index=False)

    # 図1：伸び÷振れの比と、20年の回数
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    lab = [f"{k:g}" for k in KS]
    xs = np.arange(len(KS))
    ax.bar(xs, main_df.count_mean, color=[GRAY] + [BLUE] * (len(KS) - 1), width=0.62, label="乱数（10万回の平均）")
    ax.plot(xs, main_df.count_formula, "o", color=ORANGE, ms=6, label="式（数値積分）")
    for i, v in enumerate(main_df.count_mean):
        ax.text(i, v + 0.25, f"{v:g}回\n{main_df.ratio_vs_flat[i]:g}倍", ha="center", fontsize=8, color=INK)
    ax.set_xticks(xs, lab)
    ax.set_xlabel("毎年の伸び÷年ごとの振れ（標準偏差）")
    ax.set_ylabel("20年の「過去最高」の回数（平均）")
    ax.set_ylim(0, YEARS + 1.5)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("20年の過去最高の回数は、伸びが振れの0.1倍で1.45倍、1倍で4.12倍になった")
    save(fig, "a1368_count_by_ratio.png", SRC + "。1年目も過去最高に数える。0は伸びなし（式 1＋1/2＋…＋1/20）")

    # 図2：何年目に過去最高になるか
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for k, c in zip([0.0, 0.1, 0.3, 1.0], [GRAY, LIGHT, BLUE, ORANGE]):
        d = prob_df[prob_df.k == k]
        ax.plot(d.year, d.p_sim_pct, "o-", color=c, ms=3.5, label=f"伸び÷振れ {k:g}")
    ax.set_xlabel("年目")
    ax.set_ylabel("その年が過去最高になる確率（%）")
    ax.set_ylim(0, 105)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("伸びがないと過去最高は年を追って出にくくなり、伸びがあると下げ止まった")
    save(fig, "a1368_prob_by_year.png", SRC + "。10万回の乱数。伸びなしの線は 1/t（式どおり）")

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for j, k in enumerate(GRID_KS):
        for i, n in enumerate([10, 20, 40]):
            lo, hi = gs[f"k{k}_{n}years"]
            xx = j * 4 + i
            ax.bar(xx, hi, color=[LIGHT, BLUE, ORANGE][i], width=0.8, label=f"{n}年" if j == 0 else None)
            ax.plot([xx - 0.35, xx + 0.35], [lo, lo], color=INK, lw=1.5)
            ax.text(xx, hi + 0.08, f"{lo:g}〜\n{hi:g}", ha="center", fontsize=7.5)
    ax.set_xticks([1, 5, 9], [f"伸び÷振れ {k:g}" for k in GRID_KS])
    ax.set_ylabel("過去最高の回数÷伸びのないときの回数（倍）")
    ax.set_ylim(0, max(grid_df[[f"ratio_k{k}" for k in GRID_KS]].max()) + 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("何倍になるかは、比のほか年数で大きく動いた（棒は最大、黒線は最小）")
    save(fig, "a1368_grid.png", SRC + "。振れの形3通り×前の年との結びつき2通り、各2万回")

    json.dump(out, open(RES / "a1368_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
