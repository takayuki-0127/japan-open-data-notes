"""1369 力が同じなら、ばらつきの大きさは記録の回数を変えないのか、年を追ってばらつきが広がると記録はどれだけ増えるのか？（架空のデータ）

作成者が置いた架空の年1回の催しの来場者数。平均は毎年2万人で変えない（伸びの流れなし）。
A：年ごとの振れ（標準偏差）を500・1,000・2,000・4,000人、振れの形を4通り（正規・右に長い・ときどき大きく振れる・一様）にして、
   20年の「過去最高」（1年目も数える）の回数を数える。毎年同じ分布なら、形と大きさによらず 1＋1/2＋…＋1/20（式どおり）。
B：振れが年を追って広がる。t 年目の振れ＝1,000人×(1＋a×(t−1))（a＝−0.02〜0.5）と、毎年 g% ずつ広がる形（g＝2・5・10%）。
   「過去最高」と「過去最低」の両方を数える。式：t 年目が過去最高になる確率＝∫φ(z)Π_{s<t}Φ(z×振れ_t/振れ_s)dz を数値積分。
確かめ：振れの形（正規・右に長い・ときどき大きく振れる）×年数（10・20・40年）で、a＝0.05・0.1・0.2 の回数÷広がらないときの回数。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1369
SRC = "架空の催しの来場者数（作成者が置いた平均と振れからの乱数、seed 1369）"
MEAN, SD1 = 20000.0, 1000.0
YEARS = 20
N_RUN = 100_000
N_GRID = 20_000
SHAPES = {"normal": "正規", "skew": "右に長い", "spiky": "ときどき大きく振れる", "uniform": "一様"}
A_LIST = [-0.02, 0.0, 0.025, 0.05, 0.1, 0.2, 0.5]
G_LIST = [0.02, 0.05, 0.10]


def r(x, d=2):
    return round(float(x), d)


def noise(rng, shape, size):
    if shape == "uniform":
        return (rng.random(size) - 0.5) * np.sqrt(12)
    z = rng.standard_normal(size)
    if shape == "normal":
        return z
    if shape == "skew":
        s = 0.5
        return (np.exp(s * z) - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
    if shape == "spiky":
        big = rng.random(size) < 0.1
        return np.where(big, 3 * z, z) / np.sqrt(1.8)
    raise ValueError(shape)


def highs(x):
    prev = np.maximum.accumulate(x, axis=1)
    rec = np.ones_like(x, dtype=bool)
    rec[:, 1:] = x[:, 1:] > prev[:, :-1]
    return rec


def lows(x):
    return highs(-x)


def formula_prob(sds):
    z = np.linspace(-9, 9, 6001)
    dz = z[1] - z[0]
    phi = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    out = []
    for t in range(len(sds)):
        prod = np.ones_like(z)
        for s in range(t):
            prod *= ndtr(z * sds[t] / sds[s])
        out.append(float((phi * prod).sum() * dz))
    return np.array(out)


def sd_path(kind, v, n):
    t = np.arange(n)
    if kind == "linear":
        return SD1 * (1 + v * t)
    return SD1 * (1 + v) ** t


def main():
    t0 = time.time()
    H = sum(1 / t for t in range(1, YEARS + 1))
    out = {"setting": {"mean": MEAN, "sd_year1": SD1, "years": YEARS, "runs": N_RUN}, "harmonic_20": r(H)}

    # A：毎年同じ分布。振れの大きさと形
    rng = np.random.default_rng([SEED, 1])
    rows_a = []
    for shape in SHAPES:
        for sd in [500.0, 1000.0, 2000.0, 4000.0]:
            x = MEAN + sd * noise(rng, shape, (N_RUN, YEARS))
            h = highs(x).sum(axis=1)
            lo = lows(x).sum(axis=1)
            rows_a.append({"shape": shape, "sd": sd, "highs_mean": r(h.mean()), "lows_mean": r(lo.mean()),
                           "formula": r(H), "highs_6plus_pct": r((h >= 6).mean() * 100)})
    a_df = pd.DataFrame(rows_a)
    a_df.to_csv(RES / "same_spread.csv", index=False)
    out["same_spread_highs_range"] = [r(a_df.highs_mean.min()), r(a_df.highs_mean.max())]
    out["same_spread_lows_range"] = [r(a_df.lows_mean.min()), r(a_df.lows_mean.max())]
    # 同じ乱数で振れだけ4倍にしても、どの年が過去最高かは変わらない（作りどおり）
    z = rng.standard_normal((N_RUN, YEARS))
    same = [int((highs(MEAN + 500 * z) == highs(MEAN + 4000 * z)).all())]
    out["same_draws_sd500_vs_4000_identical"] = bool(same[0])

    # B：振れが広がる
    rng_b = np.random.default_rng([SEED, 2])
    zb = rng_b.standard_normal((N_RUN, YEARS))
    rows_b, prob_rows = [], []
    base_h = None
    for kind, vals in [("linear", A_LIST), ("growth", G_LIST)]:
        for v in vals:
            sds = sd_path(kind, v, YEARS)
            x = MEAN + sds * zb
            hr, lr = highs(x), lows(x)
            h, lo = hr.sum(axis=1), lr.sum(axis=1)
            fp = formula_prob(sds)
            if kind == "linear" and v == 0.0:
                base_h = h.mean()
            rows_b.append({"kind": kind, "value": v, "sd_year20": r(sds[-1], 0), "sd20_div_sd1": r(sds[-1] / sds[0]),
                           "highs_mean": r(h.mean()), "highs_formula": r(fp.sum()), "lows_mean": r(lo.mean()),
                           "ratio_highs": r(h.mean() / H), "ratio_formula": r(fp.sum() / H),
                           "highs_or_lows_mean": r((hr | lr)[:, 1:].sum(axis=1).mean()),
                           "highs_6plus_pct": r((h >= 6).mean() * 100),
                           "mean_last5_minus_first5": r(x[:, 15:].mean() - x[:, :5].mean(), 1),
                           "p_year20_pct": r(hr[:, -1].mean() * 100), "p_year20_formula_pct": r(fp[-1] * 100)})
            if (kind == "linear" and v in (0.0, 0.05, 0.2, 0.5)):
                for t in range(YEARS):
                    prob_rows.append({"kind": kind, "value": v, "year": t + 1, "p_sim_pct": r(hr[:, t].mean() * 100),
                                      "p_formula_pct": r(fp[t] * 100)})
    b_df = pd.DataFrame(rows_b)
    b_df.to_csv(RES / "widening.csv", index=False)
    p_df = pd.DataFrame(prob_rows)
    p_df.to_csv(RES / "prob_by_year.csv", index=False)
    out["widening"] = rows_b
    out["max_abs_gap_highs_sim_vs_formula"] = r((b_df.highs_mean - b_df.highs_formula).abs().max())
    out["max_abs_gap_highs_vs_lows"] = r((b_df.highs_mean - b_df.lows_mean).abs().max())

    # 確かめ：形×年数
    grid = []
    rng_g = np.random.default_rng([SEED, 3])
    for shape in ["normal", "skew", "spiky"]:
        for n in [10, 20, 40]:
            e = noise(rng_g, shape, (N_GRID, n))
            x0 = MEAN + SD1 * e
            row = {"shape": shape, "years": n, "highs_flat": r(highs(x0).sum(axis=1).mean()),
                   "lows_flat": r(lows(x0).sum(axis=1).mean()), "harmonic": r(sum(1 / t for t in range(1, n + 1)))}
            for a in [0.05, 0.1, 0.2]:
                x = MEAN + sd_path("linear", a, n) * e
                hh = highs(x).sum(axis=1).mean()
                ll = lows(x).sum(axis=1).mean()
                row[f"highs_a{a}"] = r(hh)
                row[f"lows_a{a}"] = r(ll)
                row[f"ratio_highs_a{a}"] = r(hh / row["highs_flat"])
                row[f"ratio_lows_a{a}"] = r(ll / row["lows_flat"])
            grid.append(row)
    g_df = pd.DataFrame(grid)
    g_df.to_csv(RES / "grid.csv", index=False)
    gs = {}
    for a in [0.05, 0.1, 0.2]:
        for n in [10, 20, 40]:
            gn = g_df[g_df.years == n]
            gs[f"a{a}_{n}years_highs"] = [r(gn[f"ratio_highs_a{a}"].min()), r(gn[f"ratio_highs_a{a}"].max())]
        gs[f"a{a}_all_highs"] = [r(g_df[f"ratio_highs_a{a}"].min()), r(g_df[f"ratio_highs_a{a}"].max())]
        gs[f"a{a}_all_lows"] = [r(g_df[f"ratio_lows_a{a}"].min()), r(g_df[f"ratio_lows_a{a}"].max())]
        sk = g_df[(g_df["shape"] == "skew") & (g_df.years == 20)].iloc[0]
        gs[f"a{a}_skew20_highs_lows"] = [r(sk[f"highs_a{a}"]), r(sk[f"lows_a{a}"])]
    out["grid_summary"] = gs

    # データ：1回分（広がらない・a=0.1）
    one = []
    for a in [0.0, 0.1]:
        sds = sd_path("linear", a, YEARS)
        x = MEAN + sds * zb[0]
        hr = highs(x[None])[0]
        lr = lows(x[None])[0]
        for t in range(YEARS):
            one.append({"a": a, "year": t + 1, "sd": r(sds[t], 0), "visitors": r(x[t], 0),
                        "high_record": int(hr[t]), "low_record": int(lr[t])})
    pd.DataFrame(one).to_csv(DATA / "one_run_20years.csv", index=False)

    # 図1：A
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cols = [LIGHT, BLUE, ORANGE, GREEN]
    for i, shape in enumerate(SHAPES):
        d = a_df[a_df["shape"] == shape]
        xs = np.arange(4) * 5 + i
        ax.bar(xs, d.highs_mean, color=cols[i], width=0.85, label=SHAPES[shape])
    ax.axhline(H, color=INK, lw=1, ls="--")
    ax.text(19.3, H + 0.12, f"式 1＋1/2＋…＋1/20＝{r(H):g}回", ha="right", fontsize=8.5)
    ax.set_xticks(np.arange(4) * 5 + 1.5, ["振れ500人", "1,000人", "2,000人", "4,000人"])
    ax.set_ylabel("20年の「過去最高」の回数（平均）")
    ax.set_ylim(0, 5)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper left")
    ax.set_title("毎年同じ分布なら、振れの大きさと形を変えても回数は3.6回前後だった")
    save(fig, "a1369_same_spread.png", SRC + f"。各10万回。振れの形4通り×大きさ4通り（{a_df.highs_mean.min():g}〜{a_df.highs_mean.max():g}回）")

    # 図2：B
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    d = b_df[b_df.kind == "linear"].reset_index(drop=True)
    xs = np.arange(len(d))
    ax.bar(xs - 0.2, d.highs_mean, width=0.4, color=BLUE, label="過去最高")
    ax.bar(xs + 0.2, d.lows_mean, width=0.4, color=ORANGE, label="過去最低")
    ax.plot(xs - 0.2, d.highs_formula, "o", color=INK, ms=4, label="過去最高の式（数値積分）")
    for i in range(len(d)):
        ax.text(i, max(d.highs_mean[i], d.lows_mean[i]) + 0.15, f"{d.highs_mean[i]:g}\n{d.lows_mean[i]:g}", ha="center", fontsize=7.5)
    ax.set_xticks(xs, [f"{v:g}\n（{d.sd20_div_sd1[i]:g}倍）" for i, v in enumerate(d.value)], fontsize=8.5)
    ax.set_xlabel("振れが1年ごとに広がる分 a（1年目の振れに対して。括弧は20年目の振れ÷1年目の振れ）")
    ax.set_ylabel("20年の回数（平均）")
    ax.set_ylim(0, max(d.highs_mean.max(), d.lows_mean.max()) + 1.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("平均は同じでも、振れが広がると過去最高も過去最低も増えた")
    save(fig, "a1369_widening.png", SRC + "。各10万回。平均は毎年2万人で変えない。数字は上が過去最高、下が過去最低", y=-0.06)

    # 図3：年ごとの確率
    p20 = [p_df[(p_df.value == v) & (p_df.year == YEARS)].p_sim_pct.iloc[0] for v in (0.0, 0.5)]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for v, c in zip([0.0, 0.05, 0.2, 0.5], [GRAY, LIGHT, BLUE, ORANGE]):
        dd = p_df[p_df.value == v]
        ax.plot(dd.year, dd.p_sim_pct, "o-", color=c, ms=3.5, label=f"a＝{v:g}")
    ax.set_xlabel("年目")
    ax.set_ylabel("その年が過去最高になる確率（%）")
    ax.set_ylim(0, 105)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"振れが広がると、20年目が過去最高になる確率は{p20[0]:g}%から{p20[1]:g}%（a＝0.5）に上がった")
    save(fig, "a1369_prob_by_year.png", SRC + "。各10万回。a＝0 の線は 1/t（式どおり）")

    json.dump(out, open(RES / "a1369_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
