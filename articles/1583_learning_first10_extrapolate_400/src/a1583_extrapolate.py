"""1583 最初の10個の記録から減り方の式を決めて400個目まで伸ばすと、どれだけ外れるか（架空のデータ）

架空の工房の1つの持ち場で、同じ木の小物をくり返し作る記録。
本当の n 個目の時間＝60×n^(log2 0.8) 分。記録＝本当の時間×exp(平均0・標準偏差0.15の正規の乱数)。
最初の k 個（基本10個）の記録に、両方の目盛りを対数にした図で直線を当て、400個目まで伸ばす。
式の形（2倍ごとに何割）は本当と同じなので、外れは記録の振れだけから来る。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1583
SRC = "出典：架空の工房の作業の記録（作成者が乱数で作成、seed 1583）"
REPS = 10000
T1, RATE, SIG, K, NMAX, DAY_MIN = 60.0, 0.8, 0.15, 10, 400, 360.0
Z90 = 1.2815515655446004  # 正規の90%点
POINTS = [1, 3, 10, 20, 50, 100, 200, 400]


def true_time(n, rate):
    return T1 * n ** np.log2(rate)


def run(rng, rate, sig, k, reps=REPS):
    n = np.arange(1, k + 1)
    lx = np.log(n)
    rec = true_time(n, rate)[None, :] * np.exp(sig * rng.standard_normal((reps, k)))
    ly = np.log(rec)
    xm = lx.mean(); sxx = ((lx - xm) ** 2).sum()
    b = ((lx - xm)[None, :] * (ly - ly.mean(1, keepdims=True))).sum(1) / sxx
    a = ly.mean(1) - b * xm
    nn = np.arange(1, NMAX + 1)
    ratio = np.exp(a[:, None] + b[:, None] * np.log(nn)[None, :]) / true_time(nn, rate)[None, :]
    # 式どおりの幅：対数の見込みの標準偏差＝σ×√(1/k＋(log n−平均)²/Sxx)
    sd_formula = sig * np.sqrt(1 / k + (np.log(nn) - xm) ** 2 / sxx)
    return nn, ratio, a, b, rec, sd_formula


def describe(nn, ratio, sd_formula):
    p10 = np.percentile(ratio, 10, axis=0); p50 = np.median(ratio, axis=0); p90 = np.percentile(ratio, 90, axis=0)
    w = np.log(p90 / p10) / 2  # 対数での半幅
    within20 = 100 * np.mean(np.abs(ratio - 1) <= 0.2, axis=0)
    within10 = 100 * np.mean(np.abs(ratio - 1) <= 0.1, axis=0)
    return pd.DataFrame({"item": nn, "ratio_p10": p10, "ratio_median": p50, "ratio_p90": p90,
                         "log_halfwidth_10_90": w, "formula_log_halfwidth_10_90": Z90 * sd_formula,
                         "formula_ratio_p10": np.exp(-Z90 * sd_formula), "formula_ratio_p90": np.exp(Z90 * sd_formula),
                         "within20pct_pct": within20, "within10pct_pct": within10})


def first_item(df, cond):
    idx = np.where(cond)[0]
    return int(df.item.values[idx[0]]) if len(idx) else None


def key_items(df):
    wmin = df.log_halfwidth_10_90.min()
    imin = int(df.item.values[df.log_halfwidth_10_90.argmin()])
    return {"narrowest_item": imin, "narrowest_ratio_p10": float(df.ratio_p10[imin - 1]),
            "narrowest_ratio_p90": float(df.ratio_p90[imin - 1]),
            "first_item_width_2x_narrowest": first_item(df, (df.item.values > imin) & (df.log_halfwidth_10_90.values >= 2 * wmin)),
            "first_item_10_90_outside_pm20pct": first_item(df, (df.item.values > imin) & ((df.ratio_p10.values < 0.8) | (df.ratio_p90.values > 1.2))),
            "first_item_10_90_outside_pm10pct": first_item(df, (df.item.values > imin) & ((df.ratio_p10.values < 0.9) | (df.ratio_p90.values > 1.1)))}


def rnd(x, k=4):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, list):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


def main():
    rng = np.random.default_rng(SEED)
    nn, ratio, a, b, rec, sdf_ = run(rng, RATE, SIG, K)
    df = describe(nn, ratio, sdf_)
    df.round(4).to_csv(RES / "by_item.csv", index=False)
    pts = df[df.item.isin(POINTS)].copy()
    pts.round(4).to_csv(RES / "key_points.csv", index=False)
    keys = key_items(df)

    # 11〜400個目の合計の日数（1日6時間）
    t = true_time(nn, RATE)
    rest_true = t[K:].sum() / DAY_MIN
    rest_pred = (ratio[:, K:] * t[None, K:]).sum(1) / DAY_MIN
    rate_hat = 2 ** b
    days = {"true_days_11_to_400": rest_true,
            "pred_days_median": float(np.median(rest_pred)), "pred_days_p10": float(np.percentile(rest_pred, 10)),
            "pred_days_p90": float(np.percentile(rest_pred, 90)),
            "pred_over_true_p10": float(np.percentile(rest_pred / rest_true, 10)),
            "pred_over_true_p90": float(np.percentile(rest_pred / rest_true, 90)),
            "within20pct_pct": 100 * float(np.mean(np.abs(rest_pred / rest_true - 1) <= 0.2))}
    rate_s = {"median": float(np.median(rate_hat)), "p10": float(np.percentile(rate_hat, 10)),
              "p90": float(np.percentile(rate_hat, 90))}

    # 確かめ：最初の何個で決めるか・振れ・本当の率
    sens = []
    j = 0
    for rate in [0.8, 0.85, 0.9]:
        for sig in [0.15, 0.3]:
            for k in [5, 10, 20, 50]:
                j += 1
                nn2, r2, _, b2, _, sd2 = run(np.random.default_rng(SEED * 100 + j), rate, sig, k)
                d2 = describe(nn2, r2, sd2)
                kk = key_items(d2)
                row400 = d2.iloc[-1]
                sens.append({"true_rate": rate, "noise_sd": sig, "records_used": k,
                             "ratio400_p10": row400.ratio_p10, "ratio400_median": row400.ratio_median,
                             "ratio400_p90": row400.ratio_p90, "within20pct_400_pct": row400.within20pct_pct,
                             "fitted_rate_p10": float(np.percentile(2 ** b2, 10)),
                             "fitted_rate_p90": float(np.percentile(2 ** b2, 90)),
                             "first_item_10_90_outside_pm20pct": kk["first_item_10_90_outside_pm20pct"],
                             "first_item_width_2x_narrowest": kk["first_item_width_2x_narrowest"]})
    sdf = pd.DataFrame(sens)
    sdf.round(4).to_csv(RES / "sensitivity.csv", index=False)
    s10 = sdf[sdf.records_used == 10]
    main = {"setup": {"first_item_min": T1, "true_rate": RATE, "noise_sd": SIG, "records_used": K, "max_item": NMAX,
                      "work_min_per_day": DAY_MIN, "reps": REPS, "seed": SEED},
            "fitted_rate": rate_s, "key_items": keys,
            "at_400": {kk: float(v) for kk, v in df.iloc[-1].items() if kk != "item"},
            "at_10": {kk: float(v) for kk, v in df.iloc[9].items() if kk != "item"},
            "days_items_11_to_400": days,
            "sensitivity_ratio400_p10_range": [float(sdf.ratio400_p10.min()), float(sdf.ratio400_p10.max())],
            "sensitivity_ratio400_p90_range": [float(sdf.ratio400_p90.min()), float(sdf.ratio400_p90.max())],
            "sensitivity_ratio400_median_range": [float(sdf.ratio400_median.min()), float(sdf.ratio400_median.max())],
            "sensitivity_records10_first_outside_pm20_range": [int(s10.first_item_10_90_outside_pm20pct.min()),
                                                                int(s10.first_item_10_90_outside_pm20pct.max())],
            "sensitivity_cases": int(len(sdf))}
    with open(RES / "a1583_main.json", "w", encoding="utf-8") as f:
        json.dump(rnd(main), f, ensure_ascii=False, indent=1)

    # データ：はじめの50回の記録と当てた率
    recs = [{"rep": r + 1, "item": i + 1, "true_min": round(float(true_time(i + 1, RATE)), 4),
             "recorded_min": round(float(rec[r, i]), 4), "fitted_rate": round(float(rate_hat[r]), 4)}
            for r in range(50) for i in range(K)]
    pd.DataFrame(recs).to_csv(DATA / "records_first50.csv", index=False)

    # 図1：見込み÷本当の10〜90%の帯
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(df.item, df.ratio_p10, df.ratio_p90, color=LIGHT, label="1万回の10〜90%")
    ax.plot(df.item, df.ratio_median, color=BLUE, lw=1.8, label="中央値")
    ax.plot(df.item, df.formula_ratio_p10, color=INK, lw=0.9, ls=":", label="式どおりの10・90%")
    ax.plot(df.item, df.formula_ratio_p90, color=INK, lw=0.9, ls=":")
    ax.axvspan(1, K, color=GRAY, alpha=0.15, label="記録のある範囲（1〜10個目）")
    for y in (0.8, 1.2):
        ax.axhline(y, color=ORANGE, lw=0.8, ls="--", label="±20%" if y > 1 else None)
    ax.set_xscale("log"); ax.set_xlim(1, NMAX); ax.set_ylim(0, 2.0)
    ax.set_xticks([1, 10, 20, 50, 100, 200, 400]); ax.set_xticklabels(["1", "10", "20", "50", "100", "200", "400"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("見込みの時間÷本当の時間")
    ax.set_title("最初の10個で決めた式を伸ばしたときの外れの幅（1万回）")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "a1583_band.png", SRC)

    # 図2：400個目の見込みの分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(ratio[:, -1], bins=np.arange(0, 3.01, 0.05), color=BLUE)
    ax.axvline(1, color=INK, lw=1)
    ax.set_xlabel("400個目の見込みの時間÷本当の時間"); ax.set_ylabel("回数（1万回のうち）")
    ax.set_title("最初の10個から見込んだ400個目の時間の分かれ方")
    save(fig, "a1583_hist400.png", SRC)

    # 図3：最初の何個で決めるか（400個目の10〜90%）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    d = sdf[(sdf.true_rate == RATE)]
    for off, (sig, col) in zip([-0.1, 0.1], [(0.15, BLUE), (0.3, ORANGE)]):
        e = d[d.noise_sd == sig]
        xs = np.arange(len(e)) + off
        ax.errorbar(xs, e.ratio400_median, yerr=[e.ratio400_median - e.ratio400_p10, e.ratio400_p90 - e.ratio400_median],
                    color=col, marker="o", ls="none", capsize=4, label=f"記録の振れ {sig}")
    ax.axhline(1, color=INK, lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(["5", "10", "20", "50"])
    ax.set_ylim(0, d.ratio400_p90.max() * 1.1)
    ax.set_xlabel("式を決めるのに使った最初の記録の数（個）"); ax.set_ylabel("400個目の見込み÷本当（中央値と10〜90%）")
    ax.set_title("使う記録の数と記録の振れで、400個目の外れの幅（各1万回）")
    ax.legend(fontsize=9)
    save(fig, "a1583_by_records.png", SRC)


if __name__ == "__main__":
    main()
