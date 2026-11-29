"""1582 「累計の平均が2倍ごとに8割」と「その1個の時間が2倍ごとに8割」を取り違えると（架空のデータ）

架空の工房の1つの持ち場で、同じ木の小物をくり返し作る記録。
読み方1（1個の時間）：n 個目の時間＝60×n^b。b＝log2(率)。
読み方2（累計の平均）：1〜n 個目の平均の時間＝60×n^b。n 個までの合計＝60×n^(1+b)、n 個目の時間＝合計(n)−合計(n−1)。
本当は読み方1（企画66の共通の場）。記録＝本当の時間×exp(平均0・標準偏差0.15の正規の乱数)。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1582
SRC = "出典：架空の工房の作業の記録（作成者が乱数で作成、seed 1582）"
REPS = 10000
T1, RATE, SIG, K, TARGET, ORDER, DAY_MIN = 60.0, 0.8, 0.15, 20, 100, 100, 360.0
READ = {"unit": "1個の時間", "cum": "累計の平均"}


def unit_curve(c, b, n):
    """読み方1：n 個目の時間"""
    return c * n ** b


def cum_unit_curve(c, b, n):
    """読み方2：累計の平均が c×n^b のときの n 個目の時間"""
    return c * (n ** (1 + b) - (n - 1) ** (1 + b))


def curve(read, c, b, n):
    return unit_curve(c, b, n) if read == "unit" else cum_unit_curve(c, b, n)


def true_units(truth, rate, n):
    return curve(truth, T1, np.log2(rate), n)


def fit_line(x, y):
    xm = x.mean(); ym = y.mean(1, keepdims=True)
    b = ((x - xm)[None, :] * (y - ym)).sum(1) / ((x - xm) ** 2).sum()
    return np.exp(ym[:, 0] - b * xm), b


def run(rng, truth, rate, sig, k, reps=REPS):
    n = np.arange(1, k + 1)
    rec = true_units(truth, rate, n)[None, :] * np.exp(sig * rng.standard_normal((reps, k)))
    cumavg = np.cumsum(rec, 1) / n[None, :]
    fits = {"unit": fit_line(np.log(n), np.log(rec)), "cum": fit_line(np.log(n), np.log(cumavg))}
    nn = np.arange(1, ORDER + 1)
    t_true = true_units(truth, rate, nn)
    out = []
    for fit_on in ["unit", "cum"]:
        c, b = fits[fit_on]
        for read in ["unit", "cum"]:
            u = curve(read, c[:, None], b[:, None], nn[None, :])
            p100 = u[:, TARGET - 1]; tot = u.sum(1) / DAY_MIN
            out.append({"truth": READ[truth], "true_rate": rate, "noise_sd": sig, "records_used": k,
                        "fitted_on": READ[fit_on], "read_as": READ[read],
                        "consistent": fit_on == read,
                        "fitted_rate_median": float(np.median(2 ** b)),
                        "pred100_median_min": float(np.median(p100)), "true100_min": float(t_true[TARGET - 1]),
                        "ratio100_median": float(np.median(p100 / t_true[TARGET - 1])),
                        "ratio100_p10": float(np.percentile(p100 / t_true[TARGET - 1], 10)),
                        "ratio100_p90": float(np.percentile(p100 / t_true[TARGET - 1], 90)),
                        "days_median": float(np.median(tot)), "true_days": float(t_true.sum() / DAY_MIN),
                        "days_ratio_median": float(np.median(tot / (t_true.sum() / DAY_MIN)))})
    return out, rec


def main():
    # 1) 式どおり：同じ「1個目60分・2倍ごとに8割」を2つに読む
    nn = np.arange(1, ORDER + 1)
    frows = []
    for rate in [0.8, 0.85, 0.9]:
        b = np.log2(rate)
        u1 = unit_curve(T1, b, nn); u2 = cum_unit_curve(T1, b, nn)
        frows.append({"rate": rate,
                      "unit_reading_100th_min": u1[-1], "cum_reading_100th_min": u2[-1],
                      "cum_over_unit_100th": u2[-1] / u1[-1], "one_plus_b": 1 + b,
                      "unit_reading_total_days": u1.sum() / DAY_MIN, "cum_reading_total_days": u2.sum() / DAY_MIN,
                      "cum_over_unit_total": u2.sum() / u1.sum(),
                      "unit_reading_2nd_min": u1[1], "cum_reading_2nd_min": u2[1],
                      "unit_reading_cumavg100_min": u1.mean(), "cum_reading_cumavg100_min": u2.mean()})
    fdf = pd.DataFrame(frows)
    fdf.round(4).to_csv(RES / "formula_two_readings.csv", index=False)

    # 2) 記録から当てて、取り違える（本当は1個の時間の読み方）
    rng = np.random.default_rng(SEED)
    base, rec_base = run(rng, "unit", RATE, SIG, K)
    bdf = pd.DataFrame(base)
    bdf.round(4).to_csv(RES / "fit_and_read_base.csv", index=False)

    # 3) 確かめ：本当の読み方・率・振れ・記録の数
    sens = []
    j = 0
    for truth in ["unit", "cum"]:
        for rate in [0.8, 0.85, 0.9]:
            for sig in [0.15, 0.3]:
                for k in [10, 20, 50]:
                    j += 1
                    o, _ = run(np.random.default_rng(SEED * 100 + j), truth, rate, sig, k)
                    sens += o
    sdf = pd.DataFrame(sens)
    sdf.round(4).to_csv(RES / "sensitivity.csv", index=False)

    def rng_of(df, mask):
        d = df[mask]
        return {"ratio100_median_min": float(d.ratio100_median.min()), "ratio100_median_max": float(d.ratio100_median.max()),
                "days_ratio_median_min": float(d.days_ratio_median.min()), "days_ratio_median_max": float(d.days_ratio_median.max()),
                "cases": int(mask.sum())}
    sr = {}
    for truth in ["1個の時間", "累計の平均"]:
        for fit_on in ["1個の時間", "累計の平均"]:
            for read in ["1個の時間", "累計の平均"]:
                m = (sdf.truth == truth) & (sdf.fitted_on == fit_on) & (sdf.read_as == read)
                sr[f"本当={truth}／当てた記録={fit_on}／読み方={read}"] = rng_of(sdf, m)
    # 取り違えで外れの向き
    mix = sdf[~sdf.consistent]
    cons = sdf[sdf.consistent]
    main = {"setup": {"first_item_min": T1, "rate": RATE, "noise_sd": SIG, "records_used": K, "target_item": TARGET,
                      "order_items": ORDER, "work_min_per_day": DAY_MIN, "reps": REPS, "truth": "1個の時間", "seed": SEED},
            "formula_rate80": {k: float(v) for k, v in fdf.iloc[0].items()},
            "base": {f"当てた記録={r['fitted_on']}／読み方={r['read_as']}": {kk: r[kk] for kk in
                     ["fitted_rate_median", "pred100_median_min", "true100_min", "ratio100_median", "ratio100_p10",
                      "ratio100_p90", "days_median", "true_days", "days_ratio_median"]} for r in base},
            "sensitivity_ranges": sr,
            "sensitivity_consistent_fit_unit_truth_ratio100_range": [
                float(cons[(cons.truth == "1個の時間") & (cons.fitted_on == "1個の時間")].ratio100_median.min()),
                float(cons[(cons.truth == "1個の時間") & (cons.fitted_on == "1個の時間")].ratio100_median.max())],
            "sensitivity_cases_per_combo": 18}

    def rnd(x, k=4):
        if isinstance(x, dict):
            return {kk: rnd(v, k) for kk, v in x.items()}
        if isinstance(x, list):
            return [rnd(v, k) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), k)
        return x
    with open(RES / "a1582_main.json", "w", encoding="utf-8") as f:
        json.dump(rnd(main), f, ensure_ascii=False, indent=1)

    # データ：はじめの50回の記録
    n = np.arange(1, K + 1)
    recs = [{"rep": r + 1, "item": i + 1, "true_min": round(float(unit_curve(T1, np.log2(RATE), i + 1)), 4),
             "recorded_min": round(float(rec_base[r, i]), 4),
             "cumavg_recorded_min": round(float(rec_base[r, :i + 1].mean()), 4)} for r in range(50) for i in range(K)]
    pd.DataFrame(recs).to_csv(DATA / "records_first50.csv", index=False)

    # 図1：同じ「8割」の2つの読み方（1個の時間）
    b = np.log2(RATE)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(nn, unit_curve(T1, b, nn), color=BLUE, lw=2, label="「その1個の時間が2倍ごとに8割」と読む")
    ax.plot(nn, cum_unit_curve(T1, b, nn), color=ORANGE, lw=2, label="「累計の平均が2倍ごとに8割」と読む")
    ax.set_ylim(0, 65); ax.set_xlim(0, 101)
    ax.set_xlabel("何個目か"); ax.set_ylabel("その1個の時間（分）")
    ax.set_title("同じ「1個目60分・2倍ごとに8割」の2つの読み方（式どおり）")
    ax.text(100, unit_curve(T1, b, 100) + 2, f"{unit_curve(T1, b, 100):.4f}分", ha="right", color=BLUE)
    ax.text(100, cum_unit_curve(T1, b, 100) - 4, f"{cum_unit_curve(T1, b, 100):.4f}分", ha="right", color=ORANGE)
    ax.legend(fontsize=9)
    save(fig, "a1582_two_readings.png", SRC)

    # 図2：記録から当てた見込み（100個の合計の日数）
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labs = [f"{r['fitted_on']}の記録で当て、\n{r['read_as']}として読む" for r in base]
    vals = [r["days_median"] for r in base]
    cols = [BLUE if r["consistent"] else ORANGE for r in base]
    ax.barh(range(4), vals, color=cols)
    ax.axvline(base[0]["true_days"], color=INK, lw=1.2, ls="--")
    ax.text(base[0]["true_days"], -0.62, f"本当 {base[0]['true_days']:.4f}日 ", ha="right", fontsize=9)
    for i, v in enumerate(vals):
        ax.text(v + 0.1, i, f"{v:.4f}日", va="center")
    ax.set_yticks(range(4)); ax.set_yticklabels(labs, fontsize=9); ax.set_ylim(3.6, -0.85)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("100個の合計の見込み（日、1日6時間、中央値）")
    ax.set_title("最初の20個の記録から当てた見込み（本当は1個の時間の読み方、1万回）")
    save(fig, "a1582_fit_read_days.png", SRC)

    # 図3：率ごとの比（式どおり）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3); w = 0.38
    ax.bar(x - w / 2, fdf.cum_over_unit_100th, w, color=ORANGE, label="100個目の時間の比")
    ax.bar(x + w / 2, fdf.cum_over_unit_total, w, color=GRAY, label="100個の合計の比")
    for i in range(3):
        ax.text(i - w / 2, fdf.cum_over_unit_100th[i] + 0.02, f"{fdf.cum_over_unit_100th[i]:.4f}", ha="center")
        ax.text(i + w / 2, fdf.cum_over_unit_total[i] + 0.02, f"{fdf.cum_over_unit_total[i]:.4f}", ha="center")
    ax.set_xticks(x); ax.set_xticklabels(["8割", "85%", "9割"]); ax.set_ylim(0, 1.15)
    ax.set_xlabel("2倍ごとの率"); ax.set_ylabel("累計の平均の読み方÷1個の時間の読み方")
    ax.set_title("読み方を取り違えたときの比（式どおり）")
    ax.legend(fontsize=9, loc="upper left")
    save(fig, "a1582_ratio_by_rate.png", SRC)


if __name__ == "__main__":
    main()
