"""1588 1個ごとの記録の振れが標準偏差0.15から0.3になると、30個の記録で決めた減り方（2倍ごとに何割）は、どれだけの幅で振れるのか
企画66の共通の場：1個目60分、累計が2倍になるごとに8割（n個目＝60×n^(log2 0.8)）、記録の振れ exp(N(0, σ))（基本0.15、この記事で0.3）、
1回の注文100個、1日6時間。見込みの式は両方の目盛りを対数にした図の直線。1万回。seed 1588
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1588
REPS = 10000
T1 = 60.0
NREC = 30
DAYMIN = 360.0
SRC = "出典：架空の工房の作業の記録（作成者が置いた減り方と振れからの乱数、seed 1588）"


def true_time(n, rate=0.8):
    return T1 * n ** np.log2(rate)


def fit(n, y):
    """log2(時間) = a + b×log2(個数)。2倍ごとの割合＝2^b"""
    x = np.log2(n)
    xc = x - x.mean()
    ly = np.log2(y)
    b = (ly - ly.mean(axis=-1, keepdims=True)) @ xc / (xc @ xc)
    a = ly.mean(axis=-1) - b * x.mean()
    return a, b


def sd_b_formula(nrec, sigma):
    """傾きの標準偏差（式どおり）：log2 の振れ σ/ln2 を、log2(個数) の散らばりの平方根で割る"""
    x = np.log2(np.arange(1, nrec + 1, dtype=float))
    return (sigma / np.log(2)) / np.sqrt(((x - x.mean()) ** 2).sum())


def q(v, p):
    return float(np.percentile(v, p))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z = rng.normal(0, 1, size=(REPS, 300))      # 同じ乱数を σ でのばして使う（σ どうしを同じ回で比べる）
    res = {"setting": {"t1_min": T1, "rate": 0.8, "records": NREC, "reps": REPS, "seed": SEED}}
    rates = {}
    n30 = np.arange(1, NREC + 1, dtype=float)
    m_rest = np.arange(31, 101, dtype=float)
    true_rest = true_time(m_rest).sum()
    for sigma in (0.15, 0.3):
        rec = true_time(n30) * np.exp(sigma * z[:, :NREC])
        a, b = fit(n30, rec)
        r = 2 ** b
        rates[sigma] = (r, a, b, rec)
        sdb = sd_b_formula(NREC, sigma)
        b0 = np.log2(0.8)
        pred100 = 2 ** (a + b * np.log2(100.0))
        rest = (2 ** (a[:, None] + b[:, None] * np.log2(m_rest)[None, :])).sum(axis=1)
        res[f"sigma_{sigma}"] = {
            "rate_mean": round(float(r.mean()), 4), "rate_median": round(q(r, 50), 4), "rate_sd": round(float(r.std()), 4),
            "rate_p5": round(q(r, 5), 4), "rate_p95": round(q(r, 95), 4),
            "rate_p2_5": round(q(r, 2.5), 4), "rate_p97_5": round(q(r, 97.5), 4),
            "rate_min": round(float(r.min()), 4), "rate_max": round(float(r.max()), 4),
            "width_p5_p95": round(q(r, 95) - q(r, 5), 4),
            "share_below_0_75_pct": round(float((r < 0.75).mean()) * 100, 2),
            "share_above_0_85_pct": round(float((r > 0.85).mean()) * 100, 2),
            "share_outside_0_75_0_85_pct": round(float(((r < 0.75) | (r > 0.85)).mean()) * 100, 2),
            "share_70s_pct": round(float((r < 0.8).mean()) * 100, 2),
            "b_sd_sim": round(float(b.std()), 5), "b_sd_formula": round(float(sdb), 5),
            "rate_p5_formula": round(float(2 ** (b0 - 1.6449 * sdb)), 4), "rate_p95_formula": round(float(2 ** (b0 + 1.6449 * sdb)), 4),
            "pred100_true_min": round(float(true_time(np.array([100.0]))[0]), 3),
            "pred100_p5_min": round(q(pred100, 5), 3), "pred100_p95_min": round(q(pred100, 95), 3),
            "rest31_100_true_days": round(float(true_rest / DAYMIN), 3),
            "rest31_100_p5_days": round(q(rest, 5) / DAYMIN, 3), "rest31_100_p95_days": round(q(rest, 95) / DAYMIN, 3),
        }
    r15, r30 = rates[0.15][0], rates[0.3][0]
    res["width_ratio_0_3_over_0_15"] = round((q(r30, 95) - q(r30, 5)) / (q(r15, 95) - q(r15, 5)), 4)
    res["b_sd_ratio_formula"] = round(float(sd_b_formula(NREC, 0.3) / sd_b_formula(NREC, 0.15)), 4)

    # 置き方を変えた確かめ：記録の数と振れ（2倍ごとに8割）、本当の割合（30個）
    rows = []
    for rate in (0.8, 0.85, 0.9):
        for sigma in (0.1, 0.15, 0.2, 0.3, 0.4):
            for nrec in (10, 30, 100, 300):
                if rate != 0.8 and (nrec != 30 or sigma not in (0.15, 0.3)):
                    continue
                nn = np.arange(1, nrec + 1, dtype=float)
                rec = true_time(nn, rate) * np.exp(sigma * z[:, :nrec])
                _, b = fit(nn, rec)
                r = 2 ** b
                sdb = sd_b_formula(nrec, sigma)
                rows.append({"true_rate": rate, "sigma": sigma, "records": nrec,
                             "rate_p5": round(q(r, 5), 4), "rate_median": round(q(r, 50), 4), "rate_p95": round(q(r, 95), 4),
                             "width_p5_p95": round(q(r, 95) - q(r, 5), 4),
                             "share_outside_pm0_05_pct": round(float((np.abs(r - rate) > 0.05).mean()) * 100, 2),
                             "b_sd_sim": round(float(b.std()), 5), "b_sd_formula": round(float(sdb), 5)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid_records_sigma.csv", index=False)

    # 本当の割合±0.05に90%が入るのに要る記録の数（式どおり、2倍ごとに8割）
    need = {}
    for sigma in (0.15, 0.3):
        for nrec in range(5, 5001):
            sdb = sd_b_formula(nrec, sigma)
            lo, hi = 2 ** (np.log2(0.8) - 1.6449 * sdb), 2 ** (np.log2(0.8) + 1.6449 * sdb)
            if lo >= 0.75 and hi <= 0.85:
                need[str(sigma)] = nrec
                break
    res["records_needed_90pct_within_pm0_05_formula"] = need

    # 1万回の当てた割合の要約
    pd.DataFrame({"rate_sigma_0.15": np.round(r15, 5), "rate_sigma_0.3": np.round(r30, 5)}).describe(
        percentiles=[0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]).round(4).to_csv(RES / "fitted_rate_summary.csv")

    # データ：最初の100回の記録（σ 0.15 と 0.3、同じ乱数）
    k = 100
    pd.DataFrame({"rep": np.repeat(np.arange(1, k + 1), NREC), "n": np.tile(n30.astype(int), k),
                  "true_min": np.round(np.tile(true_time(n30), k), 3),
                  "record_sigma_0.15": np.round(rates[0.15][3][:k].ravel(), 3),
                  "record_sigma_0.3": np.round(rates[0.3][3][:k].ravel(), 3)}).to_csv(DATA / "records_first100reps.csv", index=False)

    # 図1：当てた割合の分かれ方
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.linspace(0.6, 1.0, 81)
    ax.hist(r30, bins=bins, color=ORANGE, alpha=0.75, label="振れ 0.3")
    ax.hist(r15, bins=bins, color=BLUE, alpha=0.6, label="振れ 0.15（共通の場）")
    ax.axvline(0.8, color=INK, lw=1, ls="--")
    ax.set_xlabel("30個の記録から当てた「2倍ごとに何割」"); ax.set_ylabel("回数（1万回のうち）")
    ax.set_title("30個の記録から当てた割合の分かれ方（本当は8割、1万回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1588_rate_hist.png", SRC)

    # 図2：記録の数と5〜95%の範囲
    g = grid[grid.true_rate == 0.8]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for sigma, col, off in ((0.15, BLUE, -0.04), (0.3, ORANGE, 0.04)):
        s = g[g.sigma == sigma].sort_values("records")
        xs = np.log10(s.records) + off
        ax.errorbar(xs, s.rate_median, yerr=[s.rate_median - s.rate_p5, s.rate_p95 - s.rate_median], fmt="o", color=col,
                    capsize=4, label=f"振れ {sigma}")
        for xx, lo, hi in zip(xs, s.rate_p5, s.rate_p95):
            ax.text(xx + (0.05 if off > 0 else -0.05), hi, f"{lo:.4f}〜{hi:.4f}", fontsize=7.2, color=col,
                    ha="left" if off > 0 else "right", va="bottom")
    ax.axhline(0.8, color=INK, lw=1, ls="--")
    ax.set_xticks(np.log10([10, 30, 100, 300])); ax.set_xticklabels(["10個", "30個", "100個", "300個"])
    ax.set_xlim(0.55, 2.75)
    ax.set_xlabel("当てるのに使った記録の数"); ax.set_ylabel("当てた「2倍ごとに何割」（中央値と5〜95%）")
    ax.set_title("記録の数ごとの、当てた割合の5〜95%の範囲（1万回）")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    save(fig, "a1588_range_by_records.png", SRC)

    # 図3：振れ0.3で、当てた割合が5%点と95%点に近い回の記録
    r, a, b, rec = rates[0.3]
    i_lo = int(np.argmin(np.abs(r - q(r, 5)))); i_hi = int(np.argmin(np.abs(r - q(r, 95))))
    res["example_low_rate"] = round(float(r[i_lo]), 3); res["example_high_rate"] = round(float(r[i_hi]), 3)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(n30, true_time(n30), color=INK, lw=1.2, ls="--", label="本当の時間（2倍ごとに8割）")
    for i, col in ((i_lo, BLUE), (i_hi, ORANGE)):
        ax.scatter(n30, rec[i], s=14, color=col, alpha=0.8)
        ax.plot(n30, 2 ** (a[i] + b[i] * np.log2(n30)), color=col, lw=1.8, label=f"記録に当てた直線（2倍ごとに{r[i]:.3f}）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 30]); ax.set_xticklabels(["1", "2", "5", "10", "20", "30"])
    ax.set_yticks([10, 15, 20, 30, 40, 60, 80, 120]); ax.set_yticklabels(["10", "15", "20", "30", "40", "60", "80", "120"])
    ax.minorticks_off()
    ax.set_xlabel("作った数の累計（個目、対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("振れ0.3の30個の記録2組（当てた割合の5%点と95%点に近い回）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1588_two_examples.png", SRC)

    (RES / "a1588_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
