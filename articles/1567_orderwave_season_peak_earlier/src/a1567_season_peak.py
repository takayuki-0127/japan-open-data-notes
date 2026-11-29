"""1567 売れ方に1年の山（±30%）があるとき、段をさかのぼるほど、注文の山はどれだけ早く、どれだけ高く出るのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま（orderwave.py）。seed 1567
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from orderwave import sales, run_chain

SEED = 1567
RUNS, DAYS, WARM = 200, 365, 60
MU, AMP, PEAK, PERIOD = 20.0, 0.30, 212, 365.0   # 山は213日目（0から数えて212）
TIERS = [("sales", "店10軒の売れた数"), ("wholesaler", "卸が受けた注文"), ("maker", "メーカーが受けた注文")]
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1567）"


def r(v, k=3):
    return round(float(v), k)


def mu_of(amp=AMP, period=PERIOD):
    t = np.arange(DAYS)
    return MU * (1 + amp * np.cos(2 * np.pi * (t - PEAK) / period))


def world(seed, amp=AMP, period=PERIOD, lead=2):
    rng = np.random.default_rng(seed)
    D = sales(rng, RUNS, mu_of(amp, period))
    so, uo = run_chain(D, n_upper=1, lead=lead)
    return {"sales": D.sum(2), "wholesaler": so.sum(2), "maker": uo[0]}


def fit_wave(x, period=PERIOD):
    """温まる期間のあとの305日に「平均＋cos＋sin」を当て、山の高さ（平均に対する%）と山の日（0から数えた日、PEAK の近く）を返す"""
    t = np.arange(WARM, DAYS)
    X = np.column_stack([np.ones_like(t, dtype=float), np.cos(2 * np.pi * t / period), np.sin(2 * np.pi * t / period)])
    coef, *_ = np.linalg.lstsq(X, x[:, WARM:].T, rcond=None)
    a, b, c = coef
    amp = np.hypot(b, c) / a * 100
    ph = np.arctan2(c, b) * period / (2 * np.pi)          # 山の日（周期で回る）
    ph = (ph - PEAK + period / 2) % period - period / 2 + PEAK
    return amp, ph


def ma28_peak(x):
    """真ん中に置いた28日の移動平均（日 t の前14日〜後13日）の山の日と、山の高さ（その回の305日の平均に対する%）"""
    k = 28
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, 1)], 1)
    t = np.arange(WARM + 14, DAYS - 13)
    m = (c[:, t + 14] - c[:, t - 14]) / k
    i = m.argmax(1)
    base = x[:, WARM:].mean(1)
    return t[i].astype(float), (m.max(1) / base - 1) * 100


def formula(lead=2, W=7, period=PERIOD):
    """負の注文を許すとき、1段ごとに注文＝受けた量＋k×（受けた量−W日前の受けた量）、k＝(届く日数+2)/W。
    1年の波に掛かる倍（大きさ）と、早まる日数（式どおり）"""
    k = (lead + 2) / W
    w = 2 * np.pi / period
    H = 1 + k * (1 - np.exp(-1j * w * W))
    return float(abs(H)), float(np.angle(H) / w)


def summarize(wd, period=PERIOD):
    out = {}
    for key, _ in TIERS:
        x = wd[key]
        amp, ph = fit_wave(x, period)
        mp_day, mp_h = ma28_peak(x)
        dmax = (x[:, WARM:].max(1) / x[:, WARM:].mean(1) - 1) * 100
        out[key] = {"fit_amp_pct": amp, "fit_peak_day": ph, "ma28_peak_day": mp_day, "ma28_peak_height_pct": mp_h,
                    "daily_max_height_pct": dmax, "daily_max_day": x[:, WARM:].argmax(1) + WARM}
    return out


def main():
    t0 = time.time()
    base = world(SEED)
    s = summarize(base)
    rows = []
    for key, label in TIERS:
        v = s[key]
        rows.append({"tier": key, "fit_amp_pct_mean": r(v["fit_amp_pct"].mean()),
                     "fit_peak_day_mean": r(v["fit_peak_day"].mean() + 1, 2),
                     "fit_days_earlier_than_sales": r((s["sales"]["fit_peak_day"] - v["fit_peak_day"]).mean(), 2),
                     "fit_days_earlier_p10": r(np.percentile(s["sales"]["fit_peak_day"] - v["fit_peak_day"], 10), 2),
                     "fit_days_earlier_p90": r(np.percentile(s["sales"]["fit_peak_day"] - v["fit_peak_day"], 90), 2),
                     "ma28_peak_day_mean": r(v["ma28_peak_day"].mean() + 1, 2),
                     "ma28_days_earlier_than_sales": r((s["sales"]["ma28_peak_day"] - v["ma28_peak_day"]).mean(), 2),
                     "ma28_peak_height_pct_mean": r(v["ma28_peak_height_pct"].mean()),
                     "daily_max_height_pct_mean": r(v["daily_max_height_pct"].mean()),
                     "daily_max_height_pct_p10": r(np.percentile(v["daily_max_height_pct"], 10)),
                     "daily_max_height_pct_p90": r(np.percentile(v["daily_max_height_pct"], 90)),
                     "daily_max_day_mean": r(v["daily_max_day"].mean() + 1, 2),
                     "daily_max_day_p10": r(np.percentile(v["daily_max_day"], 10) + 1, 1),
                     "daily_max_day_p90": r(np.percentile(v["daily_max_day"], 90) + 1, 1)})
    tier_df = pd.DataFrame(rows)
    tier_df.to_csv(RES / "by_tier.csv", index=False)

    # 確かめ：届くまでの日数（0・2・4・8日）、山の大きさ（±10・30・50%）、山の周期（365日・91日）
    rob = []
    i = 0
    for period in [365.0, 91.0]:
        for amp in [0.10, 0.30, 0.50]:
            for lead in [0, 2, 4, 8]:
                i += 1
                wd = base if (period == PERIOD and amp == AMP and lead == 2) else world(SEED + 100 + i, amp, period, lead)
                ss = summarize(wd, period)
                g, d = formula(lead, period=period)
                for key in ["wholesaler", "maker"]:
                    n = 1 if key == "wholesaler" else 2
                    rob.append({"period_days": int(period), "season_amp_pct": int(amp * 100), "lead_days": lead, "tier": key,
                                "fit_days_earlier": r((ss["sales"]["fit_peak_day"] - ss[key]["fit_peak_day"]).mean(), 2),
                                "formula_days_earlier": r(d * n, 2),
                                "fit_amp_ratio_to_sales": r((ss[key]["fit_amp_pct"] / ss["sales"]["fit_amp_pct"]).mean(), 4),
                                "formula_amp_ratio": r(g ** n, 4),
                                "daily_max_height_pct_mean": r(ss[key]["daily_max_height_pct"].mean()),
                                "sales_daily_max_height_pct_mean": r(ss["sales"]["daily_max_height_pct"].mean())})
    rob_df = pd.DataFrame(rob)
    rob_df.to_csv(RES / "robust.csv", index=False)

    g1, d1 = formula()
    y365 = rob_df[rob_df.period_days == 365]
    y91 = rob_df[rob_df.period_days == 91]
    main_res = {"runs": RUNS, "days_counted": DAYS - WARM, "sales_peak_day_set": PEAK + 1, "season_amp_pct": AMP * 100,
                "formula_days_earlier_per_tier": r(d1, 3), "formula_amp_ratio_per_tier": r(g1, 4),
                "formula_amp_pct_wholesaler": r(AMP * 100 * g1), "formula_amp_pct_maker": r(AMP * 100 * g1 ** 2),
                "robust_365_maker_days_earlier_range": [r(y365[y365.tier == "maker"].fit_days_earlier.min(), 2), r(y365[y365.tier == "maker"].fit_days_earlier.max(), 2)],
                "robust_365_maker_amp_ratio_range": [r(y365[y365.tier == "maker"].fit_amp_ratio_to_sales.min(), 4), r(y365[y365.tier == "maker"].fit_amp_ratio_to_sales.max(), 4)],
                "robust_91_maker_amp_ratio_range": [r(y91[y91.tier == "maker"].fit_amp_ratio_to_sales.min(), 4), r(y91[y91.tier == "maker"].fit_amp_ratio_to_sales.max(), 4)],
                "robust_max_abs_gap_days_vs_formula": r((rob_df.fit_days_earlier - rob_df.formula_days_earlier).abs().max(), 2)}

    # データ：1回目の1年
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "sales_mean_set": (mu_of() * 10).round(3),
                  "sales_total": base["sales"][0].round(2), "wholesaler_received": base["wholesaler"][0].round(2),
                  "maker_received": base["maker"][0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：1回目の年の毎日の数と、当てた1年の波
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    days = np.arange(WARM, DAYS)
    ax.plot(days + 1, base["maker"][0, WARM:], color=ORANGE, lw=0.7, alpha=0.55)
    ax.plot(days + 1, base["sales"][0, WARM:], color=BLUE, lw=0.7, alpha=0.55)
    for key, col, lab in [("sales", BLUE, "店10軒の売れた数"), ("maker", ORANGE, "メーカーが受けた注文")]:
        x = base[key][:1]
        X = np.column_stack([np.ones(len(days)), np.cos(2 * np.pi * days / PERIOD), np.sin(2 * np.pi * days / PERIOD)])
        coef, *_ = np.linalg.lstsq(X, x[0, WARM:], rcond=None)
        ax.plot(days + 1, X @ coef, color=col, lw=2.2, label=f"{lab}（当てた1年の波）")
        amp, ph = fit_wave(x)
        ax.axvline(ph[0] + 1, color=col, lw=1.0, ls="--")
    ax.set_ylim(0, None)
    ax.set_xlabel("日（温まる期間の60日のあと）")
    ax.set_ylabel("個／日")
    ax.set_title("毎日の数は大きく振れるが、1年の波の山はメーカーの方がわずかに早いだけ（1回目の年）")
    ax.legend(loc="lower center", frameon=False, fontsize=9, ncol=2)
    save(fig, "a1567_year_lines.png", SRC)

    # 図2：段ごとの山の高さ（3つの物差し）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xs = np.arange(3)
    width = 0.26
    m1 = tier_df.fit_amp_pct_mean.values
    m2 = tier_df.ma28_peak_height_pct_mean.values
    m3 = tier_df.daily_max_height_pct_mean.values
    for k, (vals, col, lab) in enumerate([(m1, LIGHT, "当てた1年の波の山"), (m2, BLUE, "28日の移動平均の山"), (m3, ORANGE, "いちばん多かった1日")]):
        ax.bar(xs + (k - 1) * width, vals, width, color=col, label=lab)
        for xi, v in zip(xs, vals):
            ax.text(xi + (k - 1) * width, v + 1, f"{v:.3f}%", ha="center", fontsize=7.6)
    ax.set_xticks(xs, ["店10軒の売れた数", "卸が受けた注文", "メーカーが受けた注文"])
    ax.set_ylim(0, max(m3) * 1.18)
    ax.set_ylabel("1年（305日）の平均より高い分（%）")
    ax.set_title("1年の波の山はほぼ同じ高さで、いちばん多かった1日だけが段ごとに高くなる（200回の平均）")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "a1567_peak_height.png", SRC)

    # 図3：確かめ。メーカーが受けた注文の波は売れた数より何日早いか（届く日数・周期）
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    sub = rob_df[(rob_df.tier == "maker") & (rob_df.season_amp_pct == 30)]
    leads = [0, 2, 4, 8]
    xs = np.arange(len(leads))
    for ax, period, col in [(axes[0], 365, BLUE), (axes[1], 91, ORANGE)]:
        ss = sub[sub.period_days == period]
        ax.bar(xs, ss.fit_days_earlier.values, color=col, width=0.6, label="200回の平均（当てた波）")
        ax.plot(xs, ss.formula_days_earlier.values, "o", color=INK, label="式どおりの値")
        for xi, v, a in zip(xs, ss.fit_days_earlier.values, ss.fit_amp_ratio_to_sales.values):
            ax.text(xi, v + 1.5, f"{v:.2f}日\n波の高さ{a:.4f}倍", ha="center", fontsize=8.0)
        ax.set_xticks(xs, [f"{l}日" for l in leads])
        ax.set_xlabel("届くまでの日数")
        ax.set_ylim(0, max(sub.fit_days_earlier.max(), sub.formula_days_earlier.max()) * 1.4)
        ax.set_title(f"山の周期{period}日（±30%）", fontsize=11)
    axes[0].set_ylabel("売れた数の山より何日早いか")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle("メーカーが受けた注文の山は、届く日数が長いほど早まる（波の高さは売れた数の何倍か）", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1567_robust.png", SRC)

    with open(RES / "a1567_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(tier_df.to_string())
    print(rob_df.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
