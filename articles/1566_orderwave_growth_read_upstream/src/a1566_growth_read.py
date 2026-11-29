"""1566 売れ方が1日0.2%ずつ伸びているとき、卸やメーカーが受けた注文の数から伸びを読むと、伸びの大きさはどれだけずれて見え、
伸びていない時期にも伸びて見える日はどれだけ出るのか
架空の日用品1つ。店10軒→卸1社→メーカー1社。注文の決まりは企画64の共通の場のまま（orderwave.py）。seed 1566
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from orderwave import sales, run_chain

SEED = 1566
RUNS, DAYS, WARM = 200, 365, 60
MU, G = 20.0, 0.002
READS = [7, 28]
LEADS = [1, 2, 4]
GROWTHS = [0.001, 0.002, 0.004]
TIERS = [("sales", "店10軒の売れた数の合計"), ("wholesaler", "卸が受けた注文（店10軒の注文の合計）"), ("maker", "メーカーが受けた注文（卸の注文）")]
SRC = "出典：架空の日用品の店・卸・メーカー（作成者が置いた売れ方と注文の決まりからの乱数、seed 1566）"


def r(v, k=3):
    return round(float(v), k)


def world(seed, g, lead=2):
    rng = np.random.default_rng(seed)
    D = sales(rng, RUNS, MU * (1 + g) ** np.arange(DAYS))
    so, uo = run_chain(D, n_upper=1, lead=lead)
    return {"sales": D.sum(2), "wholesaler": so.sum(2), "maker": uo[0]}


def reads(x, w):
    """直近 w 日の合計÷その前の w 日の合計−1（温まる期間の60日を使わない日だけ）。返り値は (runs, 日) の%"""
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, 1)], 1)
    t = np.arange(WARM + 2 * w - 1, DAYS)
    cur = c[:, t + 1] - c[:, t + 1 - w]
    prev = c[:, t + 1 - w] - c[:, t + 1 - 2 * w]
    return (cur / prev - 1) * 100, t


def fit_growth(x):
    """1回ごとに、温まる期間のあとの305日の log（その日の数）に直線を当てた1日の伸び（%）"""
    t = np.arange(WARM, DAYS)
    y = np.log(np.maximum(x[:, WARM:], 1.0))
    tc = t - t.mean()
    b = ((y - y.mean(1, keepdims=True)) * tc).sum(1) / (tc ** 2).sum()
    return (np.exp(b) - 1) * 100


def main():
    t0 = time.time()
    grow = world(SEED, G)
    flat = world(SEED + 1, 0.0)
    rows = []
    for w in READS:
        truth = ((1 + G) ** w - 1) * 100
        for key, label in TIERS:
            rg, _ = reads(grow[key], w)
            rf, _ = reads(flat[key], w)
            rows.append({"read_days": w, "tier": key, "truth_pct": r(truth),
                         "grow_read_mean_pct": r(rg.mean()), "grow_read_p10_pct": r(np.percentile(rg, 10)),
                         "grow_read_p90_pct": r(np.percentile(rg, 90)),
                         "grow_looks_down_pct": r((rg < 0).mean() * 100, 2),
                         "grow_outside_half_double_pct": r(((rg < truth / 2) | (rg > truth * 2)).mean() * 100, 2),
                         "flat_read_mean_pct": r(rf.mean()), "flat_read_p10_pct": r(np.percentile(rf, 10)),
                         "flat_read_p90_pct": r(np.percentile(rf, 90)),
                         "flat_looks_true_growth_pct": r((rf >= truth).mean() * 100, 2),
                         "flat_looks_half_growth_pct": r((rf >= truth / 2).mean() * 100, 2)})
    reads_df = pd.DataFrame(rows)
    reads_df.to_csv(RES / "reads.csv", index=False)

    fit = {}
    for key, _ in TIERS:
        fg = fit_growth(grow[key])
        ff = fit_growth(flat[key])
        fit[key] = {"grow_fit_mean_pct_per_day": r(fg.mean(), 4), "grow_fit_p10": r(np.percentile(fg, 10), 4),
                    "grow_fit_p90": r(np.percentile(fg, 90), 4),
                    "flat_fit_mean_pct_per_day": r(ff.mean(), 4), "flat_fit_p10": r(np.percentile(ff, 10), 4),
                    "flat_fit_p90": r(np.percentile(ff, 90), 4),
                    "grow_level_vs_sales_pct": r((grow[key][:, WARM:].mean() / grow["sales"][:, WARM:].mean() - 1) * 100),
                    "flat_level_vs_sales_pct": r((flat[key][:, WARM:].mean() / flat["sales"][:, WARM:].mean() - 1) * 100),
                    "grow_zero_days_pct": r((grow[key][:, WARM:] == 0).mean() * 100, 3)}

    # 確かめ：届くまでの日数（1・2・4日）と伸び（0.1・0.2・0.4%）を変える。4週の読み
    rob = []
    for i, lead in enumerate(LEADS):
        fl = flat if lead == 2 else world(SEED + 10 + i, 0.0, lead)
        for j, g in enumerate(GROWTHS):
            gr = grow if (lead == 2 and g == G) else world(SEED + 100 + 10 * i + j, g, lead)
            truth = ((1 + g) ** 28 - 1) * 100
            for key, _ in TIERS:
                rg, _ = reads(gr[key], 28)
                rf, _ = reads(fl[key], 28)
                rob.append({"lead_days": lead, "growth_pct_per_day": g * 100, "tier": key, "truth_28d_pct": r(truth),
                            "grow_read_p10_pct": r(np.percentile(rg, 10)), "grow_read_p90_pct": r(np.percentile(rg, 90)),
                            "grow_outside_half_double_pct": r(((rg < truth / 2) | (rg > truth * 2)).mean() * 100, 2),
                            "flat_looks_true_growth_pct": r((rf >= truth).mean() * 100, 2)})
    rob_df = pd.DataFrame(rob)
    rob_df.to_csv(RES / "robust.csv", index=False)

    def pick(w, key, col):
        return reads_df[(reads_df.read_days == w) & (reads_df.tier == key)][col].iloc[0]

    mk = rob_df[rob_df.tier == "maker"]
    main_res = {"runs": RUNS, "days_counted": DAYS - WARM, "growth_pct_per_day": G * 100,
                "truth_7d_pct": r(((1 + G) ** 7 - 1) * 100), "truth_28d_pct": r(((1 + G) ** 28 - 1) * 100),
                "fit": fit,
                "maker_28d_flat_looks_true_growth_pct": pick(28, "maker", "flat_looks_true_growth_pct"),
                "sales_28d_flat_looks_true_growth_pct": pick(28, "sales", "flat_looks_true_growth_pct"),
                "maker_28d_grow_outside_half_double_pct": pick(28, "maker", "grow_outside_half_double_pct"),
                "sales_28d_grow_outside_half_double_pct": pick(28, "sales", "grow_outside_half_double_pct"),
                "robust_maker_flat_looks_true_growth_range_pct": [r(mk.flat_looks_true_growth_pct.min(), 2), r(mk.flat_looks_true_growth_pct.max(), 2)],
                "robust_maker_outside_half_double_range_pct": [r(mk.grow_outside_half_double_pct.min(), 2), r(mk.grow_outside_half_double_pct.max(), 2)]}
    # 9通り（届く日数×伸び）で、メーカーが受けた注文の割合が売れた数の割合より大きかった数
    gt_flat, gt_out = 0, 0
    for lead in LEADS:
        for g in GROWTHS:
            s = rob_df[(rob_df.lead_days == lead) & (rob_df.growth_pct_per_day == g * 100)]
            gt_flat += int(s[s.tier == "maker"].flat_looks_true_growth_pct.iloc[0] > s[s.tier == "sales"].flat_looks_true_growth_pct.iloc[0])
            gt_out += int(s[s.tier == "maker"].grow_outside_half_double_pct.iloc[0] > s[s.tier == "sales"].grow_outside_half_double_pct.iloc[0])
    main_res["robust_maker_gt_sales_flat_count_of_9"] = gt_flat
    # 伸びない年の振れの倍率（1557・1558 と同じ置き方なので照らす用）と、伸びる年の水準の上乗せの式の近い値
    main_res["flat_var_ratio_wholesaler"] = r((flat["wholesaler"][:, WARM:].var(1) / flat["sales"][:, WARM:].var(1)).mean())
    main_res["flat_var_ratio_maker"] = r((flat["maker"][:, WARM:].var(1) / flat["sales"][:, WARM:].var(1)).mean())
    main_res["mean_last_day_over_first_day"] = r((1 + G) ** (DAYS - 1))
    main_res["formula_level_add_per_tier_pct"] = r((2 + 1 + 1) * G * 100)
    r1m, _ = reads(grow["maker"][:1], 28)
    r1s, _ = reads(grow["sales"][:1], 28)
    main_res["run1_28d_read_min_max_maker"] = [r(r1m.min()), r(r1m.max())]
    main_res["run1_28d_read_min_max_sales"] = [r(r1s.min()), r(r1s.max())]
    main_res["robust_maker_gt_sales_outside_count_of_9"] = gt_out

    # データ：伸びる年と伸びない年の1回目
    pd.DataFrame({"day": np.arange(1, DAYS + 1),
                  "grow_sales_total": grow["sales"][0].round(2), "grow_wholesaler_received": grow["wholesaler"][0].round(2),
                  "grow_maker_received": grow["maker"][0].round(2),
                  "flat_sales_total": flat["sales"][0].round(2), "flat_wholesaler_received": flat["wholesaler"][0].round(2),
                  "flat_maker_received": flat["maker"][0].round(2)}).to_csv(DATA / "run1_daily.csv", index=False)

    # 図1：伸びる年の1回目の4週の読み
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    rs_, t = reads(grow["sales"][:1], 28)
    rm_, _ = reads(grow["maker"][:1], 28)
    rw_, _ = reads(grow["wholesaler"][:1], 28)
    ax.plot(t + 1, rm_[0], color=ORANGE, lw=1.5, label="メーカーが受けた注文")
    ax.plot(t + 1, rw_[0], color=GREEN, lw=1.0, alpha=0.8, label="卸が受けた注文")
    ax.plot(t + 1, rs_[0], color=BLUE, lw=1.6, label="店10軒の売れた数")
    tr = ((1 + G) ** 28 - 1) * 100
    ax.axhline(tr, color=INK, lw=1.0, ls="--")
    ax.text(t[0] + 2, tr + 0.4, f"本当の伸び {tr:.3f}%", fontsize=9, color=INK, zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.axhline(0, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("日（1年の中の日。読みは116日目から）")
    ax.set_ylabel("直近4週の合計÷その前の4週の合計−1（%）")
    ax.set_title("同じ年の伸びでも、上の段の注文で読むほど上下に振れる（1回目の年）")
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3)
    save(fig, "a1566_read_lines.png", SRC)

    # 図2：伸びない年に、本当の伸びと同じか上に見える日の割合
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    names = ["売れた数", "卸が受けた\n注文", "メーカーが\n受けた注文"]
    for ax, w in zip(axes, READS):
        s = reads_df[reads_df.read_days == w]
        vals = s.flat_looks_true_growth_pct.values
        ax.bar(np.arange(3), vals, color=[BLUE, GREEN, ORANGE], width=0.6)
        for xi, v in enumerate(vals):
            ax.text(xi, v + max(vals) * 0.02, f"{v:.2f}%", ha="center", fontsize=9.5)
        ax.set_xticks(np.arange(3), names)
        ax.set_ylim(0, max(vals) * 1.18)
        tr = s.truth_pct.iloc[0]
        ax.set_title(f"直近{w}日と前の{w}日の比べ\n（{tr:.3f}%以上を数えた）", fontsize=11)
        ax.set_ylabel("伸びていない年の日のうちの割合（%）")
    fig.suptitle("伸びていない年に、0.2%ずつ伸びる年と同じかそれ以上に伸びて見えた日", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1566_flat_false_days.png", SRC)

    # 図3：確かめ（4週の読み・メーカーが受けた注文）
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    xs = np.arange(len(GROWTHS))
    width = 0.26
    cols = [LIGHT, BLUE, INK]
    for k, lead in enumerate(LEADS):
        s = mk[mk.lead_days == lead]
        axes[0].bar(xs + (k - 1) * width, s.flat_looks_true_growth_pct.values, width, color=cols[k], label=f"届くまで{lead}日")
        axes[1].bar(xs + (k - 1) * width, s.grow_outside_half_double_pct.values, width, color=cols[k], label=f"届くまで{lead}日")
    sref = rob_df[(rob_df.tier == "sales") & (rob_df.lead_days == 2)]
    axes[0].plot(xs, sref.flat_looks_true_growth_pct.values, "o", color=ORANGE, label="売れた数（届くまで2日、比べ）")
    axes[1].plot(xs, sref.grow_outside_half_double_pct.values, "o", color=ORANGE, label="売れた数（届くまで2日、比べ）")
    for ax in axes:
        ax.set_xticks(xs, [f"{g * 100:.1f}%" for g in GROWTHS])
        ax.set_xlabel("本当の1日の伸び")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("日の割合（%）")
    axes[0].set_title("伸びていない年に、本当の伸び以上に見える日", fontsize=11)
    axes[1].set_title("伸びる年に、本当の伸びの半分未満か2倍超に見える日", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("メーカーが受けた注文の4週の読み：届くまでの日数と伸びを変えた確かめ", fontsize=12.5)
    fig.tight_layout()
    save(fig, "a1566_robust.png", SRC)

    with open(RES / "a1566_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(reads_df.to_string())
    print(rob_df.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
