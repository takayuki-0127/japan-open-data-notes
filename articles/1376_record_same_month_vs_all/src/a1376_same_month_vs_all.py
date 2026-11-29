"""1376 季節のある月の数字で「その月としての過去最高」を数えると、すべての月を通した過去最高より何倍多く出るのか？（架空のデータ）

作成者が置いた架空のD店の月の売上（万円）。
売上＝1,000万円 × exp( 伸び×年目 ＋ 季節の強さ×cos(2π(月−12)/12) ＋ 0.05×振れ )。12月がいちばん高く、6月がいちばん低い。
振れは月ごとの左右対称の山の形の乱数（標準偏差1）。振れのうち同じ年の月に共通の分の割合「そろい」（基本0）を入れると、同じ年の月どうしがそろって振れる。
基本：季節の強さ0.2（12月は年の平均のおよそ1.21倍）、伸び0、そろい0、20年。
2年目以降の各月について数える。
①「その月としての過去最高」：同じ月のそれまでの年のどれよりも大きい月。
②「すべての月を通した過去最高」：1年目の1月からその前の月までのどの月よりも大きい月。
季節も伸びもないときは、①の回数の平均は 12×(1/2＋…＋1/20)、②は 1/13＋1/14＋…＋1/240（式どおり）。
確かめ：季節の強さ6通り × 伸び（0・年1%・年3%）× そろい（0・0.5）× 年数（10・20・40）の108通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1376
SRC = "架空のD店の月の売上（作成者が置いた季節・伸び・振れからの乱数、seed 1376）"
SIG, N = 0.05, 20
AMPS = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4]
GROWTHS = [0.0, 0.01, 0.03]
REPS, GRID_REPS = 10_000, 3_000


def r(x, d=4):
    return round(float(x), d)


def make(rng, reps, n, amp, g, rho):
    m = np.arange(1, 13)
    season = amp * np.cos(2 * np.pi * (m - 12) / 12)
    yr = np.arange(n)[:, None]
    e = np.sqrt(1 - rho) * rng.normal(0, 1, (reps, n, 12)) + np.sqrt(rho) * rng.normal(0, 1, (reps, n, 1))
    return 1000 * np.exp(g * yr + season[None, :] + SIG * e)  # (回, 年, 月)


def count(v):
    reps, n, _ = v.shape
    prev_same = np.maximum.accumulate(v, axis=1)[:, :-1, :]
    same = v[:, 1:, :] > prev_same  # (回, 年-1, 月)
    flat = v.reshape(reps, n * 12)
    prev_all = np.maximum.accumulate(flat, axis=1)[:, :-1]
    allm = (flat[:, 1:] > prev_all)[:, 11:].reshape(reps, n - 1, 12)
    return same, allm


def summarize(v):
    same, allm = count(v)
    a = same.sum((1, 2))
    b = allm.sum((1, 2))
    return {
        "same_month_records": a.mean(), "all_month_records": b.mean(), "ratio": a.mean() / b.mean(),
        "same_month_per_year": a.mean() / (v.shape[1] - 1),
        "p_year_has_same_month_record": same.any(2).mean(),
        "p_last_year_has_same_month_record": same[:, -1, :].any(1).mean(),
        "p_no_all_month_record": (b == 0).mean(),
        "share_all_month_in_dec": allm[:, :, 11].sum() / max(allm.sum(), 1),
    }, same, allm


def harm(n, start=1):
    return sum(1 / k for k in range(start, n + 1))


def fm(n):
    a = 12 * harm(n, 2)
    b = harm(12 * n, 13)
    return {"same_month_records": a, "all_month_records": b, "ratio": a / b,
            "p_last_year_has_same_month_record": 1 - (1 - 1 / n) ** 12}


def rr(s):
    return {k: (r(v, 4) if not k.startswith("p_") and not k.startswith("share") else r(v, 5)) for k, v in s.items()}


def main():
    t0 = time.time()
    f20 = fm(N)
    # 1 季節の強さごと（伸び0・そろい0・20年）
    rows, month_rows, raw = [], [], {}
    for i, amp in enumerate(AMPS):
        v = make(np.random.default_rng([SEED, 1, i]), REPS, N, amp, 0.0, 0.0)
        s, same, allm = summarize(v)
        raw[amp] = s
        rows.append({"season_amp": amp, "dec_vs_year_mean": r(np.exp(amp) / np.exp(amp * np.cos(2 * np.pi * (np.arange(1, 13) - 12) / 12)).mean(), 4), **rr(s)})
        sh = allm.sum((0, 1)) / allm.sum()
        sh_same = same.sum((0, 1)) / same.sum()
        for mo in range(12):
            month_rows.append({"season_amp": amp, "month": mo + 1, "share_of_all_month_records": r(sh[mo], 5),
                               "share_of_same_month_records": r(sh_same[mo], 5)})
        if amp == 0.2:
            k = 50
            pd.DataFrame({"rep": np.repeat(np.arange(1, k + 1), N * 12),
                          "year": np.tile(np.repeat(np.arange(1, N + 1), 12), k),
                          "month": np.tile(np.arange(1, 13), N * k),
                          "sales_man_yen": np.round(v[:k].ravel(), 2)}).to_csv(DATA / "store_monthly_50.csv", index=False)
    by_amp = pd.DataFrame(rows)
    by_amp.to_csv(RES / "by_season.csv", index=False)
    pd.DataFrame(month_rows).to_csv(RES / "by_month.csv", index=False)

    # 2 伸びごと（季節0.2・そろい0・20年）
    grows = []
    for i, g in enumerate(GROWTHS):
        v = make(np.random.default_rng([SEED, 2, i]), REPS, N, 0.2, g, 0.0)
        s, _, _ = summarize(v)
        grows.append({"growth_per_year": g, **rr(s)})
    by_growth = pd.DataFrame(grows)
    by_growth.to_csv(RES / "by_growth.csv", index=False)

    # 3 確かめ：108通り
    grid = []
    gi = 0
    for n in [10, 20, 40]:
        for rho in [0.0, 0.5]:
            for g in GROWTHS:
                for amp in AMPS:
                    gi += 1
                    v = make(np.random.default_rng([SEED, 3, gi]), GRID_REPS, n, amp, g, rho)
                    s, _, _ = summarize(v)
                    grid.append({"years": n, "same_year_share": rho, "growth_per_year": g, "season_amp": amp, **rr(s)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    form_rows = []
    for n in [10, 20, 40]:
        f = fm(n)
        sub = grid[(grid.years == n) & (grid.growth_per_year == 0) & (grid.season_amp == 0) & (grid.same_year_share == 0)].iloc[0]
        form_rows.append({"years": n, **{f"formula_{k}": r(v, 4) for k, v in f.items()},
                          "sim_same": float(sub.same_month_records), "sim_all": float(sub.all_month_records),
                          "sim_ratio": float(sub.ratio)})
    out = {
        "setting": {"sigma": SIG, "years": N, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED},
        "formula_no_season_no_growth_20y": {k: r(v, 4) for k, v in f20.items()},
        "formula_check_by_years": form_rows,
        "formula_check_max_abs_diff": {"same": r(max(abs(x["sim_same"] - x["formula_same_month_records"]) for x in form_rows), 4),
                                       "all": r(max(abs(x["sim_all"] - x["formula_all_month_records"]) for x in form_rows), 4)},
        "by_season": rows,
        "by_growth": grows,
        "grid_summary": {
            "ratio_min": r(grid.ratio.min()), "ratio_max": r(grid.ratio.max()),
            "ratio_min_cell": grid.loc[grid.ratio.idxmin(), ["years", "same_year_share", "growth_per_year", "season_amp"]].to_dict(),
            "ratio_max_cell": grid.loc[grid.ratio.idxmax(), ["years", "same_year_share", "growth_per_year", "season_amp"]].to_dict(),
            "ratio_20y_by_growth": grid[(grid.years == 20) & (grid.same_year_share == 0)].groupby("growth_per_year").ratio.agg(["min", "max"]).round(4).reset_index().to_dict(orient="records"),
            "same_year_share_05_vs_0_20y_base": {
                "share0": rr(dict(grid[(grid.years == 20) & (grid.same_year_share == 0) & (grid.growth_per_year == 0) & (grid.season_amp == 0.2)].iloc[0][["same_month_records", "ratio", "p_year_has_same_month_record"]])),
                "share05": rr(dict(grid[(grid.years == 20) & (grid.same_year_share == 0.5) & (grid.growth_per_year == 0) & (grid.season_amp == 0.2)].iloc[0][["same_month_records", "ratio", "p_year_has_same_month_record"]])),
            },
            "cells_ratio_over_5": int((grid.ratio > 5).sum()), "cells": int(len(grid)),
        },
    }
    with open(RES / "a1376_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：季節の強さごとの①②
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xs = np.arange(len(AMPS))
    w = 0.38
    ax.bar(xs - w / 2, by_amp.same_month_records, w, color=BLUE, label="①その月としての過去最高")
    ax.bar(xs + w / 2, by_amp.all_month_records, w, color=ORANGE, label="②すべての月を通した過去最高")
    for i, row in by_amp.iterrows():
        ax.text(i - w / 2, row.same_month_records + 0.4, f"{row.same_month_records:.4f}", ha="center", va="bottom", fontsize=6.8, color=BLUE)
        ax.text(i + w / 2, row.all_month_records + 0.4, f"{row.all_month_records:.4f}", ha="center", va="bottom", fontsize=6.8, color=ORANGE)
        ax.text(i, 37, f"{row.ratio:.4f}倍", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(xs, [f"{a:g}\n（12月{d:.4f}倍）" for a, d in zip(AMPS, by_amp.dec_vs_year_mean)], fontsize=8)
    ax.set_xlabel("季節の強さ（括弧は12月÷年の平均）")
    ax.set_ylabel("2〜20年目の回数（平均）")
    ax.set_ylim(0, 46)
    ax.set_title(f"季節の強さを変えても、①は②の{by_amp.ratio.min():.4f}〜{by_amp.ratio.max():.4f}倍出た（上の数字が①÷②）", fontsize=11.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "a1376_by_season.png", SRC + "。伸び0、20年、各1万回")

    # 図2：②がどの月に出たか
    bm = pd.DataFrame(month_rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    w = 0.27
    for j, (amp, c) in enumerate([(0.0, GRAY), (0.05, LIGHT), (0.2, ORANGE)]):
        sub = bm[bm.season_amp == amp]
        ax.bar(np.arange(12) + (j - 1) * w, sub.share_of_all_month_records * 100, w, color=c, label=f"季節の強さ{amp:g}")
    ax.set_xticks(range(12), [f"{m}月" for m in range(1, 13)], fontsize=9)
    ax.set_ylabel("②のうちその月だった割合（%）")
    ax.set_ylim(0, 100)
    ax.set_title("季節があると、②はほとんど12月とその前後に限られた")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1376_by_month.png", SRC + "。伸び0、20年、各1万回")

    # 図3：108通りの①÷②
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.7), sharey=True)
    for ax, n in zip(axes, [10, 20, 40]):
        for g, c in zip(GROWTHS, [BLUE, GREEN, ORANGE]):
            for rho, ls, mk in [(0.0, "-", "o"), (0.5, "--", "s")]:
                sub = grid[(grid.years == n) & (grid.growth_per_year == g) & (grid.same_year_share == rho)]
                ax.plot(range(len(AMPS)), sub.ratio, color=c, ls=ls, marker=mk, ms=3.5, lw=1,
                        label=f"伸び{g * 100:g}%・そろい{rho:g}")
        ax.set_xticks(range(len(AMPS)), [f"{a:g}" for a in AMPS], fontsize=8)
        ax.set_title(f"{n}年", fontsize=10)
        ax.set_ylim(0, 13)
        ax.set_xlabel("季節の強さ", fontsize=9)
    axes[0].set_ylabel("①÷②（倍）")
    axes[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("伸びがあると①÷②は小さくなり、季節が強いほど大きくなった", fontsize=12, y=1.04)
    save(fig, "a1376_grid.png", SRC + "。108通り、各3,000回。そろいは振れのうち同じ年の月に共通の分の割合", y=-0.03)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
