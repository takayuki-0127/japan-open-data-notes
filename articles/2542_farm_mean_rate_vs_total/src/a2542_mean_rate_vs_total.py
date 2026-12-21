"""2542 6種の作物の「1日あたりの収穫」の平均で畑全体を見込むのと、30日の収穫の合計÷30日とで、
1日の収穫はどれだけ違うのか？（畑の回し方）

企画146の共通の場（場の種2541）。基本の畑（マス1〜4 が A … 21〜24 が F、毎日来る、上限8）で、
見込み＝6種の（収穫÷育つ日数）の平均×24マス と、実際＝30日の合計÷30 を比べる。
確かめに、60〜300日回したとき、上限24、遊ぶ人100人（共通の場の乱数、場の種2541）を数える。
基本の畑は乱数を使わない。この記事は場面の新しい乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, make_players, visits, grow, field_check, FIELD_EXPECTED, CROPS, GROW, YIELD,
                    rate_per_day, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2542）。架空の畑のゲーム（企画146の共通の場）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fo:
        ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rates = np.array([rate_per_day(i) for i in range(6)])
    est = float(rates.mean() * 24)
    b = base_field()
    total = int(b["total"][0]); act = total / 30
    b300 = base_field(days=300)
    by_crop = []
    for i in range(6):
        by_crop.append({"crop": CROPS[i], "grow_days": int(GROW[i]), "yield": int(YIELD[i]),
                        "formula_rate": float(rates[i]),
                        "total_30": int(b["by_crop"][0, i]), "rate_30": float(b["by_crop"][0, i] / (4 * 30)),
                        "rate_30_over_formula": float(b["by_crop"][0, i] / (4 * 30) / rates[i]),
                        "total_300": int(b300["by_crop"][0, i]), "rate_300": float(b300["by_crop"][0, i] / (4 * 300)),
                        "lost_tiles_30": int(b["lost"][0, i]), "plantings_30": int(b["plantings"][0, i])})
    cap24 = base_field(plant_cap=24)
    out["main"] = {"formula_rate_mean": float(rates.mean()), "formula_rates": [float(x) for x in rates],
                   "estimate_per_day": est, "total_30": total, "actual_per_day": act,
                   "estimate_over_actual_minus1": est / act - 1, "estimate_minus_actual": est - act,
                   "by_crop": by_crop,
                   "cap24_total": int(cap24["total"][0]), "cap24_per_day": float(cap24["total"][0] / 30)}
    print("main", est, act, round(time.time() - t0, 2))

    # ---- 日数を延ばす（30〜300日、30日おき） ----
    curve = []
    for d in range(30, 301, 30):
        x = base_field(days=d)
        curve.append({"days": d, "total": int(x["total"][0]), "per_day": float(x["total"][0] / d),
                      "estimate_over_actual_minus1": float(est / (x["total"][0] / d) - 1)})
    out["by_days"] = curve

    # ---- 遊ぶ人100人 ----
    P = make_players(); V = visits(P["vtype"], P["offset"])
    R = grow(P["choice"], V)
    pe = np.array([rates[P["fav"][i, :P["k"][i]]].mean() * 24 for i in range(100)])
    pa = R["total"] / 30
    m0 = P["vtype"] == 0
    pl = {"n": 100, "estimate_mean": float(pe.mean()), "actual_mean": float(pa.mean()),
          "estimate_over_actual_minus1": float(pe.mean() / pa.mean() - 1),
          "daily_type": {"n": int(m0.sum()), "estimate_mean": float(pe[m0].mean()), "actual_mean": float(pa[m0].mean()),
                         "estimate_over_actual_minus1": float(pe[m0].mean() / pa[m0].mean() - 1)},
          "every_other_day_type": {"n": int((~m0).sum()), "estimate_mean": float(pe[~m0].mean()), "actual_mean": float(pa[~m0].mean()),
                                   "estimate_over_actual_minus1": float(pe[~m0].mean() / pa[~m0].mean() - 1)},
          "players_estimate_gt_actual": int((pe > pa).sum())}
    out["players"] = pl
    print("players", round(time.time() - t0, 2))

    with open(RES / "a2542_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "by_crop.csv", by_crop)
    wcsv(RES / "by_days.csv", curve)
    wcsv(DATA / "players_estimate_actual.csv",
         [{"player": i + 1, "visit_type": int(P["vtype"][i]), "k": int(P["k"][i]),
           "estimate_per_day": float(pe[i]), "actual_per_day": float(pa[i])} for i in range(100)])
    wcsv(DATA / "base_daily_30.csv", [{"day": d + 1, "harvest": int(b["daily"][0, d])} for d in range(30)])

    # ---- 図1：作物ごとの1日あたり（式・30日・300日） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(6); w = 0.27
    ax.bar(x - w, rates, w, color=LIGHT, label="式：収穫÷育つ日数")
    ax.bar(x, [r["rate_30"] for r in by_crop], w, color=BLUE, label="30日：合計÷(4マス×30日)")
    ax.bar(x + w, [r["rate_300"] for r in by_crop], w, color=GRAY, label="300日：合計÷(4マス×300日)")
    for xi, r in zip(x, by_crop):
        ax.text(xi, r["rate_30"] + 0.02, f"{r['rate_30']:.3f}", ha="center", fontsize=7.5, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([f"{CROPS[i]}\n{GROW[i]}日・{YIELD[i]}個" for i in range(6)], fontsize=9)
    ax.set_ylabel("1マス1日あたりの収穫（個）"); ax.set_ylim(0, 1.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    ax.set_title("30日では、6種ともマスあたりの収穫が式の1日あたりより小さい", fontsize=12)
    save(fig, "a2542_rate_by_crop.png", SRC + "。基本の畑（6種×4マス）、毎日来る、上限8")

    # ---- 図2：回す日数と1日の収穫 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ds = [r["days"] for r in curve]; pdv = [r["per_day"] for r in curve]
    ax.plot(ds, pdv, "o-", color=BLUE, ms=4, label="基本の畑：合計÷日数")
    ax.axhline(est, color=ORANGE, lw=1.5, ls="--", label=f"見込み：6種の1日あたりの平均×24＝{est:.4f}")
    for r in curve:
        if r["days"] in (30, 60, 120, 300):
            ax.text(r["days"], r["per_day"] - 1.1, f"{r['per_day']:.4f}", ha="center", fontsize=8.5)
    ax.set_xlim(0, 315); ax.set_ylim(0, 21)
    ax.set_xlabel("回した日数"); ax.set_ylabel("1日の収穫（個/日）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("長く回すほど見込みに近づくが、30日では見込みが16.7% 多く出る", fontsize=12)
    save(fig, "a2542_per_day_by_days.png", SRC + "。毎日来る、上限8。縦軸は0から")

    # ---- 図3：遊ぶ人100人 ----
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(pe[m0], pa[m0], s=18, color=BLUE, label=f"毎日来る（{int(m0.sum())}人）")
    ax.scatter(pe[~m0], pa[~m0], s=18, color=ORANGE, marker="^", label=f"2日に1回来る（{int((~m0).sum())}人）")
    ax.plot([0, 26], [0, 26], color=GRAY, lw=1, ls="--")
    ax.text(13.5, 23.6, "点線：見込み＝実際", fontsize=8.5, color=GRAY)
    ax.set_xlim(0, 26); ax.set_ylim(0, 26)
    ax.set_xlabel("見込み：好きな作物の1日あたりの平均×24（個/日）"); ax.set_ylabel("実際：30日の合計÷30（個/日）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("遊ぶ人100人：100人とも見込みが実際より大きい", fontsize=11.5)
    save(fig, "a2542_players.png", SRC + "。遊ぶ人100人（乱数 seed 2541）、上限8")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
