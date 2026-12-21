"""2549 作り手が育つ日数を2日縮めると、毎日来る人の1日あたりの収穫は何%増え、
2日に1回来る人ではどれだけしか増えないのか？（畑の回し方）

企画146の共通の場（場の種2541）。基本の畑（24マス、マス1〜4 が A … 21〜24 が F）で、6種とも育つ日数を
2日縮める（最短1日）。毎日来る人と2日に1回（奇数日）来る人で、30日の合計と1日あたり（合計÷30）を比べる。
1日に植えられる上限は24（効かない）にして、取り遅れの分だけを見る（上限8 の値は確かめ）。
基本の畑・作物1種の畑は乱数を使わない（作りどおりに1通りに決まる）。遊ぶ人100人は場の種2541。
場面の種（2549）は使っていない（新しい乱数は要らない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, grow, make_players, visits, field_check, FIELD_EXPECTED, GROW, YIELD, CROPS, BASE_PLAN,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2549）。架空の畑のゲーム（企画146の共通の場）"
G2 = np.maximum(GROW - 2, 1)          # 2日縮めた育つ日数（最短1日）。G（番号6）は使わない
VT = {"daily": (0, 0), "odd": (1, 0), "even": (1, 1)}
VT_JA = {"daily": "毎日来る", "odd": "2日に1回（奇数日）", "even": "2日に1回（偶数日）"}


def tot(x):
    return int(x["total"][0])


def pair(plan=BASE_PLAN, vt="daily", cap=24):
    v, o = VT[vt]
    a = base_field(np.asarray(plan), vtype=v, offset=o, plant_cap=cap)
    b = base_field(np.asarray(plan), vtype=v, offset=o, plant_cap=cap, grow_days=G2)
    return a, b


def cmp_row(a, b):
    return {"before": tot(a), "after": tot(b), "before_per_day": tot(a) / DAYS, "after_per_day": tot(b) / DAYS,
            "gain_pct": 100 * (tot(b) / tot(a) - 1),
            "plantings_before": int(a["plantings"][0].sum()), "plantings_after": int(b["plantings"][0].sum()),
            "late_before": float(a["late"][0]), "late_after": float(b["late"][0]),
            "lost_before": int(a["lost"][0].sum()), "lost_after": int(b["lost"][0].sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["grow_before"] = {CROPS[c]: int(GROW[c]) for c in range(6)}
    out["grow_after"] = {CROPS[c]: int(G2[c]) for c in range(6)}

    # ---- 主な比べ：基本の畑、上限24 ----
    main = {}
    runs = {}
    for vt in ("daily", "odd"):
        a, b = pair(vt=vt, cap=24)
        runs[vt] = (a, b)
        r = cmp_row(a, b)
        r["by_crop_before"] = [int(x) for x in a["by_crop"][0][:6]]
        r["by_crop_after"] = [int(x) for x in b["by_crop"][0][:6]]
        main[vt] = r
    main["gain_pct_gap_daily_minus_odd"] = main["daily"]["gain_pct"] - main["odd"]["gain_pct"]
    main["odd_gain_share_of_daily_gain"] = main["odd"]["gain_pct"] / main["daily"]["gain_pct"]
    out["main"] = main

    # ---- 作物1種ずつ（24マス、上限24） ----
    by_crop = []
    for c in range(6):
        row = {"crop": CROPS[c], "grow_before": int(GROW[c]), "grow_after": int(G2[c]), "yield": int(YIELD[c]),
               "formula_ratio_g_over_g2": float(GROW[c] / G2[c])}
        for vt in ("daily", "odd"):
            a, b = pair([c] * 24, vt=vt, cap=24)
            row[f"{vt}_before"] = tot(a); row[f"{vt}_after"] = tot(b)
            row[f"{vt}_gain_pct"] = 100 * (tot(b) / tot(a) - 1)
            row[f"{vt}_harvests_tile1_before"] = int(a["harvests"][0][0])
            row[f"{vt}_harvests_tile1_after"] = int(b["harvests"][0][0])
            row[f"{vt}_late_after"] = float(b["late"][0])
        by_crop.append(row)
    out["by_crop_cap24"] = by_crop

    # ---- 確かめ：上限8、偶数日に来る人 ----
    rob = []
    for vt in ("daily", "odd"):
        rob.append({"variant": f"基本の畑・上限24・{VT_JA[vt]}（主な比べ）", **{k: v for k, v in main[vt].items() if not k.startswith("by_crop")}})
    a, b = pair(vt="even", cap=24)
    rob.append({"variant": f"基本の畑・上限24・{VT_JA['even']}", **cmp_row(a, b)})
    cap8 = {}
    for vt in ("daily", "odd"):
        a, b = pair(vt=vt, cap=8)
        rob.append({"variant": f"基本の畑・上限8・{VT_JA[vt]}", **cmp_row(a, b)})
        cap8[vt] = {"by_crop_before": [int(x) for x in a["by_crop"][0][:6]], "by_crop_after": [int(x) for x in b["by_crop"][0][:6]],
                    "plantings_by_crop_before": [int(x) for x in a["plantings"][0][:6]],
                    "plantings_by_crop_after": [int(x) for x in b["plantings"][0][:6]]}
    out["robust"] = rob
    out["cap8_by_crop"] = cap8

    # ---- 確かめ：遊ぶ人100人（上限24） ----
    P = make_players()
    V = visits(P["vtype"], P["offset"])
    A = grow(P["choice"], V, plant_cap=24)
    B = grow(P["choice"], V, plant_cap=24, grow_days=G2)
    m0 = P["vtype"] == 0
    pl = {}
    for nm, m in (("daily", m0), ("two_day", ~m0)):
        pl[nm] = {"n": int(m.sum()), "mean_before": float(A["total"][m].mean()), "mean_after": float(B["total"][m].mean()),
                  "gain_pct_of_means": float(100 * (B["total"][m].mean() / A["total"][m].mean() - 1)),
                  "gain_pct_median_per_player": float(np.median(100 * (B["total"][m] / A["total"][m] - 1)))}
    # 上限8 の100人も並べる
    A8 = grow(P["choice"], V, plant_cap=8)
    B8 = grow(P["choice"], V, plant_cap=8, grow_days=G2)
    for nm, m in (("daily", m0), ("two_day", ~m0)):
        pl[nm]["cap8_gain_pct_of_means"] = float(100 * (B8["total"][m].mean() / A8["total"][m].mean() - 1))
    out["players_cap24"] = pl
    print("calc", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2549_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_crop_cap24.csv", by_crop)
    days_rows = []
    for d in range(DAYS):
        days_rows.append({"day": d + 1,
                          "daily_before": int(runs["daily"][0]["daily"][0, d]), "daily_after": int(runs["daily"][1]["daily"][0, d]),
                          "odd_before": int(runs["odd"][0]["daily"][0, d]), "odd_after": int(runs["odd"][1]["daily"][0, d])})
    wcsv(DATA / "harvest_by_day.csv", days_rows)
    wcsv(DATA / "players_cap24.csv", [{"player": i + 1, "visit_type": int(P["vtype"][i]),
                                       "total_before": int(A["total"][i]), "total_after": int(B["total"][i])} for i in range(100)])

    # ---- 図1：基本の畑の1日あたり、縮める前と後 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs = np.arange(2)
    bef = [main["daily"]["before_per_day"], main["odd"]["before_per_day"]]
    aft = [main["daily"]["after_per_day"], main["odd"]["after_per_day"]]
    w = 0.36
    ax.bar(xs - w / 2, bef, w, color=LIGHT, label="育つ日数そのまま")
    ax.bar(xs + w / 2, aft, w, color=BLUE, label="6種とも2日縮める")
    for i in range(2):
        ax.text(xs[i] - w / 2, bef[i] + 0.4, f"{bef[i]:.2f}", ha="center", fontsize=9)
        ax.text(xs[i] + w / 2, aft[i] + 0.4, f"{aft[i]:.2f}", ha="center", fontsize=9)
        g = [main["daily"]["gain_pct"], main["odd"]["gain_pct"]][i]
        ax.text(xs[i], max(aft[i], bef[i]) + 3.2, f"+{g:.2f}%", ha="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(["毎日来る", "2日に1回来る（奇数日）"])
    ax.set_ylabel("1日あたりの収穫（30日の合計÷30、個）")
    ax.set_ylim(0, max(aft) * 1.25)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("基本の畑で育つ日数を2日縮めたときの1日あたり")
    save(fig, "a2549_before_after.png", SRC + "。基本の畑、1日に植えられる上限24（効かない）")

    # ---- 図2：作物1種ずつの増え方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    xs = np.arange(6)
    d = [r["daily_gain_pct"] for r in by_crop]; o = [r["odd_gain_pct"] for r in by_crop]
    fm = [100 * (r["formula_ratio_g_over_g2"] - 1) for r in by_crop]
    ax.bar(xs - w / 2, d, w, color=BLUE, label="毎日来る")
    ax.bar(xs + w / 2, o, w, color=ORANGE, label="2日に1回来る（奇数日）")
    ax.scatter(xs, fm, marker="_", s=500, color=INK, zorder=3, label="式：育つ日数÷縮めた日数−1")
    for i in range(6):
        ax.text(xs[i] - w / 2, d[i] + 4, f"{d[i]:.0f}", ha="center", fontsize=8)
        ax.text(xs[i] + w / 2, o[i] + 4, f"{o[i]:.0f}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['crop']}\n{r['grow_before']}→{r['grow_after']}日" for r in by_crop])
    ax.set_ylabel("30日の合計の増え（%）"); ax.set_ylim(0, max(d + fm) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("作物1種だけの24マスで、2日縮めたときの増え")
    save(fig, "a2549_by_crop.png", SRC + "。作物1種の24マス、上限24。数字は増えの%")

    # ---- 図3：上限8・遊ぶ人100人 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labs = ["基本の畑\n上限24（主）", "基本の畑\n上限8", "遊ぶ人100人\n上限24", "遊ぶ人100人\n上限8"]
    dv = [main["daily"]["gain_pct"], rob[3]["gain_pct"], pl["daily"]["gain_pct_of_means"], pl["daily"]["cap8_gain_pct_of_means"]]
    ov = [main["odd"]["gain_pct"], rob[4]["gain_pct"], pl["two_day"]["gain_pct_of_means"], pl["two_day"]["cap8_gain_pct_of_means"]]
    xs = np.arange(4)
    ax.bar(xs - w / 2, dv, w, color=BLUE, label="毎日来る")
    ax.bar(xs + w / 2, ov, w, color=ORANGE, label="2日に1回来る")
    for i in range(4):
        for xx, vv in ((xs[i] - w / 2, dv[i]), (xs[i] + w / 2, ov[i])):
            ax.text(xx, vv + (3 if vv >= 0 else -3), f"{vv:+.1f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("30日の合計の増え（%）"); ax.set_ylim(min(dv + ov) - 15, max(dv + ov) * 1.18)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("上限8マスの基本の畑では、縮めると合計が減る")
    save(fig, "a2549_cap_and_players.png", SRC + "。遊ぶ人100人は場の種2541、平均どうしの比。2日に1回は奇数日・偶数日の人を合わせた")
    print("sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
