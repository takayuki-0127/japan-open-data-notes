"""2546 30日で季節が切りかわって育ちかけの作物がなくなるとき、育つ日数12日の作物を最後に植えてよいのは何日目で、
それより後に植えた分は収穫の何%を失うのか？（畑の回し方）

企画146の共通の場（場の種2541）。季節の切りかわり＝30日目の終わり（共通の場の打ち切りと同じ）。
主は F だけの24マス（毎日来る・上限8・30日、乱数なし）。最後に植えてよい日＝30−12＝18日目（式どおり）。
失う割合は2つの物差しで数える：
 (a) 植えた分の見込み（植えた回数×10個）のうち、取れずに終わった割合
 (b) 19日目以後の植えかえ（各マスの3回目）を C に切りかえた畑と比べた、30日の合計の減り
確かめ：18日目で植えるのを止める、遊ぶ人100人（共通の場、場の種2541）、6種の最後に植えてよい日。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, grow, plan_choice, visits, make_players, field_check, FIELD_EXPECTED,
                    CROPS, GROW, YIELD, DAYS, TILES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2546
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
F, C = 5, 2


def plantings_per_day(choice, vis, **kw):
    """日ごとの植えた回数（作物ごと）：d 日目で打ち切った畑の植えた回数の差"""
    cum = []
    for d in range(1, DAYS + 1):
        cum.append(grow(choice, vis[:, :d], days=d, **kw)["plantings"][0])
    cum = np.array(cum)
    return np.diff(np.vstack([np.zeros(7, int), cum]), axis=0)


def summary(r, c):
    pl = int(r["plantings"][0, c]); lo = int(r["lost"][0, c])
    return {"total": int(r["total"][0]), "plantings": pl, "lost": lo,
            "expected_yield": pl * int(YIELD[c]), "lost_yield": lo * int(YIELD[c]),
            "lost_share_pct": 100 * lo / pl if pl else None}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    vis1 = visits([0], [0], DAYS)

    # ---- 主：F だけの24マス ----
    chF = plan_choice([F] * TILES)
    rF = grow(chF, vis1)
    sF = summary(rF, F)
    pdF = plantings_per_day(chF, vis1)
    plant_days_F = [d + 1 for d in range(DAYS) if pdF[d, F] > 0]
    # (b) 各マスの3回目からの植え付けを C に切りかえる
    chS = chF.copy(); chS[:, :, 2:] = C
    rS = grow(chS, vis1)
    pdS = plantings_per_day(chS, vis1)
    # 3回目の植え付けの日（F だけの畑で、各マスの3回目）
    third_days = sorted(set(d + 1 for d in range(DAYS) if pdS[d, C] > 0))
    # 18日目で植えるのを止める
    rStop = grow(chF, vis1, last_plant_day=DAYS - GROW[F])
    out["main"] = {
        "last_ok_day_F": int(DAYS - GROW[F]),
        "F_only": {**sF, "plant_days": plant_days_F,
                   "plantings_by_day": [int(x) for x in pdF[:, F]],
                   "harvests_per_tile": [int(x) for x in rF["harvests"][0]],
                   "daily": [int(x) for x in rF["daily"][0]]},
        "lost_share_of_expected_pct": 100 * sF["lost_yield"] / sF["expected_yield"],
        "switch_to_C_from_3rd": {"total": int(rS["total"][0]),
                                 "by_crop": [int(x) for x in rS["by_crop"][0, :6]],
                                 "plantings": [int(x) for x in rS["plantings"][0, :6]],
                                 "lost": [int(x) for x in rS["lost"][0, :6]],
                                 "third_plant_days": third_days,
                                 "daily": [int(x) for x in rS["daily"][0]]},
        "F_total_below_switch_pct": 100 * (1 - rF["total"][0] / rS["total"][0]),
        "switch_minus_F": int(rS["total"][0] - rF["total"][0]),
        "stop_after_18": {"total": int(rStop["total"][0]), "plantings": int(rStop["plantings"][0].sum()),
                          "lost": int(rStop["lost"][0].sum())},
    }

    # ---- 確かめ：6種それぞれ1種だけの畑（最後に植えてよい日と失う割合） ----
    crops = []
    for c in range(6):
        r = grow(plan_choice([c] * TILES), vis1)
        s = summary(r, c)
        crops.append({"crop": CROPS[c], "grow_days": int(GROW[c]), "yield": int(YIELD[c]),
                      "last_ok_day": int(DAYS - GROW[c]), **s})
    out["single_crop"] = crops

    # ---- 確かめ：遊ぶ人100人（共通の場） ----
    P = make_players()
    rp = grow(P["choice"], visits(P["vtype"], P["offset"]))
    pl = rp["plantings"][:, :6].sum(axis=0); lo = rp["lost"][:, :6].sum(axis=0)
    players = [{"crop": CROPS[c], "plantings": int(pl[c]), "lost": int(lo[c]),
                "lost_share_pct": 100 * lo[c] / pl[c]} for c in range(6)]
    out["players"] = {"by_crop": players, "plantings_all": int(pl.sum()), "lost_all": int(lo.sum()),
                      "lost_share_all_pct": 100 * lo.sum() / pl.sum(),
                      "F_lost_share_pct": 100 * lo[F] / pl[F]}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "single_crop.csv", crops)
    wcsv(RES / "players_by_crop.csv", players)
    wcsv(DATA / "daily_F_vs_switch.csv",
         [{"day": d + 1, "F_plantings": int(pdF[d, F]), "F_daily": int(rF["daily"][0, d]),
           "switch_plantings_F": int(pdS[d, F]), "switch_plantings_C": int(pdS[d, C]),
           "switch_daily": int(rS["daily"][0, d])} for d in range(DAYS)])

    # ---- 図1：F だけの畑の植えた日・取った日 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True)
    d = np.arange(1, DAYS + 1)
    last = DAYS - GROW[F]
    cols = [BLUE if dd <= last else ORANGE for dd in d]
    axes[0].bar(d, pdF[:, F], color=cols, width=0.7)
    axes[0].axvline(last + 0.5, color=INK, lw=0.9, ls="--")
    axes[0].text(last + 0.7, 5.0, f"{last}日目より後に植えた分は\n30日目までに取れない", fontsize=8.5, color=INK, va="top")
    axes[0].set_ylabel("植えたマス"); axes[0].set_ylim(0, 9)
    axes[0].set_title("F だけの24マス：3回目の植え付け（25〜27日目）は全部取れずに終わる", fontsize=12)
    axes[1].bar(d, rF["daily"][0], color=GRAY, width=0.7)
    axes[1].set_ylabel("取った個数"); axes[1].set_xlabel("日")
    axes[1].set_xlim(0.3, DAYS + 0.7); axes[1].set_ylim(0, max(rF["daily"][0]) * 1.2)
    save(fig, f"a{NO}_F_timeline.png", SRC + "。F だけの24マス・毎日来る・1日に植えるのは8マスまで・30日目の終わりで打ち切り")

    # ---- 図2：F を植え続けるか、3回目を C に切りかえるか ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(d, rF["cum"][0], color=ORANGE, lw=4.5, label=f"F を植え続ける　30日で{int(rF['total'][0])}個")
    ax.plot(d, rS["cum"][0], color=BLUE, lw=2, label=f"19日目以後（3回目）を C に切りかえる　{int(rS['total'][0])}個")
    ax.axvline(last + 0.5, color=GRAY, lw=0.8, ls=":")
    ax.set_xlim(1, DAYS); ax.set_ylim(0, None)
    ax.set_xlabel("日"); ax.set_ylabel("収穫の累計（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("3回目を C に切りかえた畑は、29日目と30日目に64個多く取れる")
    save(fig, f"a{NO}_switch_cum.png", SRC + "。24マス・毎日来る・上限8")

    # ---- 図3：作物ごとの、取れずに終わった植え付けの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(6)
    v1 = [c["lost_share_pct"] for c in crops]
    v2 = [p["lost_share_pct"] for p in players]
    ax.bar(x - 0.2, v1, width=0.38, color=BLUE, label="その作物だけの24マス（毎日来る）")
    ax.bar(x + 0.2, v2, width=0.38, color=LIGHT, label="遊ぶ人100人の植え付け")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - 0.2, a + 0.6, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, b + 0.6, f"{b:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{c['crop']}（{c['grow_days']}日）\n最後に植えて\nよい日 {c['last_ok_day']}日目" for c in crops], fontsize=8.5)
    ax.set_ylabel("植えた回数のうち取れずに終わった割合（%）"); ax.set_ylim(0, max(v1 + v2) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("育つ日数が長い作物ほど、取れずに終わる植え付けの割合が大きい")
    save(fig, f"a{NO}_lost_by_crop.png", SRC + "。遊ぶ人100人は企画146の共通の場（乱数 seed 2541）")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
