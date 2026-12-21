"""2541 育つ日数4日で収穫4の作物と12日で収穫10の作物は、1日あたり1と0.83なのに、
植えかえの手間を入れた30日の収穫の合計はどちらが何多いのか？（畑の回し方）

企画146の共通の場（場の種2541）。C だけの24マス（4日・4個）と F だけの24マス（12日・10個）を、
毎日来る・1日に植えられる上限8マスで30日回し、合計を比べる。
作物1種の畑は乱数を使わない（作りどおりに1通りに決まる）。場面の種（2541）は遊ぶ人100人の field_check にだけ使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, field_check, FIELD_EXPECTED, GROW, YIELD, CROPS, rate_per_day, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2541）。架空の畑のゲーム（企画146の共通の場）"
C, F = 2, 5


def run(crop, **kw):
    x = base_field(np.array([crop] * 24), **kw)
    return x


def summary(x, crop, days=30):
    return {"total": int(x["total"][0]), "plantings": int(x["plantings"][0].sum()), "lost": int(x["lost"][0].sum()),
            "harvest_count": int(x["harvests"][0].sum()),
            "harvests_tile1_9_17": [int(v) for v in x["harvests"][0][[0, 8, 16]]],
            "formula_total": float(rate_per_day(crop) * 24 * days)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    c, f = run(C), run(F)
    sc, sf = summary(c, C), summary(f, F)
    # 植え付けの日（マスごとの最初の植え付けの日）：上限8で 1〜3日目
    out["main"] = {
        "C": {"grow_days": int(GROW[C]), "yield": int(YIELD[C]), "rate_per_day": float(rate_per_day(C)), **sc},
        "F": {"grow_days": int(GROW[F]), "yield": int(YIELD[F]), "rate_per_day": float(rate_per_day(F)), **sf},
        "diff_C_minus_F": sc["total"] - sf["total"],
        "C_over_F_minus1": sc["total"] / sf["total"] - 1,
        "formula_diff": sc["formula_total"] - sf["formula_total"],
        "gap_to_formula_C": sc["total"] - sc["formula_total"],
        "gap_to_formula_F": sf["total"] - sf["formula_total"],
    }
    # マス1 の取れた日（C・F）
    def harvest_days(crop, start_day):
        g = GROW[crop]; ds = []; d = start_day + g
        while d <= 30:
            ds.append(int(d)); d += g
        return ds
    out["main"]["harvest_days_C_tile1_9_17"] = [harvest_days(C, s) for s in (1, 2, 3)]
    out["main"]["harvest_days_F_tile1_9_17"] = [harvest_days(F, s) for s in (1, 2, 3)]
    print("main", sc["total"], sf["total"], round(time.time() - t0, 2))

    # ---- 確かめ ----
    rob = []
    for name, kw in [("毎日・上限8・30日（主な比べ）", {}), ("2日に1回（奇数日）", {"vtype": 1}),
                     ("2日に1回（偶数日）", {"vtype": 1, "offset": 1}),
                     ("2日に1回（奇数日）・上限24", {"vtype": 1, "plant_cap": 24}),
                     ("上限24（効かない）", {"plant_cap": 24}), ("36日", {"days": 36}), ("40日", {"days": 40})]:
        days = kw.get("days", 30)
        a, b = run(C, **kw), run(F, **kw)
        ta, tb = int(a["total"][0]), int(b["total"][0])
        rob.append({"variant": name, "days": days, "C_total": ta, "F_total": tb, "diff_C_minus_F": ta - tb,
                    "C_over_F": ta / tb, "C_formula": float(rate_per_day(C) * 24 * days),
                    "F_formula": float(rate_per_day(F) * 24 * days),
                    "C_harvests": int(a["harvests"][0].sum()), "F_harvests": int(b["harvests"][0].sum())})
    out["robust"] = rob
    # 日数を1〜48日まで延ばしたときの合計（図2・data）
    curve = []
    cl, fl = run(C, days=48), run(F, days=48)
    for d in range(1, 49):
        curve.append({"day": d, "C_cum": int(cl["cum"][0, d - 1]), "F_cum": int(fl["cum"][0, d - 1]),
                      "C_formula": float(24 * rate_per_day(C) * d), "F_formula": float(24 * rate_per_day(F) * d)})
    out["cum_check_day30"] = {"C": curve[29]["C_cum"], "F": curve[29]["F_cum"]}
    out["days_F_ge_C_1_to_48"] = [r["day"] for r in curve if r["F_cum"] >= r["C_cum"] and r["C_cum"] > 0]

    # ---- 書き出し ----
    with open(RES / "a2541_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "cum_by_day.csv", curve)
    daily = [{"day": d + 1, "C_daily": int(c["daily"][0, d]), "F_daily": int(f["daily"][0, d])} for d in range(30)]
    wcsv(DATA / "daily_30.csv", daily)

    # ---- 図1：式の見込みと30日の合計 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(2); w = 0.36
    fv = [sc["formula_total"], sf["formula_total"]]; av = [sc["total"], sf["total"]]
    ax.bar(x - w / 2, fv, w, color=LIGHT, label="式：1日あたり×24マス×30日")
    ax.bar(x + w / 2, av, w, color=[BLUE, ORANGE], label="30日回した合計")
    for xi, v in zip(x - w / 2, fv):
        ax.text(xi, v + 10, f"{v:.0f}", ha="center", fontsize=9)
    for xi, v in zip(x + w / 2, av):
        ax.text(xi, v + 10, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["C だけの24マス\n（4日・4個、1日あたり1）", "F だけの24マス\n（12日・10個、1日あたり0.83）"], fontsize=9.5)
    ax.set_ylabel("30日の収穫（個）"); ax.set_ylim(0, 820)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("C は式より80個、F は120個少なく、差は160個に広がる", fontsize=12)
    save(fig, "a2541_formula_vs_total.png", SRC + "。毎日来る、1日に植えられる上限8マス")

    # ---- 図2：累計（1〜48日目） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    dd = [r["day"] for r in curve]
    ax.step(dd, [r["C_cum"] for r in curve], where="post", color=BLUE, label="C だけの24マス")
    ax.step(dd, [r["F_cum"] for r in curve], where="post", color=ORANGE, label="F だけの24マス")
    ax.axvline(30, color=GRAY, lw=1, ls="--")
    ax.text(30.4, 60, "30日目で打ち切り", fontsize=8.5, color=GRAY)
    ax.set_xlim(0, 48); ax.set_ylim(0, None)
    ax.set_xlabel("日"); ax.set_ylabel("収穫の累計（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("F は3回目の取り入れが37〜39日目で、30日では2回しか取れない", fontsize=11.5)
    save(fig, "a2541_cum_by_day.png", SRC + "。毎日来る、上限8。31日目以後は確かめに延ばした分")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    rr = [r for r in rob if r["variant"] not in ("2日に1回（偶数日）",)]
    x = np.arange(len(rr)); w = 0.36
    ax.bar(x - w / 2, [r["C_total"] for r in rr], w, color=BLUE, label="C だけ")
    ax.bar(x + w / 2, [r["F_total"] for r in rr], w, color=ORANGE, label="F だけ")
    for xi, r in zip(x, rr):
        ax.text(xi - w / 2, r["C_total"] + 10, str(r["C_total"]), ha="center", fontsize=8.5)
        ax.text(xi + w / 2, r["F_total"] + 10, str(r["F_total"]), ha="center", fontsize=8.5)
    labs = {"毎日・上限8・30日（主な比べ）": "主な比べ\n（毎日・上限8・30日）", "2日に1回（奇数日）": "2日に1回\n（奇数日・上限8）",
            "上限24（効かない）": "上限24\n（効かない）", "2日に1回（奇数日）・上限24": "2日に1回\n（奇数日・上限24）", "36日": "36日まで", "40日": "40日まで"}
    ax.set_xticks(x); ax.set_xticklabels([labs[r["variant"]] for r in rr], fontsize=9)
    ax.set_ylabel("収穫の合計（個）"); ax.set_ylim(0, 960)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("2日に1回・上限8 では向きが入れかわり F が多いが、上限24 では C に戻る", fontsize=11.5)
    save(fig, "a2541_robust.png", SRC + "。置き方を1つずつ変えた（ほかは主な比べのまま）")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
