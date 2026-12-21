"""2544 2日に1回来る遊ぶ人は、育つ日数3日の作物で取り遅れの日が何日出て、
30日の収穫は毎日来る人の何割になるのか？（畑の回し方）

企画146の共通の場（場の種2541）。B（3日・2個）だけの24マスを、毎日来る人と2日に1回（奇数日）来る人で回す。
上限は24（効かない）にして、取り遅れの分だけを見る（上限8 は確かめ）。
取り遅れの日＝取れる日から取った日までの日数（マス×日）。
作物1種の畑は乱数を使わない（作りどおりに1通りに決まる）。遊ぶ人100人は共通の場の乱数（場の種2541）。
この記事は場面の新しい乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, make_players, visits, grow, field_check, FIELD_EXPECTED, CROPS, GROW, YIELD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2544）。架空の畑のゲーム（企画146の共通の場）"
B = 1


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fo:
        ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def pair(crop, cap, offset=0):
    a = base_field(np.array([crop] * 24), plant_cap=cap)
    b = base_field(np.array([crop] * 24), vtype=1, offset=offset, plant_cap=cap)
    return a, b


def row(a, b):
    ta, tb = int(a["total"][0]), int(b["total"][0])
    return {"daily_total": ta, "alt_total": tb, "alt_over_daily": tb / ta,
            "daily_late_tile_days": int(a["late"][0]), "alt_late_tile_days": int(b["late"][0]),
            "alt_late_per_tile": float(b["late"][0] / 24), "alt_late_n": int(b["late_n"][0]),
            "daily_harvests": int(a["harvests"][0].sum()), "alt_harvests": int(b["harvests"][0].sum()),
            "daily_plantings": int(a["plantings"][0].sum()), "alt_plantings": int(b["plantings"][0].sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    a, b = pair(B, 24)
    m = row(a, b)
    hd = lambda x: [int(d + 1) for d in range(30) if x["daily"][0, d] > 0]
    m.update({"daily_harvest_days": hd(a), "alt_harvest_days": hd(b),
              "daily_harvests_tile1": int(a["harvests"][0, 0]), "alt_harvests_tile1": int(b["harvests"][0, 0]),
              "formula_ratio": 7 / 9})
    ae = base_field(np.array([B] * 24), vtype=1, offset=1, plant_cap=24)
    m["alt_even_total"] = int(ae["total"][0]); m["alt_even_late_tile_days"] = int(ae["late"][0])
    m["alt_even_harvest_days"] = hd(ae)
    out["main"] = m
    print("main", m["daily_total"], m["alt_total"], m["alt_late_tile_days"])

    caps = []
    for cap in (8, 12, 16, 24):
        x, y = pair(B, cap)
        caps.append({"plant_cap": cap, **row(x, y)})
    crops = []
    for c in range(6):
        x, y = pair(c, 24)
        crops.append({"crop": CROPS[c], "grow_days": int(GROW[c]), "yield": int(YIELD[c]), **row(x, y)})
    out["by_cap"] = caps
    out["by_crop_cap24"] = crops

    # 遊ぶ人100人（共通の場：上限8）と、同じ人で上限24
    P = make_players(); V = visits(P["vtype"], P["offset"])
    m0 = P["vtype"] == 0
    pl = {}
    for cap in (8, 24):
        R = grow(P["choice"], V, plant_cap=cap)
        pl[f"cap{cap}"] = {"daily_type_late_mean": float(R["late"][m0].mean()), "alt_type_late_mean": float(R["late"][~m0].mean()),
                           "all_late_mean": float(R["late"].mean()),
                           "daily_type_total_mean": float(R["total"][m0].mean()), "alt_type_total_mean": float(R["total"][~m0].mean()),
                           "alt_over_daily_total_mean": float(R["total"][~m0].mean() / R["total"][m0].mean()),
                           "alt_type_late_max": int(R["late"][~m0].max()), "alt_type_late_min": int(R["late"][~m0].min())}
        if cap == 8:
            late8 = R["late"]
    pl["n_daily_type"] = int(m0.sum()); pl["n_alt_type"] = int((~m0).sum())
    out["players"] = pl

    with open(RES / "a2544_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "by_cap.csv", caps)
    wcsv(RES / "by_crop_cap24.csv", crops)
    wcsv(DATA / "daily_B_cap24.csv", [{"day": d + 1, "daily_visit": int(a["daily"][0, d]), "alt_visit_odd": int(b["daily"][0, d])} for d in range(30)])
    wcsv(DATA / "players_late_cap8.csv", [{"player": i + 1, "visit_type": int(P["vtype"][i]), "late_tile_days": int(late8[i])} for i in range(100)])

    # ---- 図1：日ごとの収穫 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.0), sharex=True)
    dd = np.arange(1, 31)
    for ax, x, col, lab in [(axes[0], a, BLUE, f"毎日来る：取る日は {', '.join(map(str, m['daily_harvest_days'][:3]))}…（3日ごと、9回）、合計{m['daily_total']}個"),
                            (axes[1], b, ORANGE, f"2日に1回（奇数日）：{', '.join(map(str, m['alt_harvest_days'][:3]))}…（4日ごと、7回）、合計{m['alt_total']}個")]:
        ax.bar(dd, x["daily"][0], color=col, width=0.8)
        ax.set_ylim(0, 58); ax.set_ylabel("収穫（個）")
        ax.set_title(lab, fontsize=10, loc="left")
    axes[1].set_xlabel("日"); axes[1].set_xticks([1, 5, 10, 15, 20, 25, 30])
    fig.suptitle("育つ日数3日の B：2日に1回では取れる日の次の日に取るので4日ごとになる", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "a2544_daily_harvest.png", SRC + "。B だけの24マス、上限24（効かない）")

    # ---- 図2：作物ごと（上限24） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(6)
    v = [r["alt_over_daily"] for r in crops]
    ax.bar(x, v, color=[ORANGE if r["alt_late_tile_days"] > 0 else LIGHT for r in crops], width=0.6)
    for xi, r in zip(x, crops):
        ax.text(xi, r["alt_over_daily"] + 0.02, f"{r['alt_over_daily']:.4f}\n取り遅れ {r['alt_late_tile_days']}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{CROPS[i]}\n{GROW[i]}日" for i in range(6)], fontsize=9.5)
    ax.set_ylim(0, 1.25); ax.set_ylabel("2日に1回の合計÷毎日の合計")
    ax.set_title("育つ日数が奇数の B だけ取り遅れが出て、7.778割に下がる", fontsize=12)
    save(fig, "a2544_by_crop.png", SRC + "。作物ごとに1種だけの24マス、上限24。取り遅れはマス×日")

    # ---- 図3：上限を変える（B） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(caps)); w = 0.36
    ax.bar(x - w / 2, [r["daily_total"] for r in caps], w, color=BLUE, label="毎日来る")
    ax.bar(x + w / 2, [r["alt_total"] for r in caps], w, color=ORANGE, label="2日に1回（奇数日）")
    for xi, r in zip(x, caps):
        ax.text(xi - w / 2, r["daily_total"] + 8, str(r["daily_total"]), ha="center", fontsize=8.5)
        ax.text(xi + w / 2, r["alt_total"] + 8, f"{r['alt_total']}\n（{r['alt_over_daily']:.4f}）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"上限{r['plant_cap']}" + ("\n（主な比べ）" if r["plant_cap"] == 24 else "") for r in caps], fontsize=9.5)
    ax.set_ylim(0, 560); ax.set_ylabel("30日の収穫（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("上限8 では、2日に1回の人は植える数が抑えられ 0.4815 まで下がる", fontsize=12)
    save(fig, "a2544_by_cap.png", SRC + "。B だけの24マス。かっこ内は毎日来る人の何割か")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
