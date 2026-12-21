"""2543 最初の育ちに8日かかり、そのあと3日ごとに何回も取れる作物は、30日で何回取れ、
1回で終わる作物に収穫の合計で並ぶのは何日目なのか？（畑の回し方）

企画146の共通の場（場の種2541）。G（最初8日、以後3日ごとに3個、取っても空かない）と
E（8日・7個、取ったら植えかえ）を、1マスだけの畑（1日目に植える、毎日来る）で比べる。
「並ぶ」＝累計で G ≥ E（E が1回は取れたあと）。初めて並ぶ日と、以後30日目までずっと並ぶ日の両方を出す。
作物1種の畑は乱数を使わない（作りどおりに1通りに決まる）。この記事は場面の新しい乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, field_check, FIELD_EXPECTED, GROW, YIELD, REGROW, rate_per_day,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2543）。架空の畑のゲーム（企画146の共通の場）"
G, E = 6, 4


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fo:
        ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def compare(tiles=1, **kw):
    g = base_field(np.array([G] * tiles), **kw)
    e = base_field(np.array([E] * tiles), **kw)
    cg, ce = g["cum"][0], e["cum"][0]
    days = len(cg)
    tie = [d + 1 for d in range(days) if ce[d] > 0 and cg[d] >= ce[d]]
    first = tie[0] if tie else None
    stay = next((d + 1 for d in range(days) if ce[d] > 0 and all(cg[k] >= ce[k] for k in range(d, days))), None)
    # 前に出ている側が入れかわった日（同じ値の日は「並ぶ」とし、入れかわりには数えない）
    lead, switches = 0, []
    for d in range(days):
        s = int(np.sign(cg[d] - ce[d]))
        if s != 0 and s != lead:
            if lead != 0:
                switches.append({"day": d + 1, "ahead": "G" if s > 0 else "E", "G_cum": int(cg[d]), "E_cum": int(ce[d])})
            lead = s
    return {"tiles": tiles, "days": days, "G_total": int(cg[-1]), "E_total": int(ce[-1]),
            "G_harvests_tile1": int(g["harvests"][0, 0]), "E_harvests_tile1": int(e["harvests"][0, 0]),
            "G_harvest_count": int(g["harvests"][0].sum()), "E_harvest_count": int(e["harvests"][0].sum()),
            "first_tie_day": first, "stay_tie_day": stay, "lead_switches": switches}, cg, ce


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    m1, cg1, ce1 = compare(1)
    # 式どおり：G は 9日目から3日ごと、E は 9・17・25日目
    g_days = list(range(9, 31, 3)); e_days = [9, 17, 25]
    m1["formula_G_days"] = g_days; m1["formula_E_days"] = e_days
    m1["formula_G_total"] = len(g_days) * int(YIELD[G]); m1["formula_E_total"] = len(e_days) * int(YIELD[E])
    m1["G_over_E_minus1"] = m1["G_total"] / m1["E_total"] - 1
    m1["rate_per_day_G_long"] = float(rate_per_day(G)); m1["rate_per_day_E"] = float(rate_per_day(E))
    out["main"] = m1
    print("main", m1["G_total"], m1["E_total"], m1["first_tie_day"], m1["stay_tie_day"])

    m24, cg24, ce24 = compare(24)
    rob = []
    variants = [("1マス・毎日・30日（主な比べ）", 1, {}), ("24マス・毎日・上限8", 24, {}),
                ("1マス・2日に1回（奇数日）", 1, {"vtype": 1}), ("24マス・2日に1回（奇数日）・上限8", 24, {"vtype": 1}),
                ("1マス・毎日・40日", 1, {"days": 40}), ("24マス・毎日・上限8・40日", 24, {"days": 40})]
    for name, tl, kw in variants:
        r = m1 if name.endswith("（主な比べ）") else (m24 if name == "24マス・毎日・上限8" else compare(tl, **kw)[0])
        rob.append({"variant": name, "tiles": tl, "days": r["days"], "G_total": r["G_total"], "E_total": r["E_total"],
                    "G_over_E": r["G_total"] / r["E_total"], "G_harvests_tile1": r["G_harvests_tile1"],
                    "E_harvests_tile1": r["E_harvests_tile1"],
                    "first_tie_day": r["first_tie_day"] if r["first_tie_day"] is not None else "",
                    "stay_tie_day": r["stay_tie_day"] if r["stay_tie_day"] is not None else "",
                    "n_lead_switches": len(r["lead_switches"])})
    out["tiles24"] = m24
    out["robust"] = rob

    with open(RES / "a2543_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "cum_1tile_24tiles.csv",
         [{"day": d + 1, "G_cum_1tile": int(cg1[d]), "E_cum_1tile": int(ce1[d]),
           "G_cum_24tiles": int(cg24[d]), "E_cum_24tiles": int(ce24[d])} for d in range(30)])

    # ---- 図1：1マスの累計 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    dd = np.arange(1, 31)
    ax.step(dd, cg1, where="post", color=BLUE, lw=2, label="G（最初8日、以後3日ごとに3個）")
    ax.step(dd, ce1, where="post", color=ORANGE, lw=2, label="E（8日・7個、取ったら植えかえ）")
    for d, txt in [(m1["first_tie_day"], "初めて並ぶ"), (m1["stay_tie_day"], "以後ずっと並ぶ")]:
        ax.axvline(d, color=GRAY, lw=1, ls="--")
        ax.text(d - 0.3, 25.3, f"{d}日目\n{txt}", fontsize=8.5, color=INK, ha="right", va="top")
    ax.set_xlim(0, 31); ax.set_ylim(0, 26.5)
    ax.set_xlabel("日（1日目に植える）"); ax.set_ylabel("収穫の累計（個）")
    ax.legend(frameon=False, fontsize=9, loc="center left")
    ax.set_title("1マス：G は8回で24個、E は3回で21個。前に出る側が5回入れかわる", fontsize=12)
    save(fig, "a2543_cum_1tile.png", SRC + "。1マスだけの畑、毎日来る")

    # ---- 図2：G−E の差（1マスと24マス÷24） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.step(dd, cg1 - ce1, where="post", color=BLUE, lw=2, label="1マス")
    ax.step(dd, (cg24 - ce24) / 24, where="post", color=GREEN, lw=1.5, ls="-", label="24マス（上限8）の差÷24")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0, 31)
    ax.set_xlabel("日"); ax.set_ylabel("累計の差 G−E（個、1マスあたり）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("0 より上が G の先行。24マスでは植える日が分かれ、ずっと並ぶのは29日目", fontsize=11)
    save(fig, "a2543_diff_by_day.png", SRC + "。毎日来る")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(rob))
    vals = [r["G_over_E"] for r in rob]
    ax.bar(x, vals, color=[BLUE if v >= 1 else ORANGE for v in vals], width=0.6)
    ax.axhline(1, color=INK, lw=0.8)
    for xi, r in zip(x, rob):
        ax.text(xi, r["G_over_E"] + 0.02, f"{r['G_over_E']:.3f}\nG {r['G_total']}・E {r['E_total']}", ha="center", fontsize=8)
    labs = ["主な比べ\n1マス・毎日\n30日", "24マス\n毎日・上限8", "1マス\n2日に1回", "24マス\n2日に1回・上限8", "1マス\n毎日・40日", "24マス\n毎日・上限8\n40日"]
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("G の合計÷E の合計"); ax.set_ylim(0, 1.45)
    ax.set_title("2日に1回来る置き方では E のほうが多い（1マスで G 18個・E 21個）", fontsize=11.5)
    save(fig, "a2543_robust.png", SRC + "。青は G が多い、橙は E が多い")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
