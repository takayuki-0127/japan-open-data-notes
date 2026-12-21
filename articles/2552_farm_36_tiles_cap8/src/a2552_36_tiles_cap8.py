"""2552 畑を24マスから36マスに広げても1日に植えられる上限が8マスのままだと、
30日の収穫は1.5倍になるのか、何倍で止まるのか？（畑の回し方）

企画146の共通の場（場の種2541）。24マス＝基本の畑（マス1〜4 が A … 21〜24 が F）、
36マス＝6種を6マスずつ（マス1〜6 が A … 31〜36 が F）。毎日来る、1日に植えられる上限8、30日。
確かめ：上限12・24・36、マスの数6〜48（6種を同じ数ずつ）、作物ごとの合計。
畑は乱数を使わない（作りどおりに1通りに決まる）。場面の種（2552）は使っていない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, field_check, FIELD_EXPECTED, GROW, YIELD, CROPS, BASE_PLAN, DAYS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2552）。架空の畑のゲーム（企画146の共通の場）"
COLORS = ["#a3a29c", "#3aa07a", "#2a78d6", "#7b5cc4", "#c9a227", "#eb6834"]


def plan(tiles):
    return np.repeat(np.arange(6), tiles // 6)


def plantings_by_day(p, cap):
    """日ごとの植えた数（d 日で打ち切った畑の植えた回数の差。打ち切りは d 日目の終わりなので、d 日目までの動きは同じ）"""
    cum = [int(base_field(p, plant_cap=cap, days=d)["plantings"][0].sum()) for d in range(1, DAYS + 1)]
    return np.diff([0] + cum)


def summ(x):
    return {"total": int(x["total"][0]), "by_crop": [int(v) for v in x["by_crop"][0][:6]],
            "plantings": int(x["plantings"][0].sum()), "plantings_by_crop": [int(v) for v in x["plantings"][0][:6]],
            "lost": int(x["lost"][0].sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    p24, p36 = BASE_PLAN.copy(), plan(36)
    a24, a36 = base_field(p24), base_field(p36)
    s24, s36 = summ(a24), summ(a36)
    pd24, pd36 = plantings_by_day(p24, 8), plantings_by_day(p36, 8)
    tiles_info = []
    harv36 = a36["harvests"][0]
    for i in range(36):
        tiles_info.append({"tile": i + 1, "crop": CROPS[p36[i]], "harvests": int(harv36[i])})
    # F のマス（31〜36）が植わったか：F の植えた回数で見る
    main = {"tiles24": s24, "tiles36": s36, "ratio_36_over_24": s36["total"] / s24["total"],
            "formula_ratio_no_cap": 36 / 24,
            "formula_need_per_day_24": float(4 * np.sum(1 / GROW[:6])), "formula_need_per_day_36": float(6 * np.sum(1 / GROW[:6])),
            "plantings_per_day_24": [int(v) for v in pd24], "plantings_per_day_36": [int(v) for v in pd36],
            "days_at_cap_24": int((pd24 == 8).sum()), "days_at_cap_36": int((pd36 == 8).sum()),
            "mean_plantings_per_day_24": float(pd24.mean()), "mean_plantings_per_day_36": float(pd36.mean()),
            "F_plantings_36": s36["plantings_by_crop"][5], "F_tiles_harvests_36": [int(v) for v in harv36[30:36]]}
    out["main"] = main

    # ---- 確かめ：上限を変える ----
    by_cap = []
    for cap in (8, 12, 24, 36):
        x24, x36 = base_field(p24, plant_cap=cap), base_field(p36, plant_cap=cap)
        by_cap.append({"cap": cap, "total_24": int(x24["total"][0]), "total_36": int(x36["total"][0]),
                       "ratio": float(x36["total"][0] / x24["total"][0]), "F_total_36": int(x36["by_crop"][0][5])})
    out["by_cap"] = by_cap

    # ---- 確かめ：マスの数を変える（6種を同じ数ずつ） ----
    by_tiles = []
    for T in range(6, 49, 6):
        x8, xf = base_field(plan(T), plant_cap=8), base_field(plan(T), plant_cap=T)
        by_tiles.append({"tiles": T, "total_cap8": int(x8["total"][0]), "total_no_cap": int(xf["total"][0]),
                         "ratio_cap8_over_24": float(x8["total"][0] / s24["total"]),
                         "days_at_cap8": int((plantings_by_day(plan(T), 8) == 8).sum()),
                         "formula_need_per_day": float(T / 6 * np.sum(1 / GROW[:6])),
                         **{f"cap8_{CROPS[c]}": int(x8["by_crop"][0][c]) for c in range(6)}})
    out["by_tiles"] = by_tiles
    print("calc", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2552_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_cap.csv", by_cap)
    wcsv(RES / "by_tiles.csv", by_tiles)
    wcsv(DATA / "harvests_by_tile_36.csv", tiles_info)
    wcsv(DATA / "plantings_by_day.csv", [{"day": d + 1, "tiles24": int(pd24[d]), "tiles36": int(pd36[d])} for d in range(DAYS)])

    # ---- 図1：作物ごとの合計 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    xs = np.arange(6); w = 0.36
    b24, b36 = s24["by_crop"], s36["by_crop"]
    ax.bar(xs - w / 2, b24, w, color=LIGHT, label=f"24マス（合計{s24['total']}個）")
    ax.bar(xs + w / 2, b36, w, color=BLUE, label=f"36マス（合計{s36['total']}個）")
    for i in range(6):
        ax.text(xs[i] - w / 2, b24[i] + 3, str(b24[i]), ha="center", fontsize=8.5)
        ax.text(xs[i] + w / 2, b36[i] + 3, str(b36[i]), ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{CROPS[c]}\n{GROW[c]}日" for c in range(6)])
    ax.set_ylabel("30日の収穫（個）"); ax.set_ylim(0, max(b36) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"36マスにしても上限8のままだと {s36['total'] / s24['total']:.3f}倍（F は0個）")
    save(fig, "a2552_by_crop.png", SRC + "。毎日来る、1日に植えられる上限8。作物の下は育つ日数")

    # ---- 図2：マスの数と30日の合計 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    T = [r["tiles"] for r in by_tiles]
    ax.plot(T, [r["total_no_cap"] for r in by_tiles], "o--", color=GRAY, label="上限なし（上限＝マスの数）")
    ax.plot(T, [r["total_cap8"] for r in by_tiles], "o-", color=BLUE, lw=2, label="上限8マス")
    for r in by_tiles:
        ax.annotate(f"{r['total_cap8']}", (r["tiles"], r["total_cap8"]), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=8.5, color=BLUE)
    ax.axvline(24, color=LIGHT, lw=0.8, ls=":"); ax.axvline(36, color=LIGHT, lw=0.8, ls=":")
    ax.set_xlabel("マスの数（6種を同じ数ずつ）"); ax.set_ylabel("30日の収穫の合計（個）")
    ax.set_xticks(T); ax.set_ylim(0, max(r["total_no_cap"] for r in by_tiles) * 1.08)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("上限8のまま広げると、6マスきざみでは30マスがいちばん多く、その先は減る", fontsize=12)
    save(fig, "a2552_by_tiles.png", SRC + "。毎日来る、30日。植える順はマスの番号順")

    # ---- 図3：日ごとの植えた数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    d = np.arange(1, DAYS + 1)
    ax.step(d, pd24, where="mid", color=LIGHT, lw=2.2, label=f"24マス（上限に届いた日 {main['days_at_cap_24']}日）")
    ax.step(d, pd36, where="mid", color=BLUE, lw=2, label=f"36マス（上限に届いた日 {main['days_at_cap_36']}日）")
    ax.axhline(8, color=ORANGE, lw=1, ls="--"); ax.text(1, 8.3, "上限8", color=ORANGE, va="bottom", fontsize=9)
    ax.set_xlabel("日"); ax.set_ylabel("その日に植えた数（マス）")
    ax.set_ylim(0, 10); ax.set_xlim(0.5, 32)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("1日に植えた数")
    save(fig, "a2552_plantings_by_day.png", SRC + "。毎日来る、上限8。最初の植え付けも植えかえも数える")
    print("sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
