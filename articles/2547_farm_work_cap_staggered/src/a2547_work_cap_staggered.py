"""2547 植える・取るを合わせた1日の手間に上限があると、24マスを同じ日に植えて収穫が1日に集まる畑で、
植える日を3日ずつずらすと取り切れない分は何%減るのか？（畑の回し方）

企画146の共通の場（場の種2541）。C だけの24マス、毎日来る、30日。植えられる数の上限は24（使わない）にし、
代わりに1日の手間の上限6（取る1つ・植えかえ1つをそれぞれ1と数える。取るのが先）。各マスの最初の植え付けは
手間に数えない。同じ日＝24マスを1日目に植える。ずらす＝マス1〜8 を1日目、9〜16 を4日目、17〜24 を7日目から。
取り切れない分＝取り遅れの日（取れる日に取れずに待ったマス×日）。乱数は使わない（作りどおりに1通りに決まる）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, plan_choice, visits, field_check, FIELD_EXPECTED, CROPS, GROW, DAYS, TILES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2547
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
C = 2
WORK = 6


def starts(step):
    """植える日をずらす：マス1〜8 を1日目、9〜16 を1＋step 日目、17〜24 を1＋2×step 日目から（step 0 は同じ日）"""
    return np.repeat([1, 1 + step, 1 + 2 * step], 8)


def run(crop=C, work=WORK, step=0, days=DAYS):
    ch = plan_choice([crop] * TILES, max_plant=days + 1)
    r = grow(ch, visits([0], [0], days), plant_cap=TILES, work_cap=work, days=days,
             tile_start=None if step == 0 else starts(step))
    return {"total": int(r["total"][0]), "late": int(r["late"][0]), "late_n": int(r["late_n"][0]),
            "harvests": int(r["harvests"][0].sum()), "plantings": int(r["plantings"][0].sum()),
            "lost": int(r["lost"][0].sum()), "daily": [int(x) for x in r["daily"][0]]}


def cut_pct(a, b):
    """同じ日 a からずらす b への減り（%）"""
    return 100 * (1 - b / a) if a else None


def compare(crop=C, work=WORK, step=3):
    a, b = run(crop, work, 0), run(crop, work, step)
    return a, b, {"crop": CROPS[crop], "work_cap": work, "step": step,
                  "same_late": a["late"], "stag_late": b["late"], "late_cut_pct": cut_pct(a["late"], b["late"]),
                  "same_late_n": a["late_n"], "stag_late_n": b["late_n"], "late_n_cut_pct": cut_pct(a["late_n"], b["late_n"]),
                  "same_total": a["total"], "stag_total": b["total"],
                  "same_harvests": a["harvests"], "stag_harvests": b["harvests"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    a, b, row = compare()
    # 手間の上限がないとき（参考）：取り遅れは0
    free_same, free_stag = run(work=None), run(work=None, step=3)
    out["main"] = {"same_day": a, "staggered_3": b, **{k: v for k, v in row.items() if k not in ("crop",)},
                   "no_work_cap": {"same_total": free_same["total"], "stag_total": free_stag["total"],
                                   "same_late": free_same["late"], "stag_late": free_stag["late"]}}

    # ---- 確かめ：手間の上限、作物、ずらす日数 ----
    rob = []
    for w in [4, 5, 6, 7, 8, 12]:
        rob.append({"group": "手間の上限", **compare(work=w)[2]})
    for c in [1, 3]:
        rob.append({"group": "作物", **compare(crop=c)[2]})
    for st in [1, 2, 4]:
        rob.append({"group": "ずらす日数", **compare(step=st)[2]})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join("" if x[k] is None else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "daily.csv", [{"day": d + 1, "same_daily": a["daily"][d], "stag_daily": b["daily"][d],
                               "same_harvest_tiles": a["daily"][d] // 4, "stag_harvest_tiles": b["daily"][d] // 4}
                              for d in range(DAYS)])

    # ---- 図1：日ごとに取ったマスの数 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True)
    d = np.arange(1, DAYS + 1)
    for ax, r, col, lab in [(axes[0], a, ORANGE, "24マスを同じ日（1日目）に植える"),
                            (axes[1], b, BLUE, "植える日を3日ずつずらす（1・4・7日目から）")]:
        ax.bar(d, np.array(r["daily"]) // 4, color=col, width=0.7)
        ax.axhline(WORK, color=INK, lw=0.8, ls="--")
        ax.text(DAYS + 0.6, WORK, "手間の上限6", fontsize=8, va="center", ha="left")
        ax.set_ylim(0, 8); ax.set_ylabel("取ったマス")
        ax.set_title(f"{lab}：取り遅れ {r['late']}マス×日", fontsize=11)
    axes[1].set_xlabel("日"); axes[1].set_xlim(0.3, DAYS + 0.7)
    fig.suptitle("C だけの24マス：1日に取れるのは手間の上限まで", y=1.01)
    save(fig, f"a{NO}_daily.png", SRC + "。C だけの24マス・毎日来る・取る1つ・植えかえ1つを手間1と数える・最初の植え付けは数えない")

    # ---- 図2：手間の上限ごとの取り遅れ ----
    ws = [x for x in rob if x["group"] == "手間の上限"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(ws))
    ax.bar(x - 0.2, [w["same_late"] for w in ws], width=0.38, color=ORANGE, label="同じ日に植える")
    ax.bar(x + 0.2, [w["stag_late"] for w in ws], width=0.38, color=BLUE, label="3日ずつずらす")
    for xi, w in zip(x, ws):
        ax.text(xi - 0.2, w["same_late"] + 1, str(w["same_late"]), ha="center", fontsize=8.5)
        ax.text(xi + 0.2, w["stag_late"] + 1, str(w["stag_late"]), ha="center", fontsize=8.5)
        lab = "—" if w["late_cut_pct"] is None else f"−{w['late_cut_pct']:.1f}%"
        ax.text(xi, max(w["same_late"], w["stag_late"]) + 7, lab, ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"手間 {w['work_cap']}" for w in ws])
    ax.set_ylabel("取り遅れ（マス×日、30日の合計）")
    ax.set_ylim(0, max(w["same_late"] for w in ws) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("手間の上限が小さいほど取り遅れは増え、ずらすと減る")
    save(fig, f"a{NO}_by_work_cap.png", SRC + "。C だけの24マス・毎日来る・30日")

    # ---- 図3：作物・ずらす日数を変えたときの減り ----
    oth = [x for x in rob if x["group"] != "手間の上限"]
    allr = [{**row, "group": "主"}] + oth
    fig, ax = plt.subplots(figsize=(8, 4.3))
    labs = []
    for r in allr:
        if r["group"] == "主":
            labs.append("C・3日ずつ\n（主）")
        elif r["group"] == "作物":
            labs.append(f"{r['crop']}・3日ずつ")
        else:
            labs.append(f"C・{r['step']}日ずつ")
    v = [r["late_cut_pct"] for r in allr]
    cols = [BLUE] + [LIGHT] * (len(allr) - 1)
    ax.bar(np.arange(len(allr)), v, color=cols, width=0.6)
    for xi, (r, vv) in enumerate(zip(allr, v)):
        ax.text(xi, vv + 1.5, f"{vv:.2f}%\n（{r['same_late']}→{r['stag_late']}）", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(allr))); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 115); ax.set_ylabel("取り遅れの減り（%、同じ日に植えた畑から）")
    ax.set_title("手間の上限6で、作物とずらす日数を変える")
    save(fig, f"a{NO}_variants.png", SRC + "。24マス・毎日来る・30日。かっこ内は取り遅れ（マス×日）の同じ日→ずらす")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
