"""2282 検査で欠点の5%を見落とすと、良品とした40cm角の部品1,000個の中に、欠点のある部品は何個まざるのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめの場（rand）とかたまりの場（clus）を使う。
欠点ごとの u（共通の場で引いた0〜1の一様）が u＜0.05 なら見落とす。見つかった欠点（u≥0.05）だけで良品・不良を決め、
本当の欠点の数は全部で数える。良品とした部品のうち本当は欠点のある部品の数を、良品とした部品1,000個あたりに直す。
比べる式：1,000×(1−exp(−見落とす割合×部品1個の欠点の数の平均))（でたらめ、式どおり）。
読み違いの見込み：「欠点のある部品の5%がまざる」＝不良の部品の割合×0.05÷良品とした割合。
確かめ：20cm、かたまりの場、見落とし1%・10%（同じ u を使う）。場面の乱数は使わない（場面の種2282は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, grid, field_check, FIELD_EXPECTED, PLATE_AREA, MISS_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2282）。企画124の共通の場（場の種2277）"


def measure(f, a_cm, miss):
    tot = part_counts(f, a_cm)
    det = part_counts(f, a_cm, mask=f["u"] >= miss)
    judged_good = det == 0
    bad_in = judged_good & (tot > 0)
    lam_part = 4.0 * (a_cm * 10.0) ** 2 / PLATE_AREA
    bad_frac = float((tot > 0).mean())
    jg = float(judged_good.mean())
    # 欠点のある部品を、入った欠点の数ごとに分け、良品とされた（全部見落とした）割合を数える
    by_k = []
    v_tot, v_bad_in = tot[tot > 0], bad_in[tot > 0]
    for k in range(1, 6):
        m = (v_tot == k) if k < 5 else (v_tot >= 5)
        by_k.append({"defects_in_part": str(k) if k < 5 else "5+", "bad_parts": int(m.sum()),
                     "share_of_bad_parts_pct": float(100 * m.mean()),
                     "passed_as_good": int(v_bad_in[m].sum()),
                     "passed_pct": float(100 * v_bad_in[m].mean()) if m.sum() else 0.0,
                     "formula_passed_pct": float(100 * miss ** k) if k < 5 else None})
    return {"part_cm": a_cm, "miss_pct": 100 * miss, "parts": int(tot.size),
            "bad_parts": int((tot > 0).sum()), "bad_part_pct": 100 * bad_frac,
            "judged_good_parts": int(judged_good.sum()), "judged_good_pct": 100 * jg,
            "bad_in_good_parts": int(bad_in.sum()),
            "bad_per1000_good": float(1000 * bad_in.sum() / judged_good.sum()),
            "formula_per1000_rand": float(1000 * (1 - np.exp(-miss * lam_part))),
            "naive_per1000": float(1000 * bad_frac * miss / jg),
            "sim_minus_formula_per1000": float(1000 * bad_in.sum() / judged_good.sum() - 1000 * (1 - np.exp(-miss * lam_part))),
            "naive_minus_sim_per1000": float(1000 * bad_frac * miss / jg - 1000 * bad_in.sum() / judged_good.sum()),
            "share_of_bad_parts_passed_pct": float(100 * bad_in.sum() / (tot > 0).sum()),
            "share_bad_parts_with_1_defect_pct": float(100 * (v_tot == 1).mean()),
            "by_defects_in_part": by_k}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); R, C = F["rand"], F["clus"]

    rows = []
    for nm, f in (("rand", R), ("clus", C)):
        for a in (20, 40):
            for miss in (0.01, 0.05, 0.10):
                r = measure(f, a, miss); r["field"] = nm
                rows.append(r)
    by = {(r["field"], r["part_cm"], r["miss_pct"]): r for r in rows}
    out["main"] = {"rand_40cm_miss5": by[("rand", 40, 5.0)], "clus_40cm_miss5": by[("clus", 40, 5.0)]}
    out["all"] = rows
    print("measure", round(time.time() - t0, 1))

    # ---- 書き出し ----
    keys = ["field", "part_cm", "miss_pct", "parts", "bad_parts", "bad_part_pct", "judged_good_parts", "judged_good_pct",
            "bad_in_good_parts", "bad_per1000_good", "formula_per1000_rand", "naive_per1000", "sim_minus_formula_per1000",
            "naive_minus_sim_per1000",
            "share_of_bad_parts_passed_pct", "share_bad_parts_with_1_defect_pct"]
    with open(RES / "by_case.csv", "w", encoding="utf-8") as fo:
        fo.write(",".join(keys) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(DATA / "passed_by_defects_40cm_miss5.csv", "w", encoding="utf-8") as fo:
        fo.write("field,defects_in_part,bad_parts,share_of_bad_parts_pct,passed_as_good,passed_pct,formula_passed_pct\n")
        for nm in ("rand", "clus"):
            for b in by[(nm, 40, 5.0)]["by_defects_in_part"]:
                fp = "" if b["formula_passed_pct"] is None else f"{b['formula_passed_pct']:.6f}"
                fo.write(f"{nm},{b['defects_in_part']},{b['bad_parts']},{b['share_of_bad_parts_pct']:.6f},{b['passed_as_good']},{b['passed_pct']:.6f},{fp}\n")

    # ---- 図1：良品とした1,000個にまざる数（40cm、見落とし5%） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labs = ["でたらめに散らばる欠点", "かたまって集まる欠点"]
    x = np.arange(2); w = 0.26
    sim = [by[("rand", 40, 5.0)]["bad_per1000_good"], by[("clus", 40, 5.0)]["bad_per1000_good"]]
    nai = [by[("rand", 40, 5.0)]["naive_per1000"], by[("clus", 40, 5.0)]["naive_per1000"]]
    fml = by[("rand", 40, 5.0)]["formula_per1000_rand"]
    ax.bar(x - w / 2, sim, w, color=BLUE, label="数えた値")
    ax.bar(x + w / 2, nai, w, color=LIGHT, label="「欠点のある部品の5%」の読み")
    ax.plot([-w / 2], [fml], "D", color=INK, ms=6, label=f"式（でたらめ）{fml:.3f}個")
    for xi, a, b in zip(x, sim, nai):
        ax.text(xi - w / 2, a + 0.3, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(xi + w / 2, b + 0.3, f"{b:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, 22); ax.set_ylabel("良品とした1,000個あたりの欠点のある部品（個）", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("見落とし5%でも、良品にまざる数は「5%」の読みより少ない（40cm角）")
    save(fig, "a2282_mixed_per1000.png", SRC)

    # ---- 図2：見落としの割合ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    misses = [1.0, 5.0, 10.0]
    for nm, col, lab in (("rand", BLUE, "でたらめ"), ("clus", ORANGE, "かたまり")):
        for a, ls, mk in ((40, "-", "o"), (20, "--", "s")):
            v = [by[(nm, a, m)]["bad_per1000_good"] for m in misses]
            ax.plot(misses, v, ls, marker=mk, color=col, label=f"{lab}・{a}cm角")
            ax.text(misses[-1] + 0.25, v[-1], f"{v[-1]:.3f}", va="center", fontsize=8.5, color=col)
    vf = [by[("rand", 40, m)]["formula_per1000_rand"] for m in misses]
    ax.plot(misses, vf, ":", color=INK, lw=1, label="式（でたらめ・40cm角）")
    ax.set_xticks(misses); ax.set_xticklabels([f"{m:g}%" for m in misses])
    ax.set_xlim(0, 11.6); ax.set_ylim(0, None)
    ax.set_xlabel("欠点1つを見落とす割合"); ax.set_ylabel("良品とした1,000個あたりの欠点のある部品（個）", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("見落としが増えると、まざる数も増える")
    save(fig, "a2282_by_miss_rate.png", SRC)

    # ---- 図3：欠点のある部品を、入った欠点の数で分ける ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, nm, col, tt in ((axes[0], "rand", BLUE, "でたらめ"), (axes[1], "clus", ORANGE, "かたまり")):
        bk = by[(nm, 40, 5.0)]["by_defects_in_part"]
        sh = [b["share_of_bad_parts_pct"] for b in bk]
        ax.bar(np.arange(5), sh, 0.6, color=col)
        for i, (v, b) in enumerate(zip(sh, bk)):
            ax.text(i, v + 1.5, f"{v:.1f}%\n（{b['passed_as_good']:,}個）", ha="center", fontsize=8)
        ax.set_xticks(np.arange(5)); ax.set_xticklabels([b["defects_in_part"].replace("5+", "5以上") for b in bk])
        ax.set_ylim(0, 112); ax.set_xlabel("部品に入った欠点の数（個）")
        ax.set_title(f"{tt}（40cm角）", fontsize=11.5)
    axes[0].set_ylabel("欠点のある部品のうちの割合（%）")
    fig.suptitle("かたまると、欠点が何個も入った部品が多く、全部を見落としにくい", y=1.02)
    save(fig, "a2282_defects_in_bad_part.png", SRC + "。括弧は良品とされた（全部を見落とした）部品の数")

    with open(RES / "a2282_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
