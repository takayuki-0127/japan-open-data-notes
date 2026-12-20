"""2281 欠点のある部品の割合から1枚あたりの欠点の数を逆算すると、かたまって集まる欠点では、本当の数をどれだけ少なく見るのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめの場（rand）とかたまりの場（clus）を使う。
逆算＝−(板の面積÷部品の面積)×ln(1−不良の部品の割合)（欠点がでたらめに散らばると置いた式）。
20cm なら −50×ln(良品の割合)。本当の1枚あたりの欠点の数（場で数えた平均）と比べる。
確かめ：部品10〜50cm、かたまりの広がり cl_sd＝20・40・80・160mm（場面の種2281で場を作り直す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, grid, field_check, FIELD_EXPECTED, PLATE_AREA, PART_SIZES_CM,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2281）。企画124の共通の場（場の種2277）"
SEED = 2281


def back_calc(f, a_cm):
    cnt = part_counts(f, a_cm)
    nx, ny, ox, oy, a = grid(a_cm)
    bad = cnt > 0
    p = float(bad.mean())
    k = PLATE_AREA / (a * a)
    lam_hat = float(-k * np.log(1 - p))
    true = float(f["n"].mean())
    inside = int(cnt.sum())                       # 部品に入った欠点の数（マス目の余りは数えない）
    return {"part_cm": a_cm, "parts_per_plate": nx * ny, "bad_part_pct": 100 * p, "good_part_pct": 100 * (1 - p),
            "lam_hat": lam_hat, "lam_true": true, "ratio_pct": 100 * lam_hat / true,
            "under_pct": 100 * (1 - lam_hat / true),
            "defects_per_bad_part": inside / int(bad.sum()),
            "formula_defects_per_bad_part": None}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); R, C = F["rand"], F["clus"]

    # ---- 部品の大きさごと（でたらめ・かたまり） ----
    rows = []
    for a in PART_SIZES_CM:
        for nm, f in (("rand", R), ("clus", C)):
            r = back_calc(f, a); r["field"] = nm
            lam_part = 4.0 * (a * 10.0) ** 2 / PLATE_AREA
            r["formula_defects_per_bad_part"] = lam_part / (1 - np.exp(-lam_part))   # でたらめで1枚平均4のとき（式どおり）
            rows.append(r)
    by = {(r["field"], r["part_cm"]): r for r in rows}
    out["main"] = {"clus_20cm": by[("clus", 20)], "rand_20cm": by[("rand", 20)],
                   "formula_back_calc_note": "でたらめなら逆算の期待値はほぼ本当の平均（式どおり）"}
    print("sizes", round(time.time() - t0, 1))

    # ---- かたまりの広がりを変える（場面の種2281で場を作り直す） ----
    spread = []
    for sd in (20, 40, 80, 160):
        f = make_field(seed=SEED, cl_sd=float(sd))["clus"]
        r = back_calc(f, 20); r["cl_sd_mm"] = sd
        spread.append(r)
    out["by_size"] = rows
    out["by_spread_20cm_seed2281"] = spread
    print("spread", round(time.time() - t0, 1))

    # ---- 不良の部品1個に入った欠点の数の分布（20cm） ----
    dist = {}
    for nm, f in (("rand", R), ("clus", C)):
        cnt = part_counts(f, 20)
        v = cnt[cnt > 0]
        bc = np.bincount(np.minimum(v, 10), minlength=11)
        dist[nm] = {"bad_parts": int(v.size), "count_by_defects_1to10plus": [int(x) for x in bc[1:]],
                    "share_by_defects_pct_1to10plus": [float(100 * x / v.size) for x in bc[1:]],
                    "max_defects_in_part": int(v.max())}
    out["defects_per_bad_part_20cm"] = dist

    # ---- 書き出し ----
    def wcsv(path, rows, keys):
        with open(path, "w", encoding="utf-8") as fo:
            fo.write(",".join(keys) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    keys = ["field", "part_cm", "parts_per_plate", "bad_part_pct", "good_part_pct", "lam_hat", "lam_true", "ratio_pct",
            "under_pct", "defects_per_bad_part", "formula_defects_per_bad_part"]
    wcsv(RES / "by_size.csv", rows, keys)
    wcsv(RES / "by_spread_20cm.csv", spread, ["cl_sd_mm"] + keys[1:-1])
    with open(DATA / "defects_per_bad_part_20cm.csv", "w", encoding="utf-8") as fo:
        fo.write("defects_in_part,rand_parts,rand_share_pct,clus_parts,clus_share_pct\n")
        for k in range(10):
            lab = str(k + 1) if k < 9 else "10+"
            fo.write(f"{lab},{dist['rand']['count_by_defects_1to10plus'][k]},{dist['rand']['share_by_defects_pct_1to10plus'][k]:.6f},"
                     f"{dist['clus']['count_by_defects_1to10plus'][k]},{dist['clus']['share_by_defects_pct_1to10plus'][k]:.6f}\n")

    # ---- 図1：部品の大きさごとの逆算 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(PART_SIZES_CM)); w = 0.36
    vr = [by[("rand", a)]["lam_hat"] for a in PART_SIZES_CM]
    vc = [by[("clus", a)]["lam_hat"] for a in PART_SIZES_CM]
    ax.bar(x - w / 2, vr, w, color=BLUE, label="でたらめに散らばる欠点")
    ax.bar(x + w / 2, vc, w, color=ORANGE, label="かたまって集まる欠点")
    ax.axhline(by[("rand", 20)]["lam_true"], color=BLUE, lw=1, ls=":", label=f"本当の平均（でたらめ）{by[('rand', 20)]['lam_true']:.4f}個")
    ax.axhline(by[("clus", 20)]["lam_true"], color=ORANGE, lw=1, ls="--", label=f"本当の平均（かたまり）{by[('clus', 20)]['lam_true']:.4f}個")
    for xi, a, b in zip(x, vr, vc):
        ax.text(xi - w / 2, a - 0.25, f"{a:.3f}", ha="center", fontsize=8, color="white")
        ax.text(xi + w / 2, b + 0.05, f"{b:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}cm角" for a in PART_SIZES_CM])
    ax.set_ylim(0, 4.9); ax.set_ylabel("逆算した1枚あたりの欠点の数（個）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    ax.set_title("かたまる欠点では、逆算した数が本当より少なく、部品が大きいほど少ない")
    save(fig, "a2281_back_calc_by_size.png", SRC, y=-0.11)

    # ---- 図2：かたまりの広がり ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    sds = [r["cl_sd_mm"] for r in spread]
    xs = np.arange(len(sds))
    vh = [r["lam_hat"] for r in spread]; vt = [r["lam_true"] for r in spread]
    ax.bar(xs, vh, 0.55, color=ORANGE, label="逆算した数（20cm角）")
    ax.plot(xs, vt, "o", color=INK, ms=6, label="本当の1枚あたりの平均")
    for xi, v, t in zip(xs, vh, vt):
        ax.text(xi, v + 0.06, f"{v:.3f}個\n（{100 * v / t:.1f}%）", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{s}mm" for s in sds])
    ax.set_xlabel("かたまりの広がり（中心からのずれの標準偏差）")
    ax.set_ylim(0, 4.8); ax.set_ylabel("1枚あたりの欠点の数（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("かたまりが狭いほど、少なく見る（20cm角）")
    save(fig, "a2281_back_calc_by_spread.png", SRC.replace("企画124の共通の場（場の種2277）", "かたまりの場を場面の種2281で作り直した") +
         "。括弧は本当の平均に対する割合")

    # ---- 図3：不良の部品1個に入った欠点の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xk = np.arange(10); w = 0.38
    ax.bar(xk - w / 2, dist["rand"]["share_by_defects_pct_1to10plus"], w, color=BLUE, label="でたらめ")
    ax.bar(xk + w / 2, dist["clus"]["share_by_defects_pct_1to10plus"], w, color=ORANGE, label="かたまり")
    ax.set_xticks(xk); ax.set_xticklabels([str(k + 1) for k in range(9)] + ["10以上"])
    ax.set_xlabel("不良の部品1個に入った欠点の数（個）"); ax.set_ylabel("不良の部品のうちの割合（%）")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("かたまると、1つの不良の部品に欠点が何個も入る（20cm角）")
    save(fig, "a2281_defects_per_bad_part.png", SRC)

    with open(RES / "a2281_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
