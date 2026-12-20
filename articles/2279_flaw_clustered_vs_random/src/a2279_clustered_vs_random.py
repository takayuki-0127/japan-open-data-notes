"""2279 欠点の数の平均が同じ4個でも、かたまって集まると、20cm角の良品の割合は何ポイント上がるのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめに散らばる欠点（rand）と、かたまって集まる欠点（clus）を比べる。
どちらも1枚あたりの欠点の数の平均は4個。20cm 角の部品50個で、欠点を点（中心）として良品の割合を数える。
確かめ（場面の種2279 で場を作り直す）：かたまりの広がり cl_sd＝20・40・80・160・320mm、
かたまりの大きさ（cl_mean, cl_extra）＝(2.0, 1.0)・(1.0, 3.0)・(0.5, 7.0)。部品10cm・40cm は共通の場で数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, part_counts, formula_good, field_check, FIELD_EXPECTED, PLATES,
                    L_MM, W_MM, MEAN_DEFECTS, PART_SIZES_CM, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2279
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def stats(f, a_cm):
    cnt = part_counts(f, a_cm)
    bad = cnt > 0
    return {"good_pct": float(100 * np.mean(cnt == 0)),
            "bad_parts_per_plate": float(bad.sum(axis=1).mean()),
            "defects_per_bad_part": float(cnt[bad].sum() / bad.sum()),
            "defects_in_parts_per_plate": float(cnt.sum(axis=1).mean()),
            "mean_defects_per_plate": float(f["n"].mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R, C = F["rand"], F["clus"]

    # ---- 主：20cm ----
    sr, sc = stats(R, 20), stats(C, 20)
    out["main"] = {"rand": sr, "clus": sc, "diff_pt": sc["good_pct"] - sr["good_pct"],
                   "formula_rand_pct": 100 * formula_good(MEAN_DEFECTS, 20),
                   "bad_parts_ratio_clus_over_rand": sc["bad_parts_per_plate"] / sr["bad_parts_per_plate"],
                   "rand_clean_plate_pct": float(100 * np.mean(R["n"] == 0)),
                   "clus_clean_plate_pct": float(100 * np.mean(C["n"] == 0)),
                   "clus_clusters_total": int(C["c"].sum()),
                   "clus_mean_defects_per_cluster": float(C["n"].sum() / C["c"].sum())}
    # 部品の大きさ（共通の場）
    sizes = []
    for a in PART_SIZES_CM:
        a_r, a_c = stats(R, a), stats(C, a)
        sizes.append({"part_cm": a, "rand_good_pct": a_r["good_pct"], "clus_good_pct": a_c["good_pct"],
                      "diff_pt": a_c["good_pct"] - a_r["good_pct"], "formula_rand_pct": 100 * formula_good(MEAN_DEFECTS, a),
                      "rand_bad_parts_per_plate": a_r["bad_parts_per_plate"], "clus_bad_parts_per_plate": a_c["bad_parts_per_plate"],
                      "rand_defects_per_bad_part": a_r["defects_per_bad_part"], "clus_defects_per_bad_part": a_c["defects_per_bad_part"]})
    out["sizes"] = sizes
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：かたまりの広がり（種2279） ----
    spread = []
    for sd in (20, 40, 80, 160, 320):
        f = make_field(seed=NO, cl_sd=float(sd))
        s_c, s_r = stats(f["clus"], 20), stats(f["rand"], 20)
        s40c = stats(f["clus"], 40)
        spread.append({"cl_sd_mm": sd, "clus_good20_pct": s_c["good_pct"], "rand_good20_pct": s_r["good_pct"],
                       "diff20_pt": s_c["good_pct"] - s_r["good_pct"], "clus_mean_defects_per_plate": s_c["mean_defects_per_plate"],
                       "clus_defects_per_bad_part20": s_c["defects_per_bad_part"], "clus_good40_pct": s40c["good_pct"]})
    out["spread"] = spread
    # ---- 確かめ：かたまりの大きさ（種2279、1枚平均4個のまま） ----
    csize = []
    for cm, ce in ((2.0, 1.0), (1.0, 3.0), (0.5, 7.0)):
        f = make_field(seed=NO, cl_mean=cm, cl_extra=ce)
        s_c, s_r = stats(f["clus"], 20), stats(f["rand"], 20)
        csize.append({"cl_mean": cm, "cl_extra": ce, "defects_per_cluster_expected": 1 + ce,
                      "clus_good20_pct": s_c["good_pct"], "rand_good20_pct": s_r["good_pct"],
                      "diff20_pt": s_c["good_pct"] - s_r["good_pct"], "clus_mean_defects_per_plate": s_c["mean_defects_per_plate"],
                      "clus_clean_plate_pct": float(100 * np.mean(f["clus"]["n"] == 0))})
    out["cluster_size"] = csize
    print("checks", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "sizes.csv", sizes)
    wcsv(RES / "spread.csv", spread)
    wcsv(RES / "cluster_size.csv", csize)
    # 1枚あたりの欠点のある部品の数の分布（20cm）
    br = (part_counts(R, 20) > 0).sum(axis=1)
    bc = (part_counts(C, 20) > 0).sum(axis=1)
    mx = int(max(br.max(), bc.max()))
    hr, hc = np.bincount(br, minlength=mx + 1), np.bincount(bc, minlength=mx + 1)
    dist = [{"bad_parts": k, "rand_plates": int(hr[k]), "clus_plates": int(hc[k])} for k in range(mx + 1)]
    wcsv(DATA / "bad_parts_per_plate_dist.csv", dist)
    # 例の板（でたらめ・かたまりの、それぞれ欠点が4個以上ある最初の板）
    ex_r = int(np.flatnonzero(R["n"] >= 4)[0]); ex_c = int(np.flatnonzero(C["n"] >= 4)[0])
    rows = []
    for nm, f, pl in (("rand", R, ex_r), ("clus", C, ex_c)):
        m = f["plate"] == pl
        rows += [{"field": nm, "plate": pl + 1, "x_mm": float(x), "y_mm": float(y)} for x, y in zip(f["x"][m], f["y"][m])]
    wcsv(DATA / "example_plates.csv", rows)

    # ---- 図1：例の板 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.4))
    for ax, (nm, f, pl, lab) in zip(axes, (("rand", R, ex_r, "でたらめに散らばる"), ("clus", C, ex_c, "かたまって集まる"))):
        m = f["plate"] == pl
        cn = part_counts(f, 20)[pl]
        for i in range(10):
            for j in range(5):
                b = cn[i * 5 + j] > 0
                ax.add_patch(Rectangle((i * 200, j * 200), 200, 200, facecolor=ORANGE if b else "white",
                                       alpha=0.35 if b else 1, edgecolor=GRAY, lw=0.8))
        ax.scatter(f["x"][m], f["y"][m], s=24, color=INK, zorder=3)
        ax.set_xlim(0, L_MM); ax.set_ylim(0, W_MM); ax.set_aspect("equal")
        ax.set_xlabel("長さの向き（mm）", fontsize=9); ax.set_ylabel("幅の向き（mm）", fontsize=9)
        ax.set_title(f"{lab}（{pl + 1}枚目）：欠点{int(f['n'][pl])}個、欠点のある部品{int((cn > 0).sum())}個", fontsize=11)
    fig.suptitle("例の板：20cm 角の部品50個（色付きは欠点の入った部品）", y=1.0)
    fig.tight_layout()
    save(fig, f"a{NO}_example_plates.png", SRC)

    # ---- 図2：部品の大きさごとの良品の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(PART_SIZES_CM)); w = 0.36
    vr = [x["rand_good_pct"] for x in sizes]; vc = [x["clus_good_pct"] for x in sizes]
    ax.bar(xs - w / 2, vr, width=w, color=BLUE, label="でたらめに散らばる")
    ax.bar(xs + w / 2, vc, width=w, color=GREEN, label="かたまって集まる")
    for i, x in enumerate(sizes):
        ax.text(i - w / 2, vr[i] + 1, f"{vr[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, vc[i] + 1, f"{vc[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(i, 4, f"+{x['diff_pt']:.2f}\nポイント", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs); ax.set_xticklabels([f"{a}cm 角" for a in PART_SIZES_CM])
    ax.set_ylabel("良品の割合（%）"); ax.set_ylim(0, 110)
    ax.set_title("1枚あたりの欠点の平均はどちらも約4個（板10,000枚）", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper right", ncol=2)
    save(fig, f"a{NO}_good_by_size.png", SRC)

    # ---- 図3：かたまりの広がりと大きさ（種2279） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    sds = [x["cl_sd_mm"] for x in spread]
    ax.plot(sds, [x["clus_good20_pct"] for x in spread], "o-", color=GREEN, ms=7, label="かたまって集まる")
    ax.plot(sds, [x["rand_good20_pct"] for x in spread], color=BLUE, lw=1.2, label="でたらめ（同じ種の場）")
    ax.axhline(100 * formula_good(MEAN_DEFECTS, 20), color=ORANGE, lw=1, ls="--", label="式 exp(−0.08)＝92.312%")
    ax.axvline(200, color=GRAY, lw=0.8, ls=":")
    ax.text(205, 95.8, "部品の1辺\n200mm", fontsize=8.5, color=GRAY, va="top")
    for x in spread:
        ax.annotate(f"{x['clus_good20_pct']:.3f}", (x["cl_sd_mm"], x["clus_good20_pct"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(sds); ax.set_xticklabels([str(s) for s in sds])
    ax.minorticks_off()
    ax.set_xlabel("かたまりの広がり（中心からのずれの標準偏差、mm）")
    ax.set_ylabel("20cm 角の良品の割合（%）"); ax.set_ylim(91.5, 98.2)
    ax.set_title("広がるほど、でたらめに近づく", fontsize=11.5)
    lg = ax.legend(fontsize=8.5, frameon=True, framealpha=1, loc="upper right")
    lg.get_frame().set_edgecolor("white"); lg.set_zorder(5)
    ax = axes[1]
    labs = [f"{x['defects_per_cluster_expected']:g}個\n（1枚{x['cl_mean']:g}かたまり）" for x in csize]
    vals = [x["clus_good20_pct"] for x in csize]
    ax.plot(range(3), vals, "o", color=GREEN, ms=9, label="かたまって集まる")
    ax.axhline(csize[0]["rand_good20_pct"], color=BLUE, lw=1.2, label="でたらめ（同じ種の場）")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9); ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel("かたまり1つの欠点の数の平均"); ax.set_ylabel("20cm 角の良品の割合（%）")
    ax.set_ylim(90, 99.5)
    ax.set_title("大きなかたまりほど良品が増える", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_spread_and_size.png", SRC)
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
