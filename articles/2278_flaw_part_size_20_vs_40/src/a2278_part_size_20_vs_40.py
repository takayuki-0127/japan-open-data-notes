"""2278 部品を20cm角から40cm角にすると、良品の割合は何%から何%に下がるのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめに散らばる欠点（rand）を使う。
部品の大きさを10・20・30・40・50cm 角に変え、欠点を点（中心）として良品の割合を数える。
主は20cm→40cm。面積が4倍のとき、良品の割合は式どおりなら4乗になり、
不良の割合（1−良品）は4倍にならないことを数える。
確かめ：かたまって集まる欠点の場（clus）、場の種を変える（22781〜22784）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, grid, formula_good, field_check, FIELD_EXPECTED, PLATES,
                    PLATE_AREA, MEAN_DEFECTS, PART_SIZES_CM, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2278
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def good(f, a_cm):
    return float(np.mean(part_counts(f, a_cm) == 0))


def by_size(f, name):
    rows = []
    g20 = good(f, 20)
    for a in PART_SIZES_CM:
        nx, ny, ox, oy, am = grid(a)
        g = good(f, a)
        fo = formula_good(MEAN_DEFECTS, a)
        rows.append({"field": name, "part_cm": a, "parts_per_plate": nx * ny, "area_ratio_to_20cm": (a / 20) ** 2,
                     "good_pct": 100 * g, "bad_pct": 100 * (1 - g), "formula_good_pct": 100 * fo,
                     "formula_bad_pct": 100 * (1 - fo), "bad_ratio_to_20cm": (1 - g) / (1 - g20),
                     "good20_pow_area_ratio_pct": 100 * g20 ** ((a / 20) ** 2),
                     "used_area_pct": 100 * nx * ny * am * am / PLATE_AREA,
                     "good_parts_per_plate": float(np.mean((part_counts(f, a) == 0).sum(axis=1))),
                     "defects_per_bad_part": float(part_counts(f, a).sum() / (part_counts(f, a) > 0).sum()),
                     "parts_with_2plus_pct": float(100 * np.mean(part_counts(f, a) >= 2))})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R, C = F["rand"], F["clus"]

    rand_rows = by_size(R, "rand")
    clus_rows = by_size(C, "clus")
    r = {x["part_cm"]: x for x in rand_rows}
    c = {x["part_cm"]: x for x in clus_rows}
    f20, f40 = formula_good(MEAN_DEFECTS, 20), formula_good(MEAN_DEFECTS, 40)
    out["main"] = {
        "rand_good20_pct": r[20]["good_pct"], "rand_good40_pct": r[40]["good_pct"],
        "rand_diff_pt": r[40]["good_pct"] - r[20]["good_pct"],
        "rand_bad20_pct": r[20]["bad_pct"], "rand_bad40_pct": r[40]["bad_pct"],
        "rand_bad_ratio_40_over_20": r[40]["bad_pct"] / r[20]["bad_pct"],
        "rand_good20_pow4_pct": 100 * (r[20]["good_pct"] / 100) ** 4,
        "formula_good20_pct": 100 * f20, "formula_good40_pct": 100 * f40, "formula_diff_pt": 100 * (f40 - f20),
        "formula_good20_pow4_pct": 100 * f20 ** 4,
        "formula_bad_ratio_40_over_20": (1 - f40) / (1 - f20),
        "area_ratio": 4.0,
        "rand_good_parts_per_plate_20": r[20]["good_parts_per_plate"], "rand_good_parts_per_plate_40": r[40]["good_parts_per_plate"],
        "clus_good20_pct": c[20]["good_pct"], "clus_good40_pct": c[40]["good_pct"],
        "clus_diff_pt": c[40]["good_pct"] - c[20]["good_pct"],
        "clus_bad_ratio_40_over_20": c[40]["bad_pct"] / c[20]["bad_pct"],
        "clus_good20_pow4_pct": 100 * (c[20]["good_pct"] / 100) ** 4,
        "rand_good40_minus_good20_pow4_pt": r[40]["good_pct"] - 100 * (r[20]["good_pct"] / 100) ** 4,
        "clus_good40_minus_good20_pow4_pt": c[40]["good_pct"] - 100 * (c[20]["good_pct"] / 100) ** 4,
    }
    out["by_size_rand"] = rand_rows
    out["by_size_clus"] = clus_rows
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：場の種を変える（記事番号×10＋k） ----
    seeds = []
    for s in [2277] + [NO * 10 + k for k in range(1, 5)]:
        f = R if s == 2277 else make_field(seed=s)["rand"]
        g20, g40 = good(f, 20), good(f, 40)
        seeds.append({"seed": s, "mean_defects_per_plate": float(f["n"].mean()), "good20_pct": 100 * g20,
                      "good40_pct": 100 * g40, "diff_pt": 100 * (g40 - g20), "bad_ratio_40_over_20": (1 - g40) / (1 - g20),
                      "good20_pow4_pct": 100 * g20 ** 4, "good40_minus_good20_pow4_pt": 100 * (g40 - g20 ** 4)})
    out["seeds"] = seeds
    d = [x["diff_pt"] for x in seeds[1:]]
    br = [x["bad_ratio_40_over_20"] for x in seeds[1:]]
    out["seeds_summary"] = {"diff_pt_min": min(d), "diff_pt_max": max(d), "bad_ratio_min": min(br), "bad_ratio_max": max(br),
                            "good40_min": min(x["good40_pct"] for x in seeds[1:]), "good40_max": max(x["good40_pct"] for x in seeds[1:])}
    print("seeds", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "by_size.csv", rand_rows + clus_rows)
    wcsv(RES / "seeds.csv", seeds)
    wcsv(DATA / "good_by_size.csv", [{"part_cm": a, "rand_good_pct": r[a]["good_pct"], "clus_good_pct": c[a]["good_pct"],
                                      "formula_good_pct": r[a]["formula_good_pct"], "rand_bad_pct": r[a]["bad_pct"],
                                      "formula_bad_pct": r[a]["formula_bad_pct"]} for a in PART_SIZES_CM])

    A = np.array(PART_SIZES_CM)
    # ---- 図1：大きさと良品の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    aa = np.linspace(8, 52, 200)
    ax.plot(aa, 100 * np.exp(-MEAN_DEFECTS * (aa * 10) ** 2 / PLATE_AREA), color=ORANGE, lw=1.3, ls="--",
            label="式 exp(−4×部品の面積÷2m²)")
    ax.plot(A, [r[a]["good_pct"] for a in A], "o", color=BLUE, ms=8, label="でたらめに散らばる（シミュレーション）")
    ax.plot(A, [c[a]["good_pct"] for a in A], "s", color=GREEN, ms=7, label="かたまって集まる（確かめ）")
    for a in A:
        ax.annotate(f"{r[a]['good_pct']:.3f}%", (a, r[a]["good_pct"]), textcoords="offset points", xytext=(-6, -16),
                    ha="center", fontsize=8.5, color=BLUE)
    ax.annotate("", xy=(40, r[40]["good_pct"]), xytext=(20, r[20]["good_pct"]),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
    ax.text(31, 87.5, f"20cm→40cm：{r[40]['good_pct'] - r[20]['good_pct']:+.3f}ポイント".replace("-", "−"), fontsize=10, ha="left")
    ax.set_xticks(A); ax.set_xticklabels([f"{a}cm 角" for a in A])
    ax.set_xlabel("部品の大きさ"); ax.set_ylabel("良品の割合（%）")
    ax.set_ylim(55, 101)
    ax.set_title("部品を大きくすると良品の割合が下がる（板10,000枚、平均4個）", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, f"a{NO}_good_by_size.png", SRC)

    # ---- 図2：面積は4倍でも、不良の割合は4倍にならない ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ar = np.array([(a / 20) ** 2 for a in A])
    ax.plot(ar, ar, color=GRAY, lw=1.2, ls=":", label="面積の比どおり（不良の割合が面積に比例）")
    ax.plot(ar, [r[a]["formula_bad_pct"] / r[20]["formula_bad_pct"] for a in A], color=ORANGE, lw=1.3, ls="--",
            marker="x", ms=7, label="式で出した不良の割合の比")
    ax.plot(ar, [r[a]["bad_ratio_to_20cm"] for a in A], "o", color=BLUE, ms=8, label="シミュレーション（でたらめ）")
    for a, x in zip(A, ar):
        ax.annotate(f"{r[a]['bad_ratio_to_20cm']:.2f}倍", (x, r[a]["bad_ratio_to_20cm"]), textcoords="offset points",
                    xytext=(10, -12) if a > 10 else (8, 6), fontsize=9, color=BLUE)
    ax.set_xticks(ar); ax.set_xticklabels([f"{x:g}倍\n（{a}cm）" for x, a in zip(ar, A)], fontsize=9)
    ax.set_xlabel("部品の面積（20cm 角に対する倍率）")
    ax.set_ylabel("不良の割合（20cm 角に対する倍率）")
    ax.set_xlim(0, 6.6); ax.set_ylim(0, 6.6)
    ax.set_title(f"40cm 角は面積4倍でも、不良の割合は{r[40]['bad_ratio_to_20cm']:.2f}倍"
                 f"（{r[20]['bad_pct']:.3f}%→{r[40]['bad_pct']:.3f}%）", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_bad_ratio_vs_area.png", SRC)

    # ---- 図3：場の種を変えたときの20cm→40cm ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(seeds))
    ax.plot(xs, [x["good20_pct"] for x in seeds], "o", color=BLUE, ms=8, label="20cm 角")
    ax.plot(xs, [x["good40_pct"] for x in seeds], "s", color=ORANGE, ms=8, label="40cm 角")
    ax.plot(xs, [x["good20_pow4_pct"] for x in seeds], "x", color=GREEN, ms=8, mew=2, label="20cm 角の割合の4乗")
    for i, x in enumerate(seeds):
        ax.text(i, (x["good20_pct"] + x["good40_pct"]) / 2, f"{x['diff_pt']:+.3f}\nポイント".replace("-", "−"), ha="center", va="center", fontsize=8.5)
    ax.axhline(100 * f20, color=BLUE, lw=0.8, ls="--"); ax.axhline(100 * f40, color=ORANGE, lw=0.8, ls="--")
    ax.text(-0.45, 100 * f20 + 0.4, "式 92.312%", fontsize=8, va="bottom", ha="left", color=BLUE)
    ax.text(-0.45, 100 * f40 - 0.4, "式 72.615%", fontsize=8, va="top", ha="left", color=ORANGE)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x['seed']}" + ("\n（主）" if x["seed"] == 2277 else "") for x in seeds], fontsize=9)
    ax.set_xlabel("場の種"); ax.set_ylabel("良品の割合（%）")
    ax.set_ylim(68, 96); ax.set_xlim(-0.5, len(seeds) - 0.4)
    ax.set_title("場の種を変えても、20cm→40cm の下がり方はほぼ同じ", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.33), ncol=3)
    save(fig, f"a{NO}_seeds.png", SRC)
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
