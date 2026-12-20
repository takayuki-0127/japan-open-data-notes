"""2277 2m×1mの板に欠点が平均4個でたらめに散らばるとき、20cm角の部品を50個切ると、欠点のない部品は何%なのか？（板の欠点）

企画124の共通の場（場の種2277）の、でたらめに散らばる欠点（rand）を使う。
20cm 角の部品（長さに10個×幅に5個＝50個、余りなし）を板10,000枚から切り、
欠点を点（中心）として、欠点が0個の部品の割合を数える。式 exp(−4×0.04÷2) と照らす。
確かめ：場の種を変える（22771〜22774）、部品を10cm・30cm にする。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, part_counts, part_of_point, grid, formula_good, field_check, q_inv, FIELD_EXPECTED, PLATES,
                    L_MM, W_MM, PLATE_AREA, MEAN_DEFECTS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2277
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def size_row(f, a_cm, name):
    nx, ny, ox, oy, a = grid(a_cm)
    cnt = part_counts(f, a_cm)
    lam = float(f["n"].mean())
    good = float(np.mean(cnt == 0))
    return {"field": name, "part_cm": a_cm, "parts_per_plate": nx * ny, "parts_total": int(cnt.size),
            "good_parts": int((cnt == 0).sum()), "good_pct": 100 * good,
            "formula_pct": 100 * formula_good(MEAN_DEFECTS, a_cm),
            "formula_actual_mean_pct": 100 * formula_good(lam, a_cm),
            "sim_minus_formula_pt": 100 * (good - formula_good(MEAN_DEFECTS, a_cm)),
            "sim_minus_formula_actual_pt": 100 * (good - formula_good(lam, a_cm)),
            "mean_defects_per_plate": lam, "defects_in_margin": int(f["n"].sum() - cnt.sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R = F["rand"]

    # ---- 主：20cm ----
    cnt = part_counts(R, 20)                 # 板×部品（10,000×50）
    good_per_plate = (cnt == 0).sum(axis=1)  # 1枚あたりの良品の個数
    p_f = formula_good(MEAN_DEFECTS, 20)
    lam = float(R["n"].mean())
    main = size_row(R, 20, "rand")
    main["good_per_plate"] = summ(good_per_plate)
    main["formula_good_per_plate"] = 50 * p_f
    main["formula_exponent"] = -MEAN_DEFECTS * 0.04 / 2
    main["plates_all_50_good_pct"] = float(100 * np.mean(good_per_plate == 50))
    main["formula_plates_all_50_good_pct"] = 100 * math.exp(-MEAN_DEFECTS)
    main["plates_good_le_45_pct"] = float(100 * np.mean(good_per_plate <= 45))
    # 1枚あたりの良品の個数の分布（シミュレーション）と、式（50個がそれぞれ確率 p で良品になる二項分布）
    k = np.arange(51)
    hist = np.bincount(good_per_plate, minlength=51)
    binom = np.array([math.comb(50, int(i)) * p_f ** int(i) * (1 - p_f) ** (50 - int(i)) for i in k])
    dist_rows = [{"good_parts": int(i), "plates": int(hist[i]), "plates_pct": float(100 * hist[i] / PLATES),
                  "formula_pct": float(100 * binom[i])} for i in k]
    main["formula_good_per_plate_sd"] = math.sqrt(50 * p_f * (1 - p_f))
    out["main"] = main
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：部品10cm・30cm（同じ場） ----
    sizes = [size_row(R, a, "rand") for a in (10, 20, 30)]
    out["sizes"] = sizes

    # ---- 確かめ：場の種を変える（記事番号×10＋k） ----
    seeds = [{"seed": 2277, **size_row(R, 20, "rand")}]
    for kk in range(1, 5):
        s = NO * 10 + kk
        seeds.append({"seed": s, **size_row(make_field(seed=s)["rand"], 20, "rand")})
    out["seeds"] = seeds
    gs = [r["good_pct"] for r in seeds[1:]]
    out["seeds_summary"] = {"min_good_pct": min(gs), "max_good_pct": max(gs),
                            "max_abs_minus_formula_pt": max(abs(r["sim_minus_formula_pt"]) for r in seeds),
                            "max_abs_minus_formula_actual_pt": max(abs(r["sim_minus_formula_actual_pt"]) for r in seeds)}
    print("seeds", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "sizes.csv", sizes)
    wcsv(RES / "seeds.csv", seeds)
    wcsv(DATA / "good_per_plate_dist.csv", dist_rows)
    # 例の板（1・2枚目）の欠点と、入った部品の番号（列×5＋行）
    ex = R["plate"] < 2
    kpart = part_of_point(R["x"][ex], R["y"][ex], 20)
    wcsv(DATA / "example_plates.csv", [{"plate": int(pl) + 1, "x_mm": float(x), "y_mm": float(y), "part": int(kp)}
                                       for pl, x, y, kp in zip(R["plate"][ex], R["x"][ex], R["y"][ex], kpart)])

    # ---- 図1：例の板2枚（20cm 角50個、欠点のある部品に色） ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.4))
    for ax, pl in zip(axes, (0, 1)):
        mm = R["plate"] == pl
        c = cnt[pl]
        for i in range(10):
            for j in range(5):
                bad = c[i * 5 + j] > 0
                ax.add_patch(Rectangle((i * 200, j * 200), 200, 200, facecolor=ORANGE if bad else "white",
                                       alpha=0.35 if bad else 1, edgecolor=GRAY, lw=0.8))
        ax.scatter(R["x"][mm], R["y"][mm], s=28, color=INK, zorder=3)
        ax.set_xlim(0, L_MM); ax.set_ylim(0, W_MM); ax.set_aspect("equal")
        ax.set_xlabel("長さの向き（mm）", fontsize=9); ax.set_ylabel("幅の向き（mm）", fontsize=9)
        ax.set_title(f"{pl + 1}枚目の板：欠点{int(R['n'][pl])}個、欠点のある部品{int((c > 0).sum())}個、良品{int((c == 0).sum())}個",
                     fontsize=11)
    fig.suptitle("20cm 角の部品50個（色付きは欠点の入った部品、黒い点は欠点）", y=1.0)
    fig.tight_layout()
    save(fig, f"a{NO}_example_plates.png", SRC)

    # ---- 図2：1枚あたりの良品の個数の分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    kk = np.arange(38, 51)
    ax.bar(kk, 100 * hist[kk] / PLATES, color=BLUE, width=0.7, label="シミュレーション（板10,000枚）")
    ax.plot(kk, 100 * binom[kk], "o-", color=ORANGE, ms=5, lw=1.2, label="式（50個がそれぞれ92.312%で良品）")
    ax.set_xticks(kk)
    ax.set_xlabel("1枚の板から取れた良品の個数（50個のうち）")
    ax.set_ylabel("板の割合（%）")
    ax.set_ylim(0, max(100 * hist.max() / PLATES, 100 * binom.max()) * 1.18)
    ax.set_title(f"1枚あたりの良品は平均{main['good_per_plate']['mean']:.3f}個（いちばん少ない板で{int(good_per_plate.min())}個）",
                 fontsize=11.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_good_per_plate.png", SRC)

    # ---- 図3：式との照らし（種と部品の大きさ） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    xs = np.arange(len(seeds))
    ax.plot(xs, [r["good_pct"] for r in seeds], "o", color=BLUE, ms=8, label="シミュレーション")
    ax.plot(xs, [r["formula_actual_mean_pct"] for r in seeds], "x", color=GREEN, ms=8, mew=2,
            label="その場の実際の平均で入れた式")
    ax.axhline(100 * p_f, color=ORANGE, lw=1.2, ls="--", label=f"式 exp(−0.08)＝{100 * p_f:.3f}%")
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['seed']}" + ("\n（主）" if r["seed"] == NO else "") for r in seeds], fontsize=9)
    ax.set_xlabel("場の種"); ax.set_ylabel("20cm 角の良品の割合（%）")
    ax.set_ylim(92.1, 92.6)
    ax.set_title("場の種を変える（20cm）", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax = axes[1]
    xs = np.arange(3)
    d1 = [r["sim_minus_formula_pt"] for r in sizes]
    d2 = [r["sim_minus_formula_actual_pt"] for r in sizes]
    ax.bar(xs - 0.18, d1, width=0.34, color=ORANGE, label="式（平均4個）との差")
    ax.bar(xs + 0.18, d2, width=0.34, color=GREEN, label="実際の平均で入れた式との差")
    ax.axhline(0, color=INK, lw=0.8)
    for i in range(3):
        ax.text(i - 0.18, d1[i] + 0.004, f"{d1[i]:+.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, d2[i] + (0.004 if d2[i] >= 0 else -0.012), f"{d2[i]:+.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(["10cm 角", "20cm 角", "30cm 角"])
    ax.set_ylabel("シミュレーション − 式（ポイント）")
    ax.set_ylim(-0.05, 0.4)
    ax.set_title("部品の大きさを変える（場の種2277）", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_vs_formula.png", SRC)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
