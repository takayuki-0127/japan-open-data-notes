"""2286 1枚あたりの欠点が板ごとに2〜6個と違うと、良品の割合は、
どの板も4個として計算した値よりどれだけ高くなるのか？（板の欠点）

場面の種2286 で作り直す。①板ごとの平均 λ＝2〜6 の一様（連続）②欠点の数＝平均 λ のでたらめな回数
③x（0〜2000 の一様）④y（0〜1000 の一様）。板は200,000枚（差が小さいため増やした）。
20cm・40cm（主）・50cm の良品の割合を、どの板も4個とした式 exp(−4×部品の面積÷2m²) と比べる。
板ごとに違うときの式＝(exp(−lo·k)−exp(−hi·k))÷((hi−lo)·k)（k＝部品の面積÷2m²）。
メモリを抑えるため、板を40,000枚ずつ5つに分けて数える（乱数は200,000枚分を先にまとめて引く）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (part_counts, grid, formula_good, field_check, FIELD_EXPECTED, L_MM, W_MM, PLATE_AREA,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SEED = 2286
PLATES2 = 200_000
CHUNK = 40_000
SIZES = (20, 40, 50)
SRC = "出典：作成者が置いた架空のデータ（記事2286）。板200,000枚、場面の種2286"


def varlam_field(seed=SEED, plates=PLATES2, lo=2.0, hi=6.0):
    rng = np.random.default_rng(seed)
    lam = rng.uniform(lo, hi, plates)
    n = rng.poisson(lam)
    N = int(n.sum())
    x = rng.uniform(0.0, L_MM, N)
    y = rng.uniform(0.0, W_MM, N)
    return {"plate": np.repeat(np.arange(plates), n), "x": x, "y": y, "n": n, "lam": lam}


def good_by_plate(f, a_cm):
    """板ごとの良品の部品の数（板を CHUNK 枚ずつに分けて数える）"""
    nx, ny, *_ = grid(a_cm)
    plates = len(f["n"])
    out = np.zeros(plates, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(f["n"])])
    for p0 in range(0, plates, CHUNK):
        p1 = min(p0 + CHUNK, plates)
        s0, s1 = starts[p0], starts[p1]
        sub = {"plate": f["plate"][s0:s1] - p0, "x": f["x"][s0:s1], "y": f["y"][s0:s1]}
        out[p0:p1] = (part_counts(sub, a_cm, plates=p1 - p0) == 0).sum(axis=1)
    return out, nx * ny


def formula_mix(lo, hi, k):
    if hi == lo:
        return float(np.exp(-lo * k))
    return float((np.exp(-lo * k) - np.exp(-hi * k)) / ((hi - lo) * k))


def measure(lo, hi, keep=False):
    f = varlam_field(lo=lo, hi=hi)
    row = {"lo": lo, "hi": hi, "plates": PLATES2, "total_defects": int(f["n"].sum()), "mean_per_plate": float(f["n"].mean()),
           "clean_plate_pct": float(100 * np.mean(f["n"] == 0)),
           "formula_clean_4_pct": float(100 * np.exp(-4.0)), "formula_clean_mix_pct": 100 * formula_mix(lo, hi, 1.0)}
    row["clean_ratio_to_formula4"] = row["clean_plate_pct"] / row["formula_clean_4_pct"]
    per = {}
    for a in SIZES:
        gp, npart = good_by_plate(f, a)
        k = (a * 10.0) ** 2 / PLATE_AREA
        sim = 100 * gp.sum() / (PLATES2 * npart)
        frac = gp / npart
        se = 100 * frac.std(ddof=1) / np.sqrt(PLATES2)   # 板をひとまとまりとした標準誤差（ポイント）
        se10k = 100 * frac.std(ddof=1) / np.sqrt(10_000)
        row[f"{a}cm"] = {"sim_pct": float(sim), "formula_4_pct": 100 * formula_good(4.0, a), "formula_mix_pct": 100 * formula_mix(lo, hi, k),
                         "diff_vs_formula4_pts": float(sim - 100 * formula_good(4.0, a)),
                         "formula_mix_minus_formula4_pts": 100 * (formula_mix(lo, hi, k) - formula_good(4.0, a)),
                         "sim_minus_formula_mix_pts": float(sim - 100 * formula_mix(lo, hi, k)),
                         "formula4_at_actual_mean_pct": 100 * formula_good(float(f["n"].mean()), a),
                         "se_pts_200k": float(se), "se_pts_if_10k_plates": float(se10k)}
        per[a] = frac
    return row, (f["lam"], per) if keep else None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    main_row, keep = measure(2.0, 6.0, keep=True)
    lam, per = keep
    rows = [main_row]
    for lo, hi in ((3.0, 5.0), (0.0, 8.0), (4.0, 4.0)):
        rows.append(measure(lo, hi)[0])
    out["main"] = main_row
    out["by_width"] = rows
    out["note"] = {"seed": SEED, "plates": PLATES2, "chunk_plates": CHUNK,
                   "4.0-4.0": "どの板も平均4（確かめ。同じ種・同じ引き方）",
                   "se": "板ごとの良品の割合の標準偏差÷√板の数（板の中の部品はひとまとまり）"}

    # ---- 板の平均 λ ごとの40cm の良品の割合（0.25刻み） ----
    edges = np.arange(2.0, 6.0001, 0.25)
    b = np.clip(np.digitize(lam, edges) - 1, 0, len(edges) - 2)
    bins = []
    for i in range(len(edges) - 1):
        m = b == i
        mid = (edges[i] + edges[i + 1]) / 2
        bins.append({"lam_lo": float(edges[i]), "lam_hi": float(edges[i + 1]), "plates": int(m.sum()),
                     "good40_pct": float(100 * per[40][m].mean()), "formula_at_mid_pct": float(100 * np.exp(-mid * 0.08)),
                     "good20_pct": float(100 * per[20][m].mean()), "good50_pct": float(100 * per[50][m].mean())})
    out["by_plate_lambda_40cm"] = bins

    # ---- 書き出し ----
    with open(RES / "a2286_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    with open(RES / "by_width.csv", "w", encoding="utf-8") as fo:
        ks = ["sim_pct", "formula_4_pct", "formula_mix_pct", "diff_vs_formula4_pts", "sim_minus_formula_mix_pts", "se_pts_200k"]
        fo.write("lo,hi,mean_per_plate,clean_plate_pct,formula_clean_mix_pct," + ",".join(f"{k}_{a}cm" for a in SIZES for k in ks) + "\n")
        for r in rows:
            fo.write(f"{r['lo']:.1f},{r['hi']:.1f},{r['mean_per_plate']:.6f},{r['clean_plate_pct']:.6f},{r['formula_clean_mix_pct']:.6f},"
                     + ",".join(f"{r[f'{a}cm'][k]:.6f}" for a in SIZES for k in ks) + "\n")
    with open(DATA / "good_by_plate_lambda.csv", "w", encoding="utf-8") as fo:
        fo.write("lam_lo,lam_hi,plates,good20_pct,good40_pct,good50_pct,formula40_at_mid_pct\n")
        for r in bins:
            fo.write(f"{r['lam_lo']:.2f},{r['lam_hi']:.2f},{r['plates']},{r['good20_pct']:.4f},{r['good40_pct']:.4f},"
                     f"{r['good50_pct']:.4f},{r['formula_at_mid_pct']:.4f}\n")

    m = main_row
    # ---- 図1：大きさごとの差（ポイント） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    xs = np.arange(len(SIZES))
    d = [m[f"{a}cm"]["diff_vs_formula4_pts"] for a in SIZES]
    fm = [m[f"{a}cm"]["formula_mix_minus_formula4_pts"] for a in SIZES]
    se = [2 * m[f"{a}cm"]["se_pts_200k"] for a in SIZES]
    ax.bar(xs - 0.18, d, width=0.36, color=BLUE, yerr=se, capsize=4, ecolor=INK, label="数えた値（ひげは±2×標準誤差）")
    ax.bar(xs + 0.18, fm, width=0.36, color=LIGHT, label="板ごとに違うときの式")
    for x, v, e in zip(xs, d, se):
        ax.text(x - 0.18, v + e + 0.015, f"+{v:.3f}", ha="center", fontsize=9)
    for x, v in zip(xs, fm):
        ax.text(x + 0.18, v + 0.015, f"+{v:.3f}", ha="center", fontsize=9, color="#4a6e9a")
    ax.set_xticks(xs); ax.set_xticklabels([f"{a}cm 角\n（4個の式 {m[f'{a}cm']['formula_4_pct']:.3f}%）" for a in SIZES], fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(0, max(max(d), max(fm)) * 1.3)
    ax.set_ylabel("どの板も4個とした式との差（ポイント）")
    ax.set_title("板ごとの平均が2〜6個：良品の割合は4個の式より高い（板200,000枚）", fontsize=11.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2286_diff_by_size.png", SRC + "。板ごとの平均は2〜6の一様")

    # ---- 図2：板の平均ごとの40cm の良品の割合 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    mids = [(r["lam_lo"] + r["lam_hi"]) / 2 for r in bins]
    ax.plot(mids, [r["good40_pct"] for r in bins], "o", color=BLUE, ms=5, label="数えた値（板の平均0.25刻み）")
    lg = np.linspace(2, 6, 200)
    ax.plot(lg, 100 * np.exp(-lg * 0.08), color=GRAY, lw=1.2, label="exp(−板の平均×0.08)")
    ax.plot([2, 6], [100 * np.exp(-2 * 0.08), 100 * np.exp(-6 * 0.08)], color=ORANGE, lw=1, ls=":", label="両端を結ぶ直線")
    ax.axhline(m["40cm"]["sim_pct"], color=BLUE, lw=1, ls="--")
    ax.axhline(m["40cm"]["formula_4_pct"], color=INK, lw=1, ls="--")
    ax.text(5.95, m["40cm"]["sim_pct"] + 0.4, f"全体の良品の割合 {m['40cm']['sim_pct']:.3f}%", ha="right", fontsize=9, color=BLUE)
    ax.text(5.95, m["40cm"]["formula_4_pct"] - 1.0, f"4個の式 {m['40cm']['formula_4_pct']:.3f}%", ha="right", fontsize=9)
    ax.set_xlabel("板ごとの平均の欠点の数（個）"); ax.set_ylabel("40cm 角の良品の割合（%）")
    ax.set_title("板ごとの平均と40cm 角の良品の割合（曲線は下にふくらむ）", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a2286_good_by_plate_mean.png", SRC + "。板ごとの平均は2〜6の一様")

    # ---- 図3：振れの幅を変える（40cm） ----
    order = [r for r in rows]
    labs = [f"{r['lo']:g}〜{r['hi']:g}個" if r["lo"] != r["hi"] else "どの板も4個\n（確かめ）" for r in order]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    xs = np.arange(len(order))
    v = [r["40cm"]["diff_vs_formula4_pts"] for r in order]
    f2 = [r["40cm"]["formula_mix_minus_formula4_pts"] for r in order]
    e2 = [2 * r["40cm"]["se_pts_200k"] for r in order]
    ax.bar(xs - 0.18, v, width=0.36, color=BLUE, yerr=e2, capsize=4, ecolor=INK, label="数えた値（ひげは±2×標準誤差）")
    ax.bar(xs + 0.18, f2, width=0.36, color=LIGHT, label="板ごとに違うときの式")
    for x, vv, ee in zip(xs, v, e2):
        ax.text(x - 0.18, max(vv, 0) + ee + 0.03, f"{vv:+.3f}", ha="center", fontsize=9)
    for x, vv in zip(xs, f2):
        ax.text(x + 0.18, vv + 0.03, f"{vv:+.3f}", ha="center", fontsize=9, color="#4a6e9a")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("40cm 角：4個の式との差（ポイント）")
    ax.set_ylim(min(0, min(v)) - 0.2, max(v) * 1.25)
    ax.set_title("板ごとの平均の振れの幅と、40cm 角の良品の割合の差", fontsize=11.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2286_by_width.png", SRC + "。幅ごとに同じ種で作り直した")
    print(json.dumps({f"{a}cm": m[f"{a}cm"] for a in SIZES}, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
