"""2287 10枚だけで数えた欠点の数で密度を見込むと、40cm角の良品の割合の見込みはどれだけ振れるのか？（板の欠点）

共通の場（場の種2277）の10,000枚を、番号の順に10枚ずつ1,000組に分ける。組ごとに1枚あたりの欠点の数 λ̂ を出し、
exp(−λ̂×0.08) を40cm 角の良品の割合の見込みとする。本当の良品の割合は、場の全部品で数えた値（でたらめ72.912%）。
確かめ：50枚ずつ200組、かたまりの場（本当の値89.828%）。場面の乱数は使わない（場面の種2287は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, field_check, q_inv, FIELD_EXPECTED, PLATE_AREA,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

A_CM = 40
K40 = (A_CM * 10.0) ** 2 / PLATE_AREA   # 0.08
SRC = "出典：作成者が置いた架空のデータ（記事2287）。共通の場の板10,000枚（乱数 seed 2277）"


def summarize(f, k, true_pct):
    lam_hat = f["n"].reshape(-1, k).mean(axis=1)
    est = 100 * np.exp(-lam_hat * K40)
    err = est - true_pct
    return {
        "plates_per_group": k, "groups": int(len(est)),
        "lam_hat_mean": float(lam_hat.mean()), "lam_hat_sd": float(lam_hat.std()), "formula_lam_hat_sd": float(np.sqrt(4.0 / k)),
        "est_mean_pct": float(est.mean()), "est_sd_pts": float(est.std()),
        "est_q10_pct": float(q_inv(est, 0.1)), "est_q90_pct": float(q_inv(est, 0.9)),
        "est_q50_pct": float(q_inv(est, 0.5)),
        "est_min_pct": float(est.min()), "est_max_pct": float(est.max()),
        "true_pct": float(true_pct), "est_mean_minus_true_pts": float(est.mean() - true_pct),
        "share_within_2pts_pct": float(100 * np.mean(np.abs(err) <= 2)),
        "share_off_over_5pts_pct": float(100 * np.mean(np.abs(err) > 5)),
        "share_below_true_pct": float(100 * np.mean(est < true_pct)),
    }, lam_hat, est


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R, C = F["rand"], F["clus"]
    true_r = 100 * float(np.mean(part_counts(R, A_CM) == 0))
    true_c = 100 * float(np.mean(part_counts(C, A_CM) == 0))
    res, keep = {}, {}
    for nm, f, tr in (("rand", R, true_r), ("clus", C, true_c)):
        for k in (10, 50):
            s, lam_hat, est = summarize(f, k, tr)
            res[f"{nm}_{k}plates"] = s
            keep[(nm, k)] = (lam_hat, est)
    out["main"] = res["rand_10plates"]
    out["checks"] = {k: v for k, v in res.items() if k != "rand_10plates"}
    out["formula"] = {"formula_good40_lam4_pct": float(100 * np.exp(-4 * K40)),
                      "formula_lam_hat_sd_10": float(np.sqrt(0.4)), "formula_lam_hat_sd_50": float(np.sqrt(0.08))}

    # ---- 書き出し ----
    with open(RES / "a2287_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    keys = ["plates_per_group", "groups", "lam_hat_mean", "lam_hat_sd", "formula_lam_hat_sd", "est_mean_pct", "est_sd_pts",
            "est_q10_pct", "est_q50_pct", "est_q90_pct", "est_min_pct", "est_max_pct", "true_pct", "est_mean_minus_true_pts",
            "share_within_2pts_pct", "share_off_over_5pts_pct", "share_below_true_pct"]
    with open(RES / "summary.csv", "w", encoding="utf-8") as fo:
        fo.write("field," + ",".join(keys) + "\n")
        for name, s in res.items():
            fo.write(name.split("_")[0] + "," + ",".join(f"{s[k]:.6f}" if isinstance(s[k], float) else str(s[k]) for k in keys) + "\n")
    with open(DATA / "groups_10plates.csv", "w", encoding="utf-8") as fo:
        fo.write("group,plates_from,plates_to,lam_hat_rand,est40_rand_pct,lam_hat_clus,est40_clus_pct\n")
        lr, er = keep[("rand", 10)]
        lc, ec = keep[("clus", 10)]
        for g in range(len(lr)):
            fo.write(f"{g + 1},{10 * g + 1},{10 * g + 10},{lr[g]:.1f},{er[g]:.4f},{lc[g]:.1f},{ec[g]:.4f}\n")

    m = res["rand_10plates"]
    # ---- 図1：でたらめの場、10枚ずつの見込み1,000組 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    est = keep[("rand", 10)][1]
    vals, cnts = np.unique(np.round(est, 6), return_counts=True)
    ax.bar(vals, cnts, width=0.45, color=BLUE)
    ax.axvline(true_r, color=INK, lw=1.3, ls="--")
    ax.text(true_r + 0.4, cnts.max() * 1.02, f"本当の良品の割合 {true_r:.3f}%", fontsize=9)
    ax.axvspan(m["est_q10_pct"], m["est_q90_pct"], color=LIGHT, alpha=0.35, zorder=0)
    ax.text(m["est_q10_pct"] - 0.3, cnts.max() * 0.95,
            f"網かけ：10%点〜90%点\n{m['est_q10_pct']:.3f}〜{m['est_q90_pct']:.3f}%", ha="right", fontsize=9, color="#2a5e9a")
    ax.set_ylim(0, cnts.max() * 1.2)
    ax.set_xlabel("10枚で見込んだ40cm 角の良品の割合（%）"); ax.set_ylabel("組の数")
    ax.set_title("10枚ずつ1,000組で密度を見込む（でたらめの場）", fontsize=12)
    save(fig, "a2287_hist_rand_10.png", SRC + "。見込み＝exp(−10枚の1枚あたりの数×0.08)")

    # ---- 図2：10枚・50枚、でたらめ・かたまり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    items = [("rand", 10, "でたらめ\n10枚×1,000組"), ("rand", 50, "でたらめ\n50枚×200組"),
             ("clus", 10, "かたまり\n10枚×1,000組"), ("clus", 50, "かたまり\n50枚×200組")]
    for i, (nm, k, lab) in enumerate(items):
        s = res[f"{nm}_{k}plates"]
        col = BLUE if nm == "rand" else ORANGE
        ax.plot([i, i], [s["est_min_pct"], s["est_max_pct"]], color=col, lw=1)
        ax.plot([i, i], [s["est_q10_pct"], s["est_q90_pct"]], color=col, lw=9, solid_capstyle="butt", alpha=0.8)
        ax.plot(i, s["est_mean_pct"], "o", color="white", mec=INK, ms=6, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [s["true_pct"]] * 2, color=INK, lw=1.6, ls="--")
        ax.text(i + 0.12, s["est_q90_pct"] + 0.6, f"{s['est_q10_pct']:.1f}〜{s['est_q90_pct']:.1f}", fontsize=8.5)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([t[2] for t in items], fontsize=9)
    ax.set_xlim(-0.6, len(items) - 0.2)
    ax.set_ylabel("40cm 角の良品の割合の見込み（%）")
    ax.set_title("太線：10%点〜90%点、細線：最小〜最大、○：見込みの平均、破線：本当の値", fontsize=10.5)
    save(fig, "a2287_spread_compare.png", SRC + "。見込みはどれも、欠点がでたらめに散らばると置いた式")

    # ---- 図3：かたまりの場の10枚の見込み ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    estc = keep[("clus", 10)][1]
    bins = np.arange(np.floor(estc.min()) - 0.5, np.ceil(estc.max()) + 1.5, 1.0)
    ax.hist(estc, bins=bins, color=ORANGE, alpha=0.85)
    hc, _ = np.histogram(estc, bins=bins)
    sc = res["clus_10plates"]
    ax.axvline(true_c, color=INK, lw=1.3, ls="--")
    ax.text(true_c - 0.5, hc.max() * 1.05, f"本当の良品の割合 {true_c:.3f}%", ha="right", fontsize=9)
    ax.axvline(sc["est_mean_pct"], color=GRAY, lw=1.2, ls=":")
    ax.text(sc["est_mean_pct"] - 0.5, hc.max() * 0.92, f"見込みの平均 {sc['est_mean_pct']:.3f}%", ha="right", fontsize=9, color="#6e6d68")
    ax.set_ylim(0, hc.max() * 1.18)
    ax.set_xlabel("10枚で見込んだ40cm 角の良品の割合（%）"); ax.set_ylabel("組の数")
    ax.set_title("かたまって集まる場では、見込みが本当の値から大きく外れる", fontsize=12)
    save(fig, "a2287_hist_clus_10.png", SRC + "。かたまりの場、10枚ずつ1,000組")
    print(json.dumps(m, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
