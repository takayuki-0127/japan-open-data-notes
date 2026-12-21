"""2600 乾かしたあとに寸法を測って外れた物を除くと、焼いたあとに許容差に入る割合は何ポイント上がるのか？（縮みの見込み）

企画150の共通の場（場の種2589）の10,000個を使う。型・縮みは共通の場のまま（型118.2033mm、狙い100mm、許容差±1%）。
乾かしたあとの長さ＝118.2033×(1−d)、見込み＝118.2033×0.94＝111.1111mm。
見込みから±1%（±1.1111mm）を外れた物を除き、残りを焼いて許容差に入る割合を数える（分母は残った物）。
確かめ：除く線を ±0.5%・±0.25%、除いた物のうち焼けば入っていた物の数、除く線を0.05〜2% に並べる。
乾かしたあとの寸法は誤りなく測れるとする（測りの誤りは置かない）。
この場面は場面の乱数を使わない（場面の種2600は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, field_check, FIELD_EXPECTED, MOLD, D_MEAN, TARGET, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2600）。企画150の共通の場（乱数 seed 2589）"


def screen(dried, exp_d, fin, lim):
    keep = np.abs(dried - exp_d) <= exp_d * lim + 1e-12
    good = np.abs(fin - TARGET) <= TARGET * TOL + 1e-12
    n = len(fin)
    return {"limit_pct": 100 * lim, "limit_mm": exp_d * lim,
            "removed_n": int((~keep).sum()), "removed_pct": float(100 * np.mean(~keep)),
            "kept_n": int(keep.sum()), "bad_all_n": int((~good).sum()), "pass_all_pct": float(100 * good.mean()),
            "pass_kept_pct": float(100 * good[keep].mean()),
            "gain_pt": float(100 * good[keep].mean() - 100 * good.mean()),
            "kept_good_n": int((keep & good).sum()), "kept_bad_n": int((keep & ~good).sum()),
            "removed_good_n": int((~keep & good).sum()), "removed_bad_n": int((~keep & ~good).sum()),
            "kept_good_of_all_pct": float(100 * (keep & good).sum() / n),
            "bad_caught_pct": float(100 * (~keep & ~good).sum() / max(1, (~good).sum()))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    d, fx, _ = shrink(P)
    dried = MOLD * (1 - d)
    exp_d = MOLD * (1 - D_MEAN)
    fin = finish(MOLD, d, fx)

    main_s = screen(dried, exp_d, fin, 0.01)
    out["main"] = {**main_s, "expected_dried_mm": exp_d, "mold_mm": MOLD,
                   "dried_sd_mm": float(dried.std()), "dried_dev_corr_with_fin_dev": float(np.corrcoef(dried, fin)[0, 1])}
    rob = [dict(variant="±1%（主な比べ）", **main_s), dict(variant="±0.5%", **screen(dried, exp_d, fin, 0.005)),
           dict(variant="±0.25%", **screen(dried, exp_d, fin, 0.0025))]
    out["robust"] = rob
    curve = [screen(dried, exp_d, fin, l / 10000) for l in range(5, 201, 5)]
    out["curve_note"] = "data/curve_by_limit.csv（除く線0.05〜2%、0.05% おき）"
    print("main", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2600_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "curve_by_limit.csv", curve)
    # 乾かしたあとのずれ（割合）と仕上がりのずれ（mm）の2次元の数（図1のもと）
    ex = np.round(np.arange(-2.5, 2.5001, 0.25), 2)
    ey = np.round(np.arange(-4.0, 4.0001, 0.5), 2)
    H, _, _ = np.histogram2d(100 * (dried - exp_d) / exp_d, fin - TARGET, bins=[ex, ey])
    with open(DATA / "dried_vs_final_counts.csv", "w", encoding="utf-8") as f:
        f.write("dried_dev_pct_lo,dried_dev_pct_hi,final_dev_mm_lo,final_dev_mm_hi,count\n")
        for i in range(len(ex) - 1):
            for j in range(len(ey) - 1):
                f.write(f"{ex[i]:.2f},{ex[i + 1]:.2f},{ey[j]:.2f},{ey[j + 1]:.2f},{int(H[i, j])}\n")

    # ---- 図1：乾かしたあとのずれと仕上がりのずれ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xd = 100 * (dried - exp_d) / exp_d
    yd = fin - TARGET
    good = np.abs(yd) <= 1 + 1e-12
    ax.scatter(xd[good], yd[good], s=2, color=BLUE, alpha=0.35, lw=0, label="焼いたあと許容差に入る")
    ax.scatter(xd[~good], yd[~good], s=2, color=ORANGE, alpha=0.5, lw=0, label="焼いたあと許容差を外れる")
    ax.axhspan(-1, 1, color=LIGHT, alpha=0.25, lw=0)
    for v in (-1, 1):
        ax.axvline(v, color=INK, lw=0.9, ls="--")
    ax.text(-0.95, -3.8, "除く線 ±1%", fontsize=9, color=INK)
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-4, 4)
    ax.set_xlabel("乾かしたあとの長さの、見込み111.1111mm からのずれ（%）"); ax.set_ylabel("仕上がり−狙い（mm）")
    ax.set_title("乾かしたあとに見込みの±1% に入っていても、焼いたあと外れる物がある", pad=12, fontsize=12)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1, markerscale=5)
    save(fig, "a2600_dried_vs_final.png", SRC + "。10,000個")

    # ---- 図2：除く線と入る割合・除く割合 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ls = [r["limit_pct"] for r in curve]
    ax.plot(ls, [r["pass_kept_pct"] for r in curve], color=BLUE, label="残った物のうち許容差に入る割合")
    ax.plot(ls, [r["removed_pct"] for r in curve], color=ORANGE, label="除く物の割合")
    ax.plot(ls, [r["kept_good_of_all_pct"] for r in curve], color=GREEN, ls="--", label="10,000個のうち、残って許容差に入る割合")
    ax.axhline(main_s["pass_all_pct"], color=GRAY, ls=":", lw=1)
    ax.text(2.0, main_s["pass_all_pct"] + 1.2, f"除かない：{main_s['pass_all_pct']:.2f}%", fontsize=8.5, ha="right", color=INK)
    for r in rob:
        ax.plot([r["limit_pct"]], [r["pass_kept_pct"]], "o", color=BLUE, ms=5)
    ax.set_xlim(0, 2.05); ax.set_ylim(0, 100)
    ax.set_xlabel("除く線（乾かしたあとの見込みから±何%）"); ax.set_ylabel("割合（%）")
    ax.set_title("除く線を狭くすると、残りの入る割合は上がるが除く物が増える")
    ax.legend(loc="center right", fontsize=8.5, frameon=False)
    save(fig, "a2600_limit_curve.png", SRC + "。除く線0.05〜2% を0.05% おき")

    # ---- 図3：3つの除く線での内わけ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    labs = ["除かない"] + [f"除く線 {r['variant'].replace('（主な比べ）', '')}" for r in rob]
    n_all_good = int(round(main_s["pass_all_pct"] * 100))
    kg = [n_all_good] + [r["kept_good_n"] for r in rob]
    kb = [10000 - n_all_good] + [r["kept_bad_n"] for r in rob]
    rg = [0] + [r["removed_good_n"] for r in rob]
    rb = [0] + [r["removed_bad_n"] for r in rob]
    x = np.arange(4)
    b1 = ax.bar(x, kg, color=BLUE, width=0.6, label="残る・入る")
    b2 = ax.bar(x, kb, bottom=kg, color=ORANGE, width=0.6, label="残る・外れる")
    b3 = ax.bar(x, rg, bottom=np.array(kg) + np.array(kb), color=LIGHT, width=0.6, label="除く・焼けば入っていた")
    b4 = ax.bar(x, rb, bottom=np.array(kg) + np.array(kb) + np.array(rg), color=GRAY, width=0.6, label="除く・焼いても外れていた")
    for i in range(4):
        ax.text(i, kg[i] / 2, f"{kg[i]:,}", ha="center", va="center", color="white", fontsize=9)
        if rg[i] >= 400:
            ax.text(i, kg[i] + kb[i] + rg[i] / 2, f"{rg[i]:,}", ha="center", va="center", color=INK, fontsize=9)
        elif rg[i] > 0:
            ax.annotate(f"{rg[i]:,}", (i + 0.3, kg[i] + kb[i] + rg[i] / 2), xytext=(i + 0.38, kg[i] + kb[i] + rg[i] / 2 - 700),
                        fontsize=9, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 10000); ax.set_ylabel("物の数（10,000個のうち）")
    ax.set_title("除く線ごとの内わけ")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False)
    save(fig, "a2600_breakdown.png", SRC + "。10,000個")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
