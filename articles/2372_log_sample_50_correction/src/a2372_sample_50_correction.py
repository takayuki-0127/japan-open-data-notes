"""2372 50本の見本を細かく測ったずれの割合で5,000本全部を直すと、直したあとの合計のずれはどれだけ残るのか？（丸太の体積）

企画131の共通の場（場の種2361）の丸太5,000本。測り方は細い方の端（太さ D(L) の円柱×長さ）。
5,000本から見本 n 本を戻さずに選び（場面の種2372、rng.choice(5000, n, replace=False)）、
直す倍率＝見本の本当の体積の合計÷見本の見込みの合計、直した合計＝倍率×5,000本の見込みの合計 とする。
見本の数の順に 10・20・50・100・200本を、同じ乱数の流れで1,000回ずつ続けて引く。主な値は50本。
確かめ：倍率を「見本1本ごとの比（本当÷見込み）の平均」にした直し方も、同じ見本で並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, true_volume, cyl_m3, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SCENE_SEED = 2372
N_REP = 1000
SIZES = [10, 20, 50, 100, 200]
SRC = "出典：作成者が置いた架空のデータ（記事2372）。丸太5,000本（企画131の共通の場、乱数 seed 2361）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q05": float(q_inv(x, 0.05)), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "q95": float(q_inv(x, 0.95)),
            "min": float(x.min()), "max": float(x.max()),
            "over_1pct_share": float(100 * np.mean(np.abs(x) > 1.0)), "mean_abs": float(np.abs(x).mean())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}

    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    v = true_volume(D0, t, r, L)
    se = cyl_m3(D0 - t * L, L)
    V, S = v.sum(), se.sum()
    ratio = v / se                                   # 1本ごとの本当÷見込み
    n_all = len(v)

    rng = np.random.default_rng(SCENE_SEED)
    dev_tot, dev_mr = {}, {}
    for n in SIZES:
        a, b = np.empty(N_REP), np.empty(N_REP)
        for i in range(N_REP):
            idx = rng.choice(n_all, n, replace=False)
            k_tot = v[idx].sum() / se[idx].sum()     # 合計どうしの比
            k_mr = ratio[idx].mean()                 # 1本ごとの比の平均（確かめ）
            a[i] = (k_tot * S / V - 1) * 100
            b[i] = (k_mr * S / V - 1) * 100
        dev_tot[n], dev_mr[n] = a, b
    print("draws", round(time.time() - t0, 1))

    rows = []
    for n in SIZES:
        s1, s2 = summ(dev_tot[n]), summ(dev_mr[n])
        rows.append({"sample_n": n, "ratio_of_totals_mean_pct": s1["mean"], "ratio_of_totals_sd_pct": s1["sd"],
                     "ratio_of_totals_q05_pct": s1["q05"], "ratio_of_totals_q95_pct": s1["q95"],
                     "ratio_of_totals_over_1pct_share": s1["over_1pct_share"],
                     "mean_of_ratios_mean_pct": s2["mean"], "mean_of_ratios_sd_pct": s2["sd"],
                     "mean_of_ratios_q05_pct": s2["q05"], "mean_of_ratios_q95_pct": s2["q95"],
                     "mean_of_ratios_over_1pct_share": s2["over_1pct_share"]})
    out["main"] = {
        "n_logs": n_all, "sum_true_m3": float(V), "sum_small_end_m3": float(S),
        "uncorrected_total_pct": float((S / V - 1) * 100),
        "full_ratio_of_totals": float(V / S), "full_mean_of_ratios": float(ratio.mean()),
        "full_mean_of_ratios_total_pct": float((ratio.mean() * S / V - 1) * 100),
        "seed": SCENE_SEED, "n_rep": N_REP, "sizes_drawn_in_order": SIZES,
        "sample50_ratio_of_totals": summ(dev_tot[50]),
        "sample50_mean_of_ratios": summ(dev_mr[50]),
        "sd_10_over_sd_200": float(dev_tot[10].std() / dev_tot[200].std()),
    }
    out["by_sample_size"] = rows

    # ---- 書き出し ----
    with open(RES / "a2372_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    with open(RES / "by_sample_size.csv", "w", encoding="utf-8") as fo:
        ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rows:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "draws_corrected_dev.csv", "w", encoding="utf-8") as fo:
        fo.write("draw," + ",".join(f"tot_n{n}_pct" for n in SIZES) + "," + ",".join(f"mr_n{n}_pct" for n in SIZES) + "\n")
        for i in range(N_REP):
            fo.write(f"{i + 1}," + ",".join(f"{dev_tot[n][i]:.6f}" for n in SIZES) + "," +
                     ",".join(f"{dev_mr[n][i]:.6f}" for n in SIZES) + "\n")

    m50 = out["main"]["sample50_ratio_of_totals"]
    # ---- 図1：50本の見本で直したあとのずれ（1,000回） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(-3.5, 3.6, 0.2)
    ax.axvspan(-1, 1, color=LIGHT, alpha=0.35, lw=0, label="±1%の内側", zorder=0)
    ax.hist(dev_tot[50], bins=bins, color=BLUE, alpha=0.85, zorder=2)
    ax.axvline(0, color=INK, lw=1.0)
    ax.axvline(m50["q05"], color=ORANGE, lw=1.2, ls="--", label=f"5%点・95%点（{m50['q05']:.2f}%・{m50['q95']:+.2f}%）")
    ax.axvline(m50["q95"], color=ORANGE, lw=1.2, ls="--")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_xlabel("直したあとの5,000本の合計のずれ（%）"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=9, loc="upper left")
    ax.set_title(f"直す前の {out['main']['uncorrected_total_pct']:.2f}% が、50本の見本で直すと0のまわりに散らばる")
    save(fig, "a2372_hist_50.png", SRC + f"。見本の選び方を1,000回引き直した（乱数 seed {SCENE_SEED}）")

    # ---- 図2：見本の数と、直したあとのずれの標準偏差 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sd = [rw["ratio_of_totals_sd_pct"] for rw in rows]
    ax.plot(SIZES, sd, "o-", color=BLUE, lw=1.5, label="直したあとのずれの標準偏差（1,000回）")
    ref = sd[0] * np.sqrt(SIZES[0] / np.array(SIZES))
    ax.plot(SIZES, ref, "--", color=GRAY, lw=1.2, label="10本の値×√(10÷見本の数)")
    for n, s in zip(SIZES, sd):
        ax.text(n * 1.06, s + 0.04, f"{s:.3f}%", fontsize=8.5, color=BLUE)
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_xlim(8, 260); ax.set_ylim(0, max(sd) * 1.15)
    ax.set_xlabel("見本の本数（目盛りは対数）"); ax.set_ylabel("標準偏差（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("見本を20倍にしても、残るずれの幅は約5分の1")
    save(fig, "a2372_sd_by_size.png", SRC)

    # ---- 図3：合計どうしの比と、1本ごとの比の平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(SIZES))
    m1 = [rw["ratio_of_totals_mean_pct"] for rw in rows]
    m2 = [rw["mean_of_ratios_mean_pct"] for rw in rows]
    ax.bar(x - 0.2, m1, width=0.38, color=BLUE, label="合計どうしの比で直す")
    ax.bar(x + 0.2, m2, width=0.38, color=ORANGE, label="1本ごとの比の平均で直す")
    for xi, a, b in zip(x, m1, m2):
        ax.text(xi - 0.2, a + (0.05 if a >= 0 else -0.05), f"{a:+.3f}", ha="center", va="bottom" if a >= 0 else "top", fontsize=8)
        ax.text(xi + 0.2, b + 0.05, f"{b:+.3f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    fm = out["main"]["full_mean_of_ratios_total_pct"]
    ax.axhline(fm, color=GRAY, lw=1.0, ls="--", label=f"5,000本全部の比の平均で直した値（{fm:+.3f}%）")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}本" for n in SIZES])
    ax.set_ylim(-0.5, max(m2) * 1.45)
    ax.set_xlabel("見本の本数"); ax.set_ylabel("直したあとのずれの平均（%、1,000回）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("1本ごとの比を平均して直すと、見本を増やしても上に片寄る")
    save(fig, "a2372_two_ratios.png", SRC + "。同じ見本で2つの直し方を比べた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
