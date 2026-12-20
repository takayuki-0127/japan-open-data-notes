"""2407 1,000巻の長さの合計を外の直径の平均1つで見込むと、1巻きずつ見込んだ合計より何%少なく出るのか？（巻いた長さ）

企画134の共通の場（場の種2397）の1,000巻。
1巻きずつの見込み＝各巻の外の直径の読み（1mm 刻み）で輪の面積÷厚さ（芯と厚さは各巻のもの）。
平均1つ＝読みの平均を全巻に使い、芯と厚さは各巻のもの。本当の長さの合計との比も出す。
確かめ：芯76mm・厚さ0.1mm に全巻そろえた場合（式：−分散÷(直径の2乗の平均−芯²)）、中央値1つ、
2乗の平均の平方根1つ、場の種を変える（make_field(seed=2407×100＋k)、k＝1〜5）。
この場面は場面の乱数を使わない（場面の種2407は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_rolls, field_check, read_mm, est_len, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2407）。企画134の共通の場の1,000巻（乱数 seed 2397）"


def one_field(seed, keep=False):
    f = make_field(seed=seed)
    W = field_rolls(f)
    core, t, D, L = f["core"], f["t"], W["D"], W["L"]
    del W, f
    Dr = read_mm(D)
    each = est_len(Dr, core, t)
    Dbar, Dmed, Drms = Dr.mean(), float(q_inv(Dr, 0.5)), np.sqrt((Dr ** 2).mean())
    one = est_len(Dbar, core, t); med = est_len(Dmed, core, t); rms = est_len(Drms, core, t)
    same_each = est_len(Dr, 76, 0.1); same_one = est_len(Dbar, 76, 0.1) * len(Dr)
    same_med = est_len(Dmed, 76, 0.1) * len(Dr); same_rms = est_len(Drms, 76, 0.1) * len(Dr)
    res = {"seed": seed, "D_read_mean_mm": float(Dbar), "D_read_median_mm": Dmed, "D_read_rms_mm": float(Drms),
           "D_read_sd_mm": float(Dr.std()), "D_read_min_mm": float(Dr.min()), "D_read_max_mm": float(Dr.max()),
           "sum_true_m": float(L.sum() / 1000), "sum_each_m": float(each.sum() / 1000), "sum_one_m": float(one.sum() / 1000),
           "one_vs_each_pct": float(100 * (one.sum() / each.sum() - 1)), "one_vs_true_pct": float(100 * (one.sum() / L.sum() - 1)),
           "each_vs_true_pct": float(100 * (each.sum() / L.sum() - 1)),
           "median_vs_each_pct": float(100 * (med.sum() / each.sum() - 1)), "rms_vs_each_pct": float(100 * (rms.sum() / each.sum() - 1)),
           "same_one_vs_each_pct": float(100 * (same_one / same_each.sum() - 1)),
           "same_formula_pct": float(-100 * Dr.var() / ((Dr ** 2).mean() - 76 ** 2)),
           "same_median_vs_each_pct": float(100 * (same_med / same_each.sum() - 1)),
           "same_rms_vs_each_pct": float(100 * (same_rms / same_each.sum() - 1))}
    if keep:
        return res, dict(core=core, t=t, D=D, Dr=Dr, L=L, each=each, one=one)
    return res


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    m, a = one_field(2397, keep=True)
    # 1巻きずつ：平均1つで多く出る巻・少なく出る巻
    r = a["one"] / a["each"] - 1
    m["rolls_one_over_n"] = int((r > 0).sum()); m["rolls_one_under_n"] = int((r < 0).sum())
    big = a["Dr"] > m["D_read_mean_mm"]
    m["sum_each_above_mean_m"] = float(a["each"][big].sum() / 1000); m["sum_one_above_mean_m"] = float(a["one"][big].sum() / 1000)
    m["sum_each_below_mean_m"] = float(a["each"][~big].sum() / 1000); m["sum_one_below_mean_m"] = float(a["one"][~big].sum() / 1000)
    m["n_above_mean"] = int(big.sum())
    m["same_mean_each_m"] = float(est_len(a["Dr"], 76, 0.1).mean() / 1000)
    m["same_at_mean_D_m"] = float(est_len(a["Dr"].mean(), 76, 0.1) / 1000)
    out["main"] = m
    seeds = [m] + [one_field(2407 * 100 + k) for k in range(1, 6)]
    out["seeds"] = seeds
    print("calc", round(time.time() - t0, 2))

    with open(RES / "a2407_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fp:
            ks = list(rows[0].keys()); fp.write(",".join(ks) + "\n")
            for x in rows:
                fp.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    keys = [k for k in seeds[1].keys()]
    wcsv(RES / "seeds.csv", [{k: s[k] for k in keys} for s in seeds])
    with open(DATA / "rolls_each_vs_one.csv", "w", encoding="utf-8") as fp:
        fp.write("roll,core_mm,t_mm,D_read_mm,true_m,each_m,one_m\n")
        for j in range(len(a["Dr"])):
            fp.write(f"R{j + 1:04d},{a['core'][j]:.0f},{a['t'][j]:.6f},{a['Dr'][j]:.0f},{a['L'][j] / 1000:.6f},"
                     f"{a['each'][j] / 1000:.6f},{a['one'][j] / 1000:.6f}\n")

    # ---- 図1：合計の3つ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    lab = ["本当の長さの合計\n（1巻きずつ足した長さ）", "1巻きずつの見込みの合計\n（各巻の読み）", f"平均1つの見込み\n（読みの平均{m['D_read_mean_mm']:.3f}mm）"]
    v = [m["sum_true_m"], m["sum_each_m"], m["sum_one_m"]]
    ax.bar(range(3), [x / 1000 for x in v], color=[GRAY, BLUE, ORANGE], width=0.6)
    notes = ["", f"本当の{m['each_vs_true_pct']:+.3f}%", f"1巻きずつの{m['one_vs_each_pct']:+.3f}%\n本当の{m['one_vs_true_pct']:+.3f}%"]
    for i in range(3):
        ax.text(i, v[i] / 1000 + 8, f"{v[i]:,.3f}m" + ("\n" + notes[i] if notes[i] else ""), ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, 700); ax.set_ylabel("1,000巻の長さの合計（千m）")
    ax.set_title("外の直径を平均1つにまとめると、合計は11%あまり少なく出る")
    save(fig, "a2407_sum_three.png", SRC)

    # ---- 図2：芯76mm・厚さ0.1mm にそろえたときの、直径と見込みの曲がり ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    dd = np.linspace(100, 600, 300)
    ax.plot(dd, est_len(dd, 76, 0.1) / 1e6, color=INK, lw=1.5, label="輪の面積÷厚さ（芯76mm・厚さ0.1mm）")
    Dr = a["Dr"]
    ax.scatter(Dr, est_len(Dr, 76, 0.1) / 1e6, s=10, color=BLUE, alpha=0.3, zorder=3, label="1,000巻の読み（芯・厚さをそろえた）")
    mean_each = est_len(Dr, 76, 0.1).mean() / 1e6; at_mean = est_len(Dr.mean(), 76, 0.1) / 1e6
    ax.axhline(mean_each, color=BLUE, lw=1, ls="--")
    ax.text(110, mean_each + 0.05, f"1巻きずつの見込みの平均 {mean_each * 1000:,.1f}m", fontsize=8.5, color=BLUE, va="bottom")
    ax.plot([Dr.mean()], [at_mean], "o", color=ORANGE, ms=7, zorder=5)
    ax.text(Dr.mean() + 10, at_mean - 0.05, f"平均の直径{Dr.mean():.1f}mm での見込み {at_mean * 1000:,.1f}m\n（{m['same_one_vs_each_pct']:+.3f}%）",
            fontsize=8.5, color=ORANGE, va="top")
    ax.set_xlabel("外の直径の読み（mm）"); ax.set_ylabel("1巻きの長さの見込み（千m）")
    ax.set_xlim(90, 610); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", markerscale=2.5)
    ax.set_title("長さは直径の2乗で増えるので、平均の直径での値は平均より小さい")
    save(fig, "a2407_curve_same_type.png", SRC + "。芯と厚さを全巻そろえた確かめ")

    # ---- 図3：まとめ方と場の種 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    names = ["平均1つ", "中央値1つ", "2乗の平均の平方根1つ"]
    keys_m = ["one_vs_each_pct", "median_vs_each_pct", "rms_vs_each_pct"]
    keys_s = ["same_one_vs_each_pct", "same_median_vs_each_pct", "same_rms_vs_each_pct"]
    x = np.arange(3); w = 0.36
    vm = [m[k] for k in keys_m]; vs = [m[k] for k in keys_s]
    ax.bar(x - w / 2, vm, w, color=ORANGE, label="芯・厚さは各巻のもの（主な置き方）")
    ax.bar(x + w / 2, vs, w, color=LIGHT, label="芯76mm・厚さ0.1mm にそろえた")
    for i in range(3):
        for xx, vv in [(x[i] - w / 2, vm[i]), (x[i] + w / 2, vs[i])]:
            ax.text(xx, vv - 0.6 if vv < 0 else vv + 0.3, f"{vv:+.3f}%", ha="center", va="top" if vv < 0 else "bottom", fontsize=8.5)
    for s in seeds[1:]:
        ax.plot([x[0] - w - 0.1], [s["one_vs_each_pct"]], "_", color=INK, ms=12, mew=1.2)
    ax.plot([], [], "_", color=INK, ms=14, mew=1.2, label="平均1つ：場の種を変えた5回")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_xlim(-0.75, 2.6)
    lo = min(vm + vs + [s["one_vs_each_pct"] for s in seeds])
    ax.set_ylim(lo * 1.3, max(max(vm + vs), 0) + 3)
    ax.set_ylabel("1巻きずつの見込みの合計との違い（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("直径1つにまとめると、平均でも中央値でも少なく出る")
    save(fig, "a2407_variants.png", SRC + "。場の種は 240701〜240705 も")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
