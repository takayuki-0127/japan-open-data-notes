"""2365 直角の2方向の平均の太さで円として出すと、楕円の本当の断面より何%大きく出るのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）を使う。断面を楕円（短い径÷長い径＝e、面積は円と同じ）とし、
細い方の端を、長い径から phi 度の向きと phi＋90度の向きの2方向で物差しで挟み、2つの幅の平均を太さとして円の断面積を出す。
ずれ＝(2方向の平均の幅÷正しい太さ D(L))²−1（同じ細い方の端の見込みどうしの比。細い方の端で出るずれは混ぜない）。
この場面は場面の乱数を使わない（場面の種2365は使わない。場の e・phi をそのまま当てる）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, q_inv, caliper_width, cyl_m3, true_volume,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2365）。企画131の共通の場、乱数 seed 2361"


def two_dir(d, e, phi):
    w1 = caliper_width(d, e, phi)
    w2 = caliper_width(d, e, phi + 90.0)
    return w1, w2


def gap_pct(w, d):
    return ((w / d) ** 2 - 1.0) * 100.0


def lo_hi_pct(e):
    """式：長い径に合わせたとき（最小）と45度のとき（最大）"""
    lo = ((1.0 / np.sqrt(e) + np.sqrt(e)) / 2.0) ** 2 - 1.0
    hi = (e + 1.0 / e) / 2.0 - 1.0
    return lo * 100.0, hi * 100.0


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    f = make_field()
    L, D0, t, r, e, phi = f["L"], f["D0"], f["t"], f["r"], f["e"], f["phi"]
    d = D0 - t * L                                  # 細い方の端の正しい太さ（断面と同じ面積の円の直径）
    w1, w2 = two_dir(d, e, phi)
    wa = (w1 + w2) / 2.0                            # 2方向の平均
    wg = np.sqrt(w1 * w2)                           # 2方向の掛け算の平方根（確かめ）
    g = gap_pct(wa, d)
    gg = gap_pct(wg, d)
    lo, hi = lo_hi_pct(e)
    v = true_volume(D0, t, r, L)
    est_true = cyl_m3(d, L); est_two = cyl_m3(wa, L)
    main_ = {
        "n_logs": int(len(d)),
        "gap_pct": summ(g),
        "n_below_zero": int((g < 0).sum()), "n_at_or_below_1e-9": int((g <= 1e-9).sum()),
        "total_gap_pct_vs_small_end": float((est_two.sum() / est_true.sum() - 1) * 100),
        "formula_lo_pct_mean": float(lo.mean()), "formula_hi_pct_mean": float(hi.mean()),
        "n_outside_formula_range": int(((g < lo - 1e-9) | (g > hi + 1e-9)).sum()),
        "vs_true_total_pct_small_end_circle": float((est_true.sum() / v.sum() - 1) * 100),
        "vs_true_total_pct_two_dir": float((est_two.sum() / v.sum() - 1) * 100),
        "vs_true_gap_pct_two_dir": summ((est_two / v - 1) * 100),
    }
    bands = []
    for a, b in [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.00)]:
        m = (e >= a) & (e < b) if b < 1.0 else (e >= a) & (e <= b)
        bands.append({"e_from": a, "e_to": b, "n": int(m.sum()), "mean_pct": float(g[m].mean()),
                      "min_pct": float(g[m].min()), "max_pct": float(g[m].max()),
                      "formula_lo_at_e_to": float(lo_hi_pct(b)[0]), "formula_hi_at_e_from": float(lo_hi_pct(a)[1])})
    main_["by_e_band"] = bands
    out["main"] = main_

    # ---- 確かめ：e を全部同じ値に置きかえる（向き phi は場のまま）。幾何平均も並べる ----
    rob = []
    for ee in [0.6, 0.7, 0.8, 0.9, 1.0]:
        E = np.full_like(d, ee)
        a1, a2 = two_dir(d, E, phi)
        ga = gap_pct((a1 + a2) / 2.0, d); gG = gap_pct(np.sqrt(a1 * a2), d)
        fl, fh = lo_hi_pct(ee)
        rob.append({"e": ee, "mean_pct": float(ga.mean()), "min_pct": float(ga.min()), "max_pct": float(ga.max()),
                    "formula_lo_pct": float(fl), "formula_hi_pct": float(fh),
                    "formula_mean_uniform_phi_pct": float(np.mean(gap_pct((caliper_width(1.0, ee, np.linspace(0, 180, 18001)[:-1]) +
                                                                        caliper_width(1.0, ee, np.linspace(0, 180, 18001)[:-1] + 90)) / 2, 1.0))),
                    "geo_mean_pct": float(gG.mean()), "geo_min_pct": float(gG.min()), "geo_max_pct": float(gG.max())})
    out["robust_e_fixed"] = rob
    out["geometric_mean_field"] = summ(gg)
    out["geometric_mean_field"]["n_below_zero"] = int((gg < -1e-9).sum())

    with open(RES / "a2365_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust_e_fixed.csv", rob)
    wcsv(RES / "by_e_band.csv", bands)
    with open(DATA / "logs_two_directions.csv", "w", encoding="utf-8") as fo:
        fo.write("log,e,phi_deg,d_small_cm,width1_cm,width2_cm,width_mean_cm,gap_pct,gap_geo_pct\n")
        for i in range(len(d)):
            fo.write(f"{i + 1},{e[i]:.6f},{phi[i]:.6f},{d[i]:.6f},{w1[i]:.6f},{w2[i]:.6f},{wa[i]:.6f},{g[i]:.6f},{gg[i]:.6f}\n")

    # ---- 図1：1本ごとのずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(g, bins=np.arange(0, g.max() + 0.1, 0.05), color=BLUE)
    ax.axvline(g.mean(), color=ORANGE, lw=1.5)
    ax.text(g.mean() + 0.04, ax.get_ylim()[1] * 0.9, f"平均 +{g.mean():.4f}%", color=ORANGE, fontsize=9)
    ax.set_xlim(0, None)
    ax.set_xlabel("2方向の平均の太さで出した断面積の、正しい断面積とのずれ（%）")
    ax.set_ylabel("丸太の本数（5,000本のうち）")
    ax.set_title("5,000本とも大きく出て、小さく出た丸太は0本")
    save(fig, "a2365_gap_hist.png", SRC + "。細い方の端の断面")

    # ---- 図2：向きとずれ（e の帯ごと、式の線） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ang = np.linspace(0, 180, 721)
    m1 = (e >= 0.80) & (e < 0.85); m2 = (e >= 0.95)
    ax.scatter(phi[m1], g[m1], s=5, color=ORANGE, alpha=0.6, label="e が 0.80〜0.85 の丸太")
    ax.scatter(phi[m2], g[m2], s=5, color=BLUE, alpha=0.6, label="e が 0.95〜1.00 の丸太")
    for ee, c in [(0.80, ORANGE), (0.95, BLUE)]:
        a1, a2 = two_dir(1.0, ee, ang)
        ax.plot(ang, gap_pct((a1 + a2) / 2, 1.0), color=c, lw=1.2, ls="--", label=f"式（e＝{ee:.2f}）")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel("1つ目の物差しの向き（長い径からの角度、度）")
    ax.set_ylabel("ずれ（%）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.08))
    ax.set_title("45度・135度で最も大きく、長い径に合わせると最も小さい")
    save(fig, "a2365_gap_by_angle.png", SRC + "。破線は楕円の幅の式")

    # ---- 図3：e を置きかえたときの平均と幅、幾何平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = np.arange(len(rob)); wdt = 0.36
    ma = [x["mean_pct"] for x in rob]; mg = [x["geo_mean_pct"] for x in rob]
    ax.bar(xs - wdt / 2, ma, wdt, color=BLUE, label="2方向の平均（足して2で割る）")
    ax.bar(xs + wdt / 2, mg, wdt, color=LIGHT, label="2方向の掛け算の平方根")
    ax.errorbar(xs - wdt / 2, ma, yerr=[np.array(ma) - [x["min_pct"] for x in rob], np.array([x["max_pct"] for x in rob]) - ma],
                fmt="none", ecolor=INK, capsize=3, lw=1, label="5,000本の最小〜最大")
    for xi, x in zip(xs, rob):
        ax.text(xi - wdt / 2, x["max_pct"] + 0.25, f"+{x['mean_pct']:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"e＝{x['e']:.1f}" for x in rob])
    ax.set_ylabel("ずれ（%、棒は5,000本の平均）"); ax.set_ylim(0, max(x["max_pct"] for x in rob) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("楕円が平たいほど大きく出る（向きは場の値のまま）")
    save(fig, "a2365_by_e.png", SRC + "。e を5,000本とも同じ値に置きかえた")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
