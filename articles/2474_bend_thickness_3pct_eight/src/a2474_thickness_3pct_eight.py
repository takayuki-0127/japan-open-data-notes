"""2474 板の厚さが±3%ばらつくと、8か所曲げた部品の仕上がりの長さは何mm振れるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P02（厚さ2mm・丸み2mm・90度8か所、外の寸法の合計320mm）を、
本当の切る長さで切る。厚さのばらつきだけを入れる（pos_sd=0。位置のずれは仕上がりの長さに効かない）。
数える量：仕上がりの長さ−320mm の0.135%点〜99.865%点・最小〜最大・標準偏差。P01（1か所）と並べる。
確かめ：曲げの数1〜8（P02 の前の辺だけ使う）、厚さが1か所ごとに別々にばらつくと置いた場合（新しい乱数、種2474）、
厚さ±1%・±5%（同じ乱数で thick_sd だけ掛け直す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, bend_ded, cut_length, finished, field_check, q_inv, FIELD_EXPECTED, THICK_SD, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2474
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品、1種10,000個"


def spread(x):
    x = np.asarray(x, float)
    lo, hi = float(q_inv(x, 0.00135)), float(q_inv(x, 0.99865))
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": lo, "q99865": hi, "w9973": hi - lo,
            "min": float(x.min()), "max": float(x.max()), "out_tol_pct": float(100 * np.mean(np.abs(x) > TOL))}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def sub_part(p, k):
    """P02 の前の k か所と前の k+1 辺だけを使う部品"""
    return dict(name=f"{p['name']}_{k}", t=p["t"], r=p["r"], ang=[90.0] * k, F=list(p["F"][:k + 1]), n=k, tol=TOL)


def total_err_indep(p, z, thick_sd=THICK_SD):
    """厚さが1か所ごとに別々にばらつく場合の仕上がりの長さ−図面の合計（＝L＋ΣD'(t'_j)−ΣF）"""
    n = p["n"]
    tp = p["t"] * (1 + thick_sd * z[:, :n])
    return cut_length(p) + bend_ded(90.0, p["r"], tp).sum(1) - float(np.sum(p["F"]))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p1, p2 = parts[0], parts[1]
    S1, S2 = float(np.sum(p1["F"])), float(np.sum(p2["F"]))

    # ---- 主な値 ----
    e2 = finished(p2, zt[1], zp[1], pos_sd=0).sum(1) - S2
    e1 = finished(p1, zt[0], zp[0], pos_sd=0).sum(1) - S1
    e2_pos = finished(p2, zt[1], zp[1]).sum(1) - S2          # 位置のずれも入れた場合（共通の場のまま）
    h = 1e-4
    dDdt = float((bend_ded(90.0, 2.0, 2.0 + h) - bend_ded(90.0, 2.0, 2.0 - h)) / (2 * h))
    s2, s1 = spread(e2), spread(e1)
    out["main"] = {
        "P02": s2, "P01": s1, "sd_ratio_P02_over_P01": s2["sd"] / s1["sd"],
        "P02_with_pos_max_abs_diff": float(np.abs(e2_pos - e2).max()),
        "dDdt_90_r2_t2": dDdt,
        "guide_sd_P02": 8 * dDdt * 2.0 * THICK_SD, "guide_sd_P01": dDdt * 2.0 * THICK_SD,
        "guide_3sd_P02": 3 * 8 * dDdt * 2.0 * THICK_SD,
        "tol": TOL,
    }

    # ---- 確かめ：曲げの数1〜8、厚さが同時か別々か ----
    rng = np.random.default_rng(NO)
    zi = rng.standard_normal((zt.shape[1], 8))
    by_n = []
    for k in range(1, 9):
        pk = sub_part(p2, k)
        ek = finished(pk, zt[1], zp[1], pos_sd=0).sum(1) - float(np.sum(pk["F"]))
        ei = total_err_indep(pk, zi)
        sk, si = spread(ek), spread(ei)
        by_n.append({"bends": k, "together_sd": sk["sd"], "together_q00135": sk["q00135"], "together_q99865": sk["q99865"],
                     "together_min": sk["min"], "together_max": sk["max"], "together_out_tol_pct": sk["out_tol_pct"],
                     "indep_sd": si["sd"], "indep_q00135": si["q00135"], "indep_q99865": si["q99865"],
                     "indep_min": si["min"], "indep_max": si["max"], "indep_out_tol_pct": si["out_tol_pct"]})
    sd1 = by_n[0]["together_sd"]
    for r in by_n:
        r["together_sd_over_1"] = r["together_sd"] / sd1
        r["indep_sd_over_1"] = r["indep_sd"] / sd1
        r["sqrt_sum_guide_sd"] = sd1 * np.sqrt(r["bends"])
        r["together_over_sqrt_guide"] = r["together_sd"] / r["sqrt_sum_guide_sd"]
    out["by_bends"] = by_n

    # ---- 確かめ：厚さのばらつきの幅 ----
    by_sd = []
    for pct in (1, 2, 3, 5):
        sd = pct / 300
        a = spread(finished(p2, zt[1], zp[1], pos_sd=0, thick_sd=sd).sum(1) - S2)
        b = spread(finished(p1, zt[0], zp[0], pos_sd=0, thick_sd=sd).sum(1) - S1)
        by_sd.append({"thick_pm_pct": pct, "thick_sd": sd, "P02_sd": a["sd"], "P02_q00135": a["q00135"], "P02_q99865": a["q99865"],
                      "P02_min": a["min"], "P02_max": a["max"], "P02_out_tol_pct": a["out_tol_pct"],
                      "P01_sd": b["sd"], "P01_q00135": b["q00135"], "P01_q99865": b["q99865"]})
    out["by_thick_sd"] = by_sd

    with open(RES / "a2474_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_bends.csv", by_n)
    wcsv(RES / "by_thick_sd.csv", by_sd)
    edges = np.round(np.arange(-1.2, 1.2001, 0.02), 2)
    c2, _ = np.histogram(e2, edges); c1, _ = np.histogram(e1, edges)
    wcsv(DATA / "hist_total_err.csv", [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "P02": int(c2[i]), "P01": int(c1[i])}
                                         for i in range(len(c2))])

    # ---- 図1：P02 と P01 の振れ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ctr = (edges[:-1] + edges[1:]) / 2
    ax.bar(ctr, c1, width=0.02, color=GRAY, alpha=0.8, label="P01（1か所）")
    ax.bar(ctr, c2, width=0.02, color=BLUE, alpha=0.85, label="P02（8か所）")
    for v in (s2["q00135"], s2["q99865"]):
        ax.axvline(v, color=ORANGE, ls="--", lw=1.4)
    ax.text(s2["q99865"] + 0.03, max(c2) * 0.75, f"99.865%点\n{s2['q99865']:+.4f}mm", color=ORANGE, fontsize=9)
    ax.text(s2["q00135"] - 0.03, max(c2) * 0.75, f"0.135%点\n{s2['q00135']:+.4f}mm", color=ORANGE, fontsize=9, ha="right")
    ax.axvspan(-1.2, -TOL, color=LIGHT, alpha=0.35, lw=0); ax.axvspan(TOL, 1.2, color=LIGHT, alpha=0.35, lw=0)
    ax.text(1.17, max(c1) * 0.95, "許容差±0.5mm の外", fontsize=8.5, color=INK, ha="right")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(0, max(c1) * 1.05)
    ax.set_xlabel("仕上がりの長さ−図面の合計（mm）"); ax.set_ylabel("個数（0.02mm ごと）")
    ax.set_title("厚さ±3%（標準偏差1%）だけのばらつき：10,000個")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2474_hist_p02_p01.png", SRC)

    # ---- 図2：曲げの数と標準偏差 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ks = np.array([r["bends"] for r in by_n])
    ax.plot(ks, [r["together_sd"] for r in by_n], "o-", color=BLUE, lw=2, label="1個の中で全部の曲げが同じ厚さ（共通の場）")
    ax.plot(ks, [r["indep_sd"] for r in by_n], "s-", color=ORANGE, lw=2, label="1か所ごとに別々の厚さ（確かめ）")
    ax.plot(ks, sd1 * ks, color=GRAY, ls="-", lw=6, alpha=0.45, zorder=1, label="1か所の標準偏差×曲げの数")
    ax.plot(ks, sd1 * np.sqrt(ks), color=GREEN, ls="-", lw=6, alpha=0.35, zorder=1, label="1か所の標準偏差×√曲げの数（二乗で足した見込み）")
    ax.set_xticks(ks); ax.set_ylim(0, 0.27)
    ax.set_xlabel("曲げの数（P02 の前から）"); ax.set_ylabel("仕上がりの長さの標準偏差（mm）")
    ax.set_title("同じ厚さが全部の曲げに効くと、振れは曲げの数に比例して広がる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a2474_sd_by_bends.png", SRC)

    # ---- 図3：厚さのばらつきの幅ごとの振れ（P02） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ys = np.arange(len(by_sd))
    for i, r in enumerate(by_sd):
        ax.plot([r["P02_q00135"], r["P02_q99865"]], [i, i], color=BLUE, lw=6, solid_capstyle="butt")
        ax.plot([r["P02_min"], r["P02_max"]], [i, i], color=GRAY, lw=1.5)
        ax.text(max(r["P02_max"], TOL) + 0.06, i - 0.05, f"{r['P02_q00135']:+.3f}〜{r['P02_q99865']:+.3f}", fontsize=8.5, color=BLUE)
    ax.axvline(-TOL, color=ORANGE, ls="--", lw=1.2); ax.axvline(TOL, color=ORANGE, ls="--", lw=1.2)
    ax.text(TOL + 0.02, len(by_sd) - 0.55, "許容差 ±0.5mm", color=ORANGE, fontsize=9)
    ax.set_yticks(ys); ax.set_yticklabels([f"厚さ±{r['thick_pm_pct']}%" for r in by_sd])
    ax.set_xlim(-2.2, 3.2); ax.set_ylim(-0.6, len(by_sd) - 0.3)
    ax.set_xlabel("P02 の仕上がりの長さ−320mm（mm）　太線：0.135%点〜99.865%点、細線：最小〜最大")
    ax.set_title("P02（8か所）：厚さのばらつきの幅と仕上がりの振れ")
    save(fig, "a2474_by_thick_sd.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
