"""2366 太さを2cm刻みで切り捨てると、太さ20cmの丸太と50cmの丸太で、体積は何%ずつ小さく出るのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）を使う。細い方の端の太さ d を floor(d÷2)×2 に切り捨てて円柱の見込みを出し、
切り捨てない細い方の端の見込みとのずれ（%）＝(floor(d÷2)×2÷d)²−1 を数える。
細い丸太＝細い方の端 20cm以上22cm未満、太い丸太＝50cm以上52cm未満。本当の体積とのずれも並べる。
この場面は場面の乱数を使わない（場面の種2366は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, q_inv, cyl_m3, true_volume,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2366）。企画131の共通の場、乱数 seed 2361"
THIN, THICK = (20.0, 22.0), (50.0, 52.0)


def floor_step(x, step):
    return np.floor(x / step) * step


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def band(d, lohi):
    return (d >= lohi[0]) & (d < lohi[1])


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    d = D0 - t * L
    v = true_volume(D0, t, r, L)
    est = cyl_m3(d, L)
    dfl = floor_step(d, 2.0)
    est_fl = cyl_m3(dfl, L)
    g = (est_fl / est - 1) * 100            # ＝(floor(d/2)×2÷d)²−1
    g_true = (est_fl / v - 1) * 100
    g_true0 = (est / v - 1) * 100
    mt, mk = band(d, THIN), band(d, THICK)

    def bandstat(m, lohi):
        a = lohi[0]
        return {"from_cm": lohi[0], "to_cm": lohi[1], "n": int(m.sum()), "gap_pct": summ(g[m]),
                "formula_uniform_pct": float(-2.0 / (a + 2.0) * 100),   # d が帯の中で一様なら E[(a/d)²]−1＝−2/(a+2)
                "vs_true_gap_pct_mean": float(g_true[m].mean()), "vs_true_gap_pct_mean_no_floor": float(g_true0[m].mean())}
    thin, thick = bandstat(mt, THIN), bandstat(mk, THICK)
    out["main"] = {
        "thin": thin, "thick": thick,
        "ratio_thin_over_thick": thin["gap_pct"]["mean"] / thick["gap_pct"]["mean"],
        "all_gap_pct": summ(g),
        "total_gap_pct_vs_no_floor": float((est_fl.sum() / est.sum() - 1) * 100),
        "total_gap_pct_vs_true": float((est_fl.sum() / v.sum() - 1) * 100),
        "total_gap_pct_vs_true_no_floor": float((est.sum() / v.sum() - 1) * 100),
        "n_logs_d_small_ge_58": int((d >= 58).sum()),
        "d_small_min_cm": float(d.min()), "d_small_max_cm": float(d.max()),
    }

    # ---- 2cm の帯ごと（図1） ----
    rows = []
    for a in np.arange(10.0, 60.0, 2.0):
        m = band(d, (a, a + 2))
        if m.sum() == 0:
            continue
        rows.append({"from_cm": float(a), "to_cm": float(a + 2), "n": int(m.sum()), "gap_pct_mean": float(g[m].mean()),
                     "formula_uniform_pct": float(-2.0 / (a + 2.0) * 100), "vs_true_gap_pct_mean": float(g_true[m].mean())})
    out["by_band_2cm"] = rows

    # ---- 確かめ ----
    rob = []
    for step in [1.0, 2.0, 4.0]:
        gs = (cyl_m3(floor_step(d, step), L) / est - 1) * 100
        rob.append({"variant": f"太さを{step:g}cm刻みで切り捨て", "thin_pct": float(gs[mt].mean()), "thick_pct": float(gs[mk].mean()),
                    "ratio": float(gs[mt].mean() / gs[mk].mean()),
                    "total_pct": float((cyl_m3(floor_step(d, step), L).sum() / est.sum() - 1) * 100)})
    g4 = (cyl_m3(floor_step(d, 4.0), L) / est - 1) * 100
    m1, m2 = band(d, (20.0, 24.0)), band(d, (48.0, 52.0))
    rob.append({"variant": "太さを4cm刻みで切り捨て（帯を4cmの刻みに合わせ 20〜24cm と 48〜52cm）",
                "thin_pct": float(g4[m1].mean()), "thick_pct": float(g4[m2].mean()), "ratio": float(g4[m1].mean() / g4[m2].mean()),
                "total_pct": float((cyl_m3(floor_step(d, 4.0), L).sum() / est.sum() - 1) * 100),
                "n_thin": int(m1.sum()), "n_thick": int(m2.sum())})
    gl = (cyl_m3(d, floor_step(L, 0.1)) / est - 1) * 100
    rob.append({"variant": "長さだけを0.1m刻みで切り捨て", "thin_pct": float(gl[mt].mean()), "thick_pct": float(gl[mk].mean()),
                "ratio": float(gl[mt].mean() / gl[mk].mean()),
                "total_pct": float((cyl_m3(d, floor_step(L, 0.1)).sum() / est.sum() - 1) * 100)})
    gb = (cyl_m3(dfl, floor_step(L, 0.1)) / est - 1) * 100
    rob.append({"variant": "太さ2cm・長さ0.1mの両方を切り捨て", "thin_pct": float(gb[mt].mean()), "thick_pct": float(gb[mk].mean()),
                "ratio": float(gb[mt].mean() / gb[mk].mean()),
                "total_pct": float((cyl_m3(dfl, floor_step(L, 0.1)).sum() / est.sum() - 1) * 100)})
    for lo_t, lo_k in [(18.0, 48.0), (22.0, 52.0)]:
        m1, m2 = band(d, (lo_t, lo_t + 2)), band(d, (lo_k, lo_k + 2))
        rob.append({"variant": f"帯をずらす（{lo_t:g}〜{lo_t + 2:g}cm と {lo_k:g}〜{lo_k + 2:g}cm、2cm刻み）",
                    "thin_pct": float(g[m1].mean()), "thick_pct": float(g[m2].mean()),
                    "ratio": float(g[m1].mean() / g[m2].mean()), "total_pct": out["main"]["total_gap_pct_vs_no_floor"],
                    "n_thin": int(m1.sum()), "n_thick": int(m2.sum())})
    for x in rob:
        x.setdefault("n_thin", int(mt.sum())); x.setdefault("n_thick", int(mk.sum()))
    out["robust"] = rob

    with open(RES / "a2366_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows_[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows_:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_band_2cm.csv", rows)
    with open(DATA / "logs_floor.csv", "w", encoding="utf-8") as fo:
        fo.write("log,L_m,d_small_cm,d_floor2_cm,gap_pct_vs_no_floor,gap_pct_vs_true\n")
        for i in range(len(d)):
            fo.write(f"{i + 1},{L[i]:.6f},{d[i]:.6f},{dfl[i]:.0f},{g[i]:.6f},{g_true[i]:.6f}\n")

    # ---- 図1：2cm の帯ごとの平均のずれ ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = np.array([x["from_cm"] for x in rows]); ys = np.array([x["gap_pct_mean"] for x in rows])
    cols = [ORANGE if x == THIN[0] else (BLUE if x == THICK[0] else LIGHT) for x in xs]
    ax.bar(xs + 1, ys, width=1.6, color=cols)
    ax.plot(xs + 1, [x["formula_uniform_pct"] for x in rows], "o", color=INK, ms=3.5, label="式：帯の中で太さが一様なら −2÷(帯の下の端＋2)")
    for x0, y0, fm in zip(xs, ys, [x["formula_uniform_pct"] for x in rows]):
        if x0 in (THIN[0], THICK[0]):
            ax.annotate(f"{y0:.2f}%", xy=(x0 + 1, min(y0, fm) - 0.3), xytext=(x0 + 1, min(y0, fm) - 4.5), ha="center", va="top",
                        fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("細い方の端の太さ（cm、2cm の帯）"); ax.set_ylabel("切り捨てない見込みとのずれ（%、帯の平均）")
    ax.set_ylim(min(ys) * 1.25, 0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("同じ2cm 刻みでも、細い丸太ほど割合で大きく小さく出る")
    save(fig, "a2366_by_band.png", SRC + "。橙＝20〜22cm、青＝50〜52cm")

    # ---- 図2：1本ごとのずれ（のこぎりの歯の形） ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.scatter(d, g, s=3, color=GRAY, alpha=0.5)
    ax.scatter(d[mt], g[mt], s=4, color=ORANGE, label=f"20〜22cm（{int(mt.sum())}本）")
    ax.scatter(d[mk], g[mk], s=4, color=BLUE, label=f"50〜52cm（{int(mk.sum())}本）")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("細い方の端の太さ（cm、切り捨てる前）"); ax.set_ylabel("切り捨てない見込みとのずれ（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("偶数ちょうどで0、次の偶数の手前で最も小さく出る")
    save(fig, "a2366_gap_per_log.png", SRC + "。ずれ＝(切り捨てた太さ÷太さ)²−1")

    # ---- 図3：刻みを変える ----
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sub = rob[:5]
    lab = ["太さ1cm刻み", "太さ2cm刻み\n（主な比べ）", "太さ4cm刻み", "太さ4cm刻み\n帯を20〜24・48〜52cm", "長さだけ\n0.1m刻み"]
    xx = np.arange(len(sub)); w = 0.36
    a1 = [x["thin_pct"] for x in sub]; a2 = [x["thick_pct"] for x in sub]
    ax.bar(xx - w / 2, a1, w, color=ORANGE, label="細い丸太（20〜22cm。4組目は20〜24cm）")
    ax.bar(xx + w / 2, a2, w, color=BLUE, label="太い丸太（50〜52cm。4組目は48〜52cm）")
    for xi, p, q in zip(xx, a1, a2):
        ax.text(xi - w / 2, p - 0.4, f"{p:.2f}", ha="center", va="top", fontsize=8.5)
        ax.text(xi + w / 2, q - 0.4, f"{q:.2f}", ha="center", va="top", fontsize=8.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylabel("切り捨てない見込みとのずれ（%、帯の平均）"); ax.set_ylim(min(a1) * 1.3, 0.5)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("刻みを変えると、帯が刻みのどこに当たるかでも変わる")
    save(fig, "a2366_by_step.png", SRC)
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
