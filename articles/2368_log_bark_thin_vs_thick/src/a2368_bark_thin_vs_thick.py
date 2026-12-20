"""2368 皮の厚さを引かずに測ると、細い丸太と太い丸太で、体積は何%ずつ多く出るのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）を使う。細い方の端の太さを皮の外で測る（皮の内側の太さ＋2×bark）。
本当の体積はいつも皮の内側。皮の内側で測った細い方の端の見込みとのずれ（%）＝((d＋2b)÷d)²−1 を、
細い丸太（細い方の端 20cm以上22cm未満）と太い丸太（50cm以上52cm未満）で比べる。本当の体積とのずれも並べる。
この場面は場面の乱数を使わない（場面の種2368は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, q_inv, cyl_m3, true_volume,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2368）。企画131の共通の場、乱数 seed 2361"
THIN, THICK = (20.0, 22.0), (50.0, 52.0)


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
    L, D0, t, r, b = f["L"], f["D0"], f["t"], f["r"], f["bark"]
    d = D0 - t * L
    v = true_volume(D0, t, r, L)
    est_in = cyl_m3(d, L)
    est_out = cyl_m3(d + 2 * b, L)
    g = (est_out / est_in - 1) * 100          # ＝((d＋2b)/d)²−1
    g_true = (est_out / v - 1) * 100
    g_true_in = (est_in / v - 1) * 100
    mt, mk = band(d, THIN), band(d, THICK)

    def bs(m):
        return {"n": int(m.sum()), "gap_pct_vs_inside": summ(g[m]), "gap_pct_vs_true": summ(g_true[m]),
                "gap_pct_vs_true_inside_measure": summ(g_true_in[m]), "bark_mean_cm": float(b[m].mean()),
                "d_small_mean_cm": float(d[m].mean()),
                "total_pct_vs_true": float((est_out[m].sum() / v[m].sum() - 1) * 100)}
    thin, thick = bs(mt), bs(mk)
    thin.update(from_cm=THIN[0], to_cm=THIN[1]); thick.update(from_cm=THICK[0], to_cm=THICK[1])
    out["main"] = {
        "thin": thin, "thick": thick,
        "ratio_thin_over_thick": thin["gap_pct_vs_inside"]["mean"] / thick["gap_pct_vs_inside"]["mean"],
        "all_gap_pct_vs_inside": summ(g), "all_gap_pct_vs_true": summ(g_true),
        "total_pct_vs_inside": float((est_out.sum() / est_in.sum() - 1) * 100),
        "total_pct_vs_true": float((est_out.sum() / v.sum() - 1) * 100),
        "total_pct_vs_true_inside_measure": float((est_in.sum() / v.sum() - 1) * 100),
        "n_vs_true_above_zero": int((g_true > 0).sum()),
        "bark_mean_cm": float(b.mean()),
        # 皮の厚さを場の平均（約1cm）に置いたときの式の目安：帯の真ん中の太さで (1＋2×1/d)²−1
        "formula_bark1cm_at_21cm_pct": float(((21 + 2.0) / 21) ** 2 * 100 - 100),
        "formula_bark1cm_at_51cm_pct": float(((51 + 2.0) / 51) ** 2 * 100 - 100),
    }

    # ---- 2cm の帯ごと ----
    rows = []
    for a in np.arange(12.0, 58.0, 2.0):
        m = band(d, (a, a + 2))
        rows.append({"from_cm": float(a), "to_cm": float(a + 2), "n": int(m.sum()), "gap_pct_vs_inside": float(g[m].mean()),
                     "gap_pct_vs_true": float(g_true[m].mean()), "gap_pct_vs_true_inside_measure": float(g_true_in[m].mean())})
    out["by_band_2cm"] = rows

    # ---- 確かめ ----
    rob = []
    def add(name, bb):
        eo = cyl_m3(d + 2 * bb, L); gg = (eo / est_in - 1) * 100; gt = (eo / v - 1) * 100
        rob.append({"variant": name, "thin_pct_vs_inside": float(gg[mt].mean()), "thick_pct_vs_inside": float(gg[mk].mean()),
                    "thin_pct_vs_true": float(gt[mt].mean()), "thick_pct_vs_true": float(gt[mk].mean()),
                    "total_pct_vs_true": float((eo.sum() / v.sum() - 1) * 100)})
    add("場のまま（片側 0.5〜1.5cm）", b)
    for val in [0.5, 1.0, 1.5]:
        add(f"片側 {val:.1f}cm に置きかえ", np.full_like(d, val))
    add("太さに比例（片側 2.5%）", 0.025 * d)
    out["robust"] = rob

    with open(RES / "a2368_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows_[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows_:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_band_2cm.csv", rows)
    with open(DATA / "logs_bark.csv", "w", encoding="utf-8") as fo:
        fo.write("log,L_m,d_small_inside_cm,bark_cm,d_small_outside_cm,v_true_m3,gap_pct_vs_inside,gap_pct_vs_true\n")
        for i in range(len(d)):
            fo.write(f"{i + 1},{L[i]:.6f},{d[i]:.6f},{b[i]:.6f},{d[i] + 2 * b[i]:.6f},{v[i]:.6f},{g[i]:.6f},{g_true[i]:.6f}\n")

    # ---- 図1：細い丸太と太い丸太 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xx = np.arange(2); w = 0.36
    a1 = [thin["gap_pct_vs_inside"]["mean"], thick["gap_pct_vs_inside"]["mean"]]
    a2 = [thin["gap_pct_vs_true"]["mean"], thick["gap_pct_vs_true"]["mean"]]
    ax.bar(xx - w / 2, a1, w, color=ORANGE, label="皮の内側で測った細い方の端の見込みとのずれ")
    ax.bar(xx + w / 2, a2, w, color=BLUE, label="本当の体積（皮の内側）とのずれ")
    for xi, p, q in zip(xx, a1, a2):
        ax.text(xi - w / 2, p + 0.4, f"{p:+.2f}%", ha="center", fontsize=9.5)
        ax.text(xi + w / 2, max(q, 0) + 0.4, f"{q:+.2f}%", ha="center", fontsize=9.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"細い丸太（細い方の端 20〜22cm、{thin['n']}本）", f"太い丸太（50〜52cm、{thick['n']}本）"], fontsize=9.5)
    ax.set_ylabel("皮の外で測ったときのずれ（%、平均）"); ax.set_ylim(-2, max(a1) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("同じ皮の厚さの置き方でも、細い丸太ほど割合で多く出る")
    save(fig, "a2368_thin_vs_thick.png", SRC + "。皮の厚さは片側0.5〜1.5cm")

    # ---- 図2：1本ごとのずれと式 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.scatter(d, g, s=3, color=GRAY, alpha=0.5, label="1本ごと（5,000本）")
    dd = np.linspace(d.min(), d.max(), 300)
    for bb, c in [(0.5, BLUE), (1.0, INK), (1.5, ORANGE)]:
        ax.plot(dd, ((dd + 2 * bb) / dd) ** 2 * 100 - 100, color=c, lw=1.3, label=f"式：皮 片側{bb:.1f}cm")
    for lohi in (THIN, THICK):
        ax.axvspan(lohi[0], lohi[1], color=LIGHT, alpha=0.5, lw=0)
    ax.set_xlabel("細い方の端の太さ（cm、皮の内側）"); ax.set_ylabel("皮の内側で測った見込みとのずれ（%）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("ずれは ((太さ＋2×皮)÷太さ)²−1 で、太さにほぼ反比例して小さくなる")
    save(fig, "a2368_gap_vs_diameter.png", SRC + "。薄い青の帯は 20〜22cm と 50〜52cm")

    # ---- 図3：帯ごとに、皮の分と細い方の端の分を並べる ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = np.array([x["from_cm"] + 1 for x in rows])
    ax.plot(xs, [x["gap_pct_vs_inside"] for x in rows], "o-", color=ORANGE, ms=4, label="皮の分（皮の内側の見込みとのずれ）")
    ax.plot(xs, [x["gap_pct_vs_true_inside_measure"] for x in rows], "o-", color=GRAY, ms=4, label="細い方の端の分（皮の内側で測ったときの本当とのずれ）")
    ax.plot(xs, [x["gap_pct_vs_true"] for x in rows], "o-", color=BLUE, ms=4, label="両方（皮の外で測ったときの本当とのずれ）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("細い方の端の太さ（cm、2cm の帯の真ん中）"); ax.set_ylabel("ずれ（%、帯の平均）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("この場の置き方では、18〜54cm の帯で2つの分がほぼ打ち消し合う")
    save(fig, "a2368_by_band.png", SRC + "。12〜58cm の2cm の帯（12〜14cm は30本、56〜58cm は78本と少ない）")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
