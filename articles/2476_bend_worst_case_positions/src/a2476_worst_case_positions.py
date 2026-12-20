"""2476 曲げる位置の±0.2mmを8か所分そのまま足した最悪の幅は、10,000個の本当の振れより何倍広いのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P02（厚さ2mm・丸み2mm・90度8か所、上下に交互に曲げる段々の形）を、
本当の切る長さで切る。曲げる位置は板の端を基準（共通の場のまま）。位置のずれだけを入れる（thick_sd=0）。
数える量：段々の幅＝横の辺の外の寸法の合計 F'_0＋F'_2＋F'_4＋F'_6＋F'_8 の、図面（200mm）との差。
最悪の幅＝±(8×0.2)＝±1.6mm。本当の振れ＝0.135%点〜99.865%点の幅の半分と、最大の外れ（絶対値）。
確かめ：曲げの数2〜8（P02 の前の辺だけ使う）、位置のずれを ±0.2mm の一様に置く（新しい乱数、種2476）、
厚さのばらつき（±3%）も入れた場合。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, cut_length, finished, field_check, q_inv, FIELD_EXPECTED, POS_SD, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2476
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品 P02、10,000個"
POS_PM = 0.2


def spread(x):
    x = np.asarray(x, float)
    lo, hi = float(q_inv(x, 0.00135)), float(q_inv(x, 0.99865))
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": lo, "q99865": hi, "half_w9973": (hi - lo) / 2,
            "min": float(x.min()), "max": float(x.max()), "max_abs": float(np.abs(x).max())}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")


def sub_part(p, k):
    return dict(name=f"{p['name']}_{k}", t=p["t"], r=p["r"], ang=[90.0] * k, F=list(p["F"][:k + 1]), n=k, tol=TOL)


def width_err(p, zt, zp, **kw):
    """段々の幅（横の辺＝偶数番目の辺の外の寸法の合計）−図面"""
    f = finished(p, zt, zp, **kw)
    return f[:, 0::2].sum(1) - float(np.sum(np.asarray(p["F"])[0::2]))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p2 = parts[1]
    n = p2["n"]

    # ---- 主な値 ----
    w = width_err(p2, zt[1], zp[1], thick_sd=0)
    s = spread(w)
    worst = n * POS_PM
    e = POS_SD * zp[1][:, :n]
    alt = (e * np.array([(-1) ** i for i in range(n)])).sum(1)      # e1−e2+e3−…−e8
    out["main"] = {
        "width_drawing": float(np.sum(np.asarray(p2["F"])[0::2])), "worst_pm": worst, "width": s,
        "ratio_worst_to_half_w9973": worst / s["half_w9973"], "ratio_worst_to_max_abs": worst / s["max_abs"],
        "formula_sd": float(np.sqrt(n) * POS_SD), "formula_ratio": float(n / np.sqrt(n)),
        "alt_sum_max_abs_diff": float(np.abs(w - alt).max()),
        "pct_beyond_half_worst": float(100 * np.mean(np.abs(w) > worst / 2)),
    }

    # ---- 確かめ：曲げの数2〜8 ----
    by_n = []
    for k in range(2, 9):
        pk = sub_part(p2, k)
        sk = spread(width_err(pk, zt[1], zp[1], thick_sd=0))
        by_n.append({"bends": k, "worst_pm": k * POS_PM, "sd": sk["sd"], "q00135": sk["q00135"], "q99865": sk["q99865"],
                     "half_w9973": sk["half_w9973"], "max_abs": sk["max_abs"],
                     "ratio_worst_to_half_w9973": k * POS_PM / sk["half_w9973"], "ratio_worst_to_max_abs": k * POS_PM / sk["max_abs"],
                     "formula_ratio": float(np.sqrt(k))})
    out["by_bends"] = by_n

    # ---- 確かめ：一様のずれ、厚さも入れる ----
    rng = np.random.default_rng(NO)
    zu = rng.uniform(-1.0, 1.0, size=(zt.shape[1], 8))
    su = spread(width_err(p2, zt[1], zu, thick_sd=0, pos_sd=POS_PM))
    st = spread(width_err(p2, zt[1], zp[1]))
    rob = []
    for lab, x, f_sd in [("位置のずれ：標準偏差0.2/3mm（主な値）", s, float(np.sqrt(n) * POS_SD)),
                         ("位置のずれ：±0.2mm の一様（種2476）", su, float(np.sqrt(n) * POS_PM / np.sqrt(3))),
                         ("位置のずれ＋厚さ±3%", st, None)]:
        rob.append({"variant": lab, "sd": x["sd"], "formula_sd": f_sd,
                    "q00135": x["q00135"], "q99865": x["q99865"], "half_w9973": x["half_w9973"], "min": x["min"], "max": x["max"],
                    "max_abs": x["max_abs"], "ratio_worst_to_half_w9973": worst / x["half_w9973"],
                    "ratio_worst_to_max_abs": worst / x["max_abs"]})
    out["robust"] = rob

    with open(RES / "a2476_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_bends.csv", by_n)
    wcsv(RES / "robust.csv", rob)
    edges = np.round(np.arange(-1.8, 1.8001, 0.02), 2)
    cn, _ = np.histogram(w, edges)
    cu, _ = np.histogram(width_err(p2, zt[1], zu, thick_sd=0, pos_sd=POS_PM), edges)
    wcsv(DATA / "hist_width_err.csv", [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "main": int(cn[i]), "uniform": int(cu[i])}
                                         for i in range(len(cn))])

    # ---- 図1：段々の幅のずれと最悪の幅 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ctr = (edges[:-1] + edges[1:]) / 2
    ax.bar(ctr, cn, width=0.02, color=BLUE, alpha=0.9, label="10,000個（位置のずれだけ）")
    ymax = max(cn) * 1.25
    for v in (-worst, worst):
        ax.axvline(v, color=ORANGE, lw=2)
    ax.text(worst - 0.03, ymax * 0.9, f"最悪の幅\n±{worst:.1f}mm", color=ORANGE, ha="right", fontsize=9)
    for v in (s["q00135"], s["q99865"]):
        ax.axvline(v, color=INK, ls="--", lw=1.1)
    ax.text(s["q99865"] + 0.03, ymax * 0.6, f"99.865%点\n{s['q99865']:+.4f}", fontsize=9)
    ax.text(s["q00135"] - 0.03, ymax * 0.6, f"0.135%点\n{s['q00135']:+.4f}", fontsize=9, ha="right")
    ax.set_xlim(-1.8, 1.8); ax.set_ylim(0, ymax)
    ax.set_xlabel("段々の幅（横の辺の合計）−図面200mm（mm）"); ax.set_ylabel("個数（0.02mm ごと）")
    ax.set_title(f"最悪の幅は0.135%点〜99.865%点の幅の半分の{worst / s['half_w9973']:.2f}倍")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2476_hist_width.png", SRC + "。端を基準、厚さのばらつきなし")

    # ---- 図2：曲げの数と倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ks = np.array([r["bends"] for r in by_n])
    ax.plot(ks, np.sqrt(ks), color=GRAY, lw=6, alpha=0.45, label="式：曲げの数÷√曲げの数＝√曲げの数")
    ax.plot(ks, [r["ratio_worst_to_half_w9973"] for r in by_n], "o-", color=BLUE, lw=2, label="最悪の幅÷（0.135%点〜99.865%点の幅の半分）")
    ax.plot(ks, [r["ratio_worst_to_max_abs"] for r in by_n], "s-", color=ORANGE, lw=2, label="最悪の幅÷10,000個の最大の外れ")
    ax.set_xticks(ks); ax.set_ylim(0, 3.3)
    ax.set_xlabel("曲げの数（P02 の前から）"); ax.set_ylabel("何倍か")
    ax.set_title("曲げが多いほど、最悪の幅は本当の振れより広くなる")
    ax.legend(fontsize=8.8, frameon=False, loc="lower right")
    save(fig, "a2476_ratio_by_bends.png", SRC + "。端を基準、厚さのばらつきなし")

    # ---- 図3：置き方ごとの本当の振れと最悪の幅 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    labs = ["標準偏差0.2/3mm\n（主な値）", "±0.2mm の一様\n（種2476）", "位置のずれ\n＋厚さ±3%"]
    ys = np.arange(len(rob))[::-1]
    ax.barh(ys + 0.18, [r["half_w9973"] for r in rob], height=0.34, color=BLUE, label="0.135%点〜99.865%点の幅の半分")
    ax.barh(ys - 0.18, [r["max_abs"] for r in rob], height=0.34, color=GRAY, label="10,000個の最大の外れ")
    for y, r in zip(ys, rob):
        ax.text(r["half_w9973"] + 0.02, y + 0.18, f"{r['half_w9973']:.4f}", va="center", fontsize=8.5)
        ax.text(r["max_abs"] + 0.02, y - 0.18, f"{r['max_abs']:.4f}", va="center", fontsize=8.5)
    ax.axvline(worst, color=ORANGE, lw=2); ax.text(worst - 0.02, len(rob) - 0.45, f"最悪の幅 {worst:.1f}mm", color=ORANGE, ha="right", fontsize=9)
    ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlim(0, 1.75); ax.set_ylim(-0.6, len(rob) - 0.3)
    ax.set_xlabel("段々の幅の振れ（mm）")
    ax.set_title("置き方を変えても、最悪の幅のほうが広い")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, "a2476_robust.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
