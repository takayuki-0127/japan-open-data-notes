"""2362 長さ6mの丸太は2mの丸太より、細い方の端で測った体積のずれが何倍大きいのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）の元の太さ・細くなる量・形の曲がり r はそのままにし、
長さだけを全部 2m・4m・6m に置きかえる（細い方の端＝D0−t×長さ。形は同じ決まりで作り直す）。
見込み＝細い方の端の太さの円の断面積×長さ。本当の体積＝1cm刻みの断面積の和。
数える量：1本ごとのずれの平均（主）と合計どうしのずれ。何倍か＝6mの平均÷2mの平均。
確かめ：合計どうしの比、細くなる量の帯ごとの比、場の長さのまま 2〜2.5m と 5.5〜6m の丸太の比べ、
長さ 2〜6m を0.5m刻みにした並び。
この場面は場面の乱数を使わない（場面の種2362は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, true_volume, cyl_m3, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2362、場の種 2361）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def gaps(L, D0, t, r):
    ds = D0 - t * L
    v = true_volume(D0, t, r, L)
    vs = cyl_m3(ds, L)
    return v, vs, (vs / v - 1) * 100


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    res = {}
    for LL in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]:
        v, vs, g = gaps(np.full_like(L, LL), D0, t, r)
        res[LL] = (v, vs, g)
    by_len = []
    for LL, (v, vs, g) in res.items():
        by_len.append({"length_m": LL, "per_log_mean_pct": float(g.mean()), "per_log_q10_pct": float(q_inv(g, 0.1)),
                       "per_log_q90_pct": float(q_inv(g, 0.9)), "per_log_min_pct": float(g.min()),
                       "total_gap_pct": float((vs.sum() / v.sum() - 1) * 100),
                       "ratio_per_log_mean_to_2m": float(g.mean() / res[2.0][2].mean())})
    g2, g4, g6 = res[2.0][2], res[4.0][2], res[6.0][2]
    tot = {LL: float((res[LL][1].sum() / res[LL][0].sum() - 1) * 100) for LL in res}
    out["main"] = {
        "len2": {"per_log_gap_pct": summ(g2), "total_gap_pct": tot[2.0]},
        "len4": {"per_log_gap_pct": summ(g4), "total_gap_pct": tot[4.0]},
        "len6": {"per_log_gap_pct": summ(g6), "total_gap_pct": tot[6.0]},
        "ratio_6_over_2_per_log_mean": float(g6.mean() / g2.mean()),
        "ratio_4_over_2_per_log_mean": float(g4.mean() / g2.mean()),
        "ratio_6_over_2_total": tot[6.0] / tot[2.0],
        "per_log_ratio_6_over_2": summ(g6 / g2),
        "n_6m_gap_larger_than_3x": int((g6 / g2 > 3).sum()),
        "n_6m_gap_larger": int((g6 < g2).sum()),
    }
    # 細くなる量の帯ごとの比
    bands = []
    for lo, hi in [(0.5, 0.7), (0.7, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.5)]:
        m = (t >= lo) & (t < hi) if hi < 1.5 else (t >= lo) & (t <= hi)
        bands.append({"taper_from": lo, "taper_to": hi, "n": int(m.sum()), "mean2_pct": float(g2[m].mean()),
                      "mean6_pct": float(g6[m].mean()), "ratio_6_over_2": float(g6[m].mean() / g2[m].mean())})
    out["by_taper"] = bands
    # 場の長さのまま：2〜2.5m と 5.5〜6m の丸太（ほかの値が混ざる比べ方）
    vf, vsf, gf = gaps(L, D0, t, r)
    ms, ml = (L >= 2.0) & (L < 2.5), (L >= 5.5) & (L <= 6.0)
    out["field_length_compare"] = {
        "short_n": int(ms.sum()), "long_n": int(ml.sum()),
        "short_mean_pct": float(gf[ms].mean()), "long_mean_pct": float(gf[ml].mean()),
        "ratio_long_over_short": float(gf[ml].mean() / gf[ms].mean()),
        "short_mean_L_m": float(L[ms].mean()), "long_mean_L_m": float(L[ml].mean()),
        "short_mean_D0_cm": float(D0[ms].mean()), "long_mean_D0_cm": float(D0[ml].mean()),
    }
    out["by_length"] = by_len

    with open(RES / "a2362_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[kk]:.6f}" if isinstance(x[kk], float) else str(x[kk]) for kk in ks) + "\n")
    wcsv(RES / "by_length.csv", by_len)
    wcsv(RES / "by_taper.csv", bands)
    with open(DATA / "logs_gap_2m_6m.csv", "w", encoding="utf-8") as fh:
        fh.write("log,D0_cm,taper_cm_per_m,r,gap_2m_pct,gap_4m_pct,gap_6m_pct\n")
        for i in range(len(L)):
            fh.write(f"{i + 1},{D0[i]:.5f},{t[i]:.5f},{r[i]:.5f},{g2[i]:.4f},{g4[i]:.4f},{g6[i]:.4f}\n")

    # ---- 図1：長さとずれ（1本ごとの平均） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = [b["length_m"] for b in by_len]
    ys = [b["per_log_mean_pct"] for b in by_len]
    ax.plot(xs, [ys[0] * x / 2.0 for x in xs], color=GRAY, ls="--", lw=1.3, label="長さに比例（2mの値×長さ÷2）")
    ax.plot(xs, ys, color=BLUE, marker="o", lw=2, label="1本ごとのずれの平均")
    ax.plot(xs, [b["total_gap_pct"] for b in by_len], color=ORANGE, marker="s", lw=1.6, label="合計どうしのずれ")
    for x, y in [(2.0, ys[0]), (6.0, ys[-1])]:
        ax.text(x, y - 0.9, f"{y:.2f}%", ha="center", va="top", fontsize=9, color=BLUE)
    ax.set_xlabel("丸太の長さ（m、5,000本とも同じ長さに置きかえ）")
    ax.set_ylabel("細い方の端で出した体積のずれ（%）")
    ax.set_ylim(min(ys) * 1.25, 0)
    ax.axhline(0, color=GRAY, lw=1)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    ax.set_title(f"6mは2mの{out['main']['ratio_6_over_2_per_log_mean']:.2f}倍（1本ごとの平均）")
    save(fig, "a2362_gap_by_length.png", SRC)

    # ---- 図2：1本ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rr = g6 / g2
    ax.hist(rr, bins=np.arange(2.9, rr.max() + 0.05, 0.02), color=BLUE, edgecolor="white")
    ax.axvline(3.0, color=GRAY, lw=1.2, ls="--")
    ax.text(2.993, ax.get_ylim()[1] * 0.9, "長さの比 3倍", color=GRAY, fontsize=9, ha="right")
    ax.set_xlabel("同じ丸太の、6mのずれ÷2mのずれ（倍）")
    ax.set_ylabel("丸太の本数")
    ax.set_title("同じ丸太で比べると、5,000本とも3倍を超える")
    save(fig, "a2362_ratio_per_log.png", SRC)

    # ---- 図3：細くなる量の帯 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xb = np.arange(len(bands))
    w = 0.38
    ax.bar(xb - w / 2, [b["mean2_pct"] for b in bands], width=w, color=LIGHT, label="2m")
    ax.bar(xb + w / 2, [b["mean6_pct"] for b in bands], width=w, color=BLUE, label="6m")
    for i, b in enumerate(bands):
        ax.text(i + w / 2, b["mean6_pct"] - 0.5, f"{b['ratio_6_over_2']:.2f}倍", ha="center", va="top", fontsize=9)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b['taper_from']:.1f}〜{b['taper_to']:.1f}" for b in bands])
    ax.set_xlabel("1mあたり細くなる量の帯（cm/m）")
    ax.set_ylabel("1本ごとのずれの平均（%）")
    ax.set_ylim(min(b["mean6_pct"] for b in bands) * 1.25, 0)
    ax.axhline(0, color=GRAY, lw=1)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("よく細くなる丸太ほど、何倍かも少し大きい")
    save(fig, "a2362_by_taper.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
