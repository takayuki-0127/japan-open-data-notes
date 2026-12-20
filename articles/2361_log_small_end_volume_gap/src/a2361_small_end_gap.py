"""2361 細い方の端の太さと長さで出した体積は、細かく刻んで足した本当の体積より何%小さく出るのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）をそのまま使う。
見込み＝細い方の端の太さ D(L) の円の断面積×長さ。本当の体積＝1cm刻みの断面積の和。
確かめ：形の曲がり r を全部 1.0・1.2・1.5・1.8・2.0 に置きかえる。細くなる量の帯で分ける。
この場面は場面の乱数を使わない（場面の種2361は使わない。場の5,000本に測り方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, diam, true_volume, cyl_m3, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2361、場の種 2361）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def gaps(L, D0, t, r):
    ds = D0 - t * L
    v = true_volume(D0, t, r, L)
    vs = cyl_m3(ds, L)
    return ds, v, vs, (vs / v - 1) * 100


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    ds, v, vs, g = gaps(L, D0, t, r)
    dm = diam(D0, t, r, L, L / 2.0)
    out["main"] = {
        "n_logs": int(len(L)),
        "sum_true_m3": float(v.sum()), "sum_small_end_m3": float(vs.sum()),
        "total_gap_pct": float((vs.sum() / v.sum() - 1) * 100),
        "per_log_gap_pct": summ(g),
        "n_smaller": int((g < 0).sum()), "n_larger": int((g > 0).sum()),
        "mean_d_small_cm": float(ds.mean()), "mean_D0_cm": float(D0.mean()), "mean_d_mid_cm": float(dm.mean()),
        "taper_total_cm": summ(t * L),
    }
    # 形の曲がり r を全部置きかえる（作りどおりの比べ：r＝2 は円すいの一部で式が出る）
    rob = []
    for rr in [1.0, 1.2, 1.5, 1.8, 2.0]:
        R = np.full_like(r, rr)
        _, v2, vs2, g2 = gaps(L, D0, t, R)
        row = {"variant": f"r={rr}", "r": rr, "total_gap_pct": float((vs2.sum() / v2.sum() - 1) * 100),
               "per_log_mean_pct": float(g2.mean()), "per_log_q10_pct": float(q_inv(g2, 0.1)),
               "per_log_q90_pct": float(q_inv(g2, 0.9))}
        if rr == 2.0:
            # 円すいの一部の体積の式：πL/12×(D0²＋D0d＋d²) と、細い方の端のずれ 3d²/(D0²＋D0d＋d²)−1
            fg = (3 * ds ** 2 / (D0 ** 2 + D0 * ds + ds ** 2) - 1) * 100
            row["formula_per_log_mean_pct"] = float(fg.mean())
            row["max_abs_slice_minus_formula_pct"] = float(np.abs(g2 - fg).max())
        rob.append(row)
    rob.append({"variant": "場のまま（r 一様1.2〜1.8）", "r": float("nan"), "total_gap_pct": out["main"]["total_gap_pct"],
                "per_log_mean_pct": float(g.mean()), "per_log_q10_pct": float(q_inv(g, 0.1)),
                "per_log_q90_pct": float(q_inv(g, 0.9))})
    out["robust_r"] = rob
    # 細くなる量の帯
    bands = []
    for lo, hi in [(0.5, 0.7), (0.7, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.5)]:
        m = (t >= lo) & (t < hi) if hi < 1.5 else (t >= lo) & (t <= hi)
        bands.append({"taper_from": lo, "taper_to": hi, "n": int(m.sum()), "per_log_mean_pct": float(g[m].mean()),
                      "total_gap_pct": float((vs[m].sum() / v[m].sum() - 1) * 100),
                      "per_log_min_pct": float(g[m].min()), "per_log_max_pct": float(g[m].max())})
    out["by_taper"] = bands
    # 細くなる量×長さ÷元の太さ（どれだけ細くなるかの割合）との関係
    k = t * L / D0
    kb = []
    for lo, hi in [(0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.30), (0.30, 0.50)]:
        m = (k >= lo) & (k < hi)
        kb.append({"ratio_from": lo, "ratio_to": hi, "n": int(m.sum()),
                   "per_log_mean_pct": float(g[m].mean()) if m.any() else float("nan")})
    out["by_taper_ratio"] = kb
    out["corr_gap_vs_taper_ratio"] = float(np.corrcoef(g, k)[0, 1])

    with open(RES / "a2361_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[kk]:.6f}" if isinstance(x[kk], float) else str(x[kk]) for kk in ks) + "\n")
    wcsv(RES / "robust_r.csv", [{kk: rw.get(kk, float("nan")) for kk in
                                 ["variant", "r", "total_gap_pct", "per_log_mean_pct", "per_log_q10_pct", "per_log_q90_pct"]}
                                for rw in rob])
    wcsv(RES / "by_taper.csv", bands)
    with open(DATA / "logs_gap.csv", "w", encoding="utf-8") as fh:
        fh.write("log,L_m,D0_cm,taper_cm_per_m,r,d_small_cm,v_true_m3,v_small_end_m3,gap_pct\n")
        for i in range(len(L)):
            fh.write(f"{i + 1},{L[i]:.5f},{D0[i]:.5f},{t[i]:.5f},{r[i]:.5f},{ds[i]:.5f},{v[i]:.6f},{vs[i]:.6f},{g[i]:.4f}\n")

    # ---- 図1：1本ごとのずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(g.min()), 0.5, 1.0)
    ax.hist(g, bins=bins, color=BLUE, edgecolor="white")
    tg = out["main"]["total_gap_pct"]
    ax.axvline(tg, color=ORANGE, lw=2)
    ax.axvline(g.mean(), color=INK, lw=1.2, ls="--")
    ymax = ax.get_ylim()[1]
    ax.text(-48, ymax * 0.92, f"実線：5,000本の合計どうしのずれ {tg:.2f}%", color=ORANGE, fontsize=9.5)
    ax.text(-48, ymax * 0.84, f"点線：1本ごとのずれの平均 {g.mean():.2f}%", color=INK, fontsize=9.5)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlabel("細い方の端で出した体積のずれ（%、本当の体積との比べ）")
    ax.set_ylabel("丸太の本数")
    ax.set_title("5,000本とも小さく出る（0%より右に出た丸太は0本）")
    save(fig, "a2361_gap_hist.png", SRC)

    # ---- 図2：どれだけ細くなるかの割合とずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(k * 100, g, s=3, color=BLUE, alpha=0.35, linewidths=0)
    xs = np.linspace(0, k.max(), 200)
    # r＝2（円すいの一部）の式：d/D0＝1−k のときのずれ
    q = 1 - xs
    ax.plot(xs * 100, (3 * q ** 2 / (1 + q + q ** 2) - 1) * 100, color=ORANGE, lw=2,
            label="円すいの一部（r＝2）の式")
    ax.set_xlabel("細くなった割合（1mあたり細くなる量×長さ÷元の太さ、%）")
    ax.set_ylabel("ずれ（%）")
    ax.set_xlim(0, None)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    ax.set_title("ずれは、元から細い方の端までに細くなった割合でほぼ決まる")
    save(fig, "a2361_gap_vs_taper.png", SRC)

    # ---- 図3：形の曲がり r を置きかえる ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = [rw["variant"].replace("場のまま（r 一様1.2〜1.8）", "場のまま\n（1.2〜1.8）").replace("r=", "r＝") for rw in rob]
    vals = [rw["total_gap_pct"] for rw in rob]
    cols = [LIGHT] * 5 + [BLUE]
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, vv in enumerate(vals):
        ax.text(i, vv - 0.3, f"{vv:.2f}%", ha="center", va="top", fontsize=9)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(min(vals) * 1.2, 0)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylabel("5,000本の合計どうしのずれ（%）")
    ax.set_title("形の曲がり r を変えても、合計のずれはほとんど動かない")
    save(fig, "a2361_robust_r.png", SRC)
    out["run_sec"] = round(time.time() - t0, 1)
    print("done", out["run_sec"])


if __name__ == "__main__":
    main()
