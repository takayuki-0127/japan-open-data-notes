"""2363 両端の太さの平均で出すのと真ん中の太さで出すのとで、本当の体積からどちらの向きに何%ずれるのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本、膨らみなし）をそのまま使う。
見込み①：両端の太さの平均 (D(0)＋D(L))/2 の円の断面積×長さ
見込み②：真ん中の太さ D(L/2) の円の断面積×長さ
並べて：両端の断面積の平均×長さ（太さの平均でなく断面積の平均）
本当の体積＝1cm刻みの断面積の和。
確かめ：形の曲がり r を全部 1.0・1.5・2.0・2.5 に置きかえる（図には1.0〜2.5を0.1刻み）。
この場面は場面の乱数を使わない（場面の種2363は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, diam, true_volume, cyl_m3, area_m2, field_check, q_inv, FIELD_EXPECTED, RES, DATA,
                    save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2363、場の種 2361）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def three(L, D0, t, r):
    d0 = diam(D0, t, r, L, np.zeros_like(L))
    dL = D0 - t * L
    dm = diam(D0, t, r, L, L / 2.0)
    v = true_volume(D0, t, r, L)
    v_ends = cyl_m3((d0 + dL) / 2.0, L)
    v_mid = cyl_m3(dm, L)
    v_area = (area_m2(d0) + area_m2(dL)) / 2.0 * L
    g = {k: (vv / v - 1) * 100 for k, vv in [("ends", v_ends), ("mid", v_mid), ("area", v_area)]}
    tot = {k: float((vv.sum() / v.sum() - 1) * 100) for k, vv in [("ends", v_ends), ("mid", v_mid), ("area", v_area)]}
    return g, tot, v, dm, (d0 + dL) / 2.0


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()
    L, D0, t, r = f["L"], f["D0"], f["t"], f["r"]
    g, tot, v, dm, dmean = three(L, D0, t, r)
    out["main"] = {
        "two_ends_diam": {"per_log_gap_pct": summ(g["ends"]), "total_gap_pct": tot["ends"],
                          "n_smaller": int((g["ends"] < 0).sum())},
        "middle_diam": {"per_log_gap_pct": summ(g["mid"]), "total_gap_pct": tot["mid"],
                        "n_smaller": int((g["mid"] < 0).sum())},
        "two_ends_area": {"per_log_gap_pct": summ(g["area"]), "total_gap_pct": tot["area"],
                          "n_larger": int((g["area"] > 0).sum())},
        "ratio_ends_over_mid_per_log_mean": float(g["ends"].mean() / g["mid"].mean()),
        "n_ends_further_than_mid": int((np.abs(g["ends"]) > np.abs(g["mid"])).sum()),
        "mean_d_mid_cm": float(dm.mean()), "mean_d_two_ends_cm": float(dmean.mean()),
        "n_mid_thicker_than_ends_mean": int((dm > dmean).sum()),
        "n_ends_below_minus1_5pct": int((g["ends"] < -1.5).sum()), "n_mid_below_minus1_5pct": int((g["mid"] < -1.5).sum()),
        "n_ends_below_minus1pct": int((g["ends"] < -1.0).sum()), "n_mid_below_minus1pct": int((g["mid"] < -1.0).sum()),
    }
    # 形の曲がり r を置きかえる
    rob = []
    for rr in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5]:
        gr, tr, _, _, _ = three(L, D0, t, np.full_like(r, rr))
        rob.append({"r": rr, "ends_per_log_mean_pct": float(gr["ends"].mean()),
                    "mid_per_log_mean_pct": float(gr["mid"].mean()), "area_per_log_mean_pct": float(gr["area"].mean()),
                    "ends_total_pct": tr["ends"], "mid_total_pct": tr["mid"], "area_total_pct": tr["area"],
                    "max_abs_mid_pct": float(np.abs(gr["mid"]).max()),
                    "max_abs_ends_minus_mid_pct": float(np.abs(gr["ends"] - gr["mid"]).max())})
    out["robust_r"] = rob
    out["robust_r_main"] = [x for x in rob if x["r"] in (1.0, 1.5, 2.0, 2.5)]

    with open(RES / "a2363_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[kk]:.6f}" if isinstance(x[kk], float) else str(x[kk]) for kk in ks) + "\n")
    wcsv(RES / "robust_r.csv", rob)
    with open(DATA / "logs_gap_three.csv", "w", encoding="utf-8") as fh:
        fh.write("log,L_m,D0_cm,taper_cm_per_m,r,v_true_m3,gap_two_ends_diam_pct,gap_middle_pct,gap_two_ends_area_pct\n")
        for i in range(len(L)):
            fh.write(f"{i + 1},{L[i]:.5f},{D0[i]:.5f},{t[i]:.5f},{r[i]:.5f},{v[i]:.6f},{g['ends'][i]:.5f},"
                     f"{g['mid'][i]:.5f},{g['area'][i]:.5f}\n")

    # ---- 図1：3つの出し方（1本ごとの平均） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    labs = ["両端の太さの平均", "真ん中の太さ", "（並べて）両端の\n断面積の平均"]
    vals = [g["ends"].mean(), g["mid"].mean(), g["area"].mean()]
    ax.bar(range(3), vals, color=[BLUE, ORANGE, LIGHT], width=0.55)
    for i, vv in enumerate(vals):
        ax.text(i, vv + (0.012 if vv > 0 else -0.012), f"{vv:+.4f}%", ha="center", va="bottom" if vv > 0 else "top",
                fontsize=9.5)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(-0.4, 0.32)
    ax.set_ylabel("本当の体積とのずれ（%、1本ごとの平均）")
    ax.set_title("太さで出す2つは小さい向き、両端の平均のほうが大きくずれる")
    save(fig, "a2363_three_ways.png", SRC)

    # ---- 図2：形の曲がり r とずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [x["r"] for x in rob]
    ax.plot(xs, [x["ends_per_log_mean_pct"] for x in rob], color=BLUE, marker="o", ms=4, lw=2, label="両端の太さの平均")
    ax.plot(xs, [x["mid_per_log_mean_pct"] for x in rob], color=ORANGE, marker="s", ms=4, lw=2, label="真ん中の太さ")
    ax.plot(xs, [x["area_per_log_mean_pct"] for x in rob], color=GRAY, ls="--", lw=1.4, label="両端の断面積の平均")
    ax.axvspan(1.2, 1.8, color=LIGHT, alpha=0.35, lw=0)
    ax.text(1.5, 0.62, "この場の r（1.2〜1.8）", ha="center", fontsize=9, color=INK)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlabel("形の曲がり r（5,000本とも同じ値に置きかえ。1＝断面積がまっすぐ減る、2＝円すいの一部）")
    ax.set_ylabel("ずれ（%、1本ごとの平均）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_ylim(-0.6, 0.75)
    ax.set_title("r＝2 で2つの太さの出し方は重なり、その先で大小が入れかわる")
    save(fig, "a2363_by_r.png", SRC)

    # ---- 図3：1本ごとのずれ（両端と真ん中） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(-1.5, 0.0001, 0.025)
    ax.hist(np.clip(g["ends"], -1.5, None), bins=bins, color=BLUE, alpha=0.7, label="両端の太さの平均")
    ax.hist(np.clip(g["mid"], -1.5, None), bins=bins, color=ORANGE, alpha=0.6, label="真ん中の太さ")
    ax.set_xlabel("本当の体積とのずれ（%、1本ごと。−1.5%より小さい丸太は左端の棒に入れた）")
    ax.set_ylabel("丸太の本数")
    ax.legend(loc="upper left", frameon=False)
    ax.text(-1.45, ax.get_ylim()[1] * 0.62,
            f"−1.5%より小さい丸太：両端の平均 {int((g['ends'] < -1.5).sum())}本、真ん中 {int((g['mid'] < -1.5).sum())}本",
            fontsize=9)
    ax.set_title("どちらも5,000本とも小さく出て、両端の平均のほうが左へ長く伸びる")
    save(fig, "a2363_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
