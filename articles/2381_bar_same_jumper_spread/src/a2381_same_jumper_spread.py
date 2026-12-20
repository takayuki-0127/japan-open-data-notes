"""2381 大会1,000回で、同じ人の記録は何cmの幅で振れるのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）のまま、1人ずつ1,000回の記録の標準偏差と10%点〜90%点の幅を数える。
確かめ：刻み2・5cm、その日の調子0（毎回の振れだけ）、毎回の振れ2・4cm（e を 2/3・4/3 倍に掛け直す）。
場面の乱数は使わない（場面の種2381は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, field_check, q_inv, FIELD_EXPECTED, START, N_JUMPERS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2381）。企画132の共通の場（乱数 seed 2373）"
NAMES = [f"J{i + 1:02d}" for i in range(N_JUMPERS)]


def per_jumper(rec, b):
    rows = []
    for i in range(N_JUMPERS):
        x = rec[:, i]; x = x[~np.isnan(x)]
        q10, q50, q90 = (float(q_inv(x, q)) for q in (0.1, 0.5, 0.9))
        rows.append({"jumper": NAMES[i], "b": float(b[i]), "n_rec": int(len(x)), "no_rec": int(1000 - len(x)),
                     "mean": float(x.mean()), "sd": float(x.std()), "q10": q10, "q50": q50, "q90": q90,
                     "q90_minus_q10": q90 - q10, "min": float(x.min()), "max": float(x.max()),
                     "n_distinct": int(len(np.unique(x)))})
    return rows


def summary(rows):
    return {"mean_sd": float(np.mean([r["sd"] for r in rows])),
            "mean_q90_minus_q10": float(np.mean([r["q90_minus_q10"] for r in rows])),
            "min_sd": float(min(r["sd"] for r in rows)), "max_sd": float(max(r["sd"] for r in rows)),
            "min_q90_minus_q10": float(min(r["q90_minus_q10"] for r in rows)),
            "max_q90_minus_q10": float(max(r["q90_minus_q10"] for r in rows)),
            "mean_max_minus_min": float(np.mean([r["max"] - r["min"] for r in rows]))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    r = simulate(b, d, e)
    rows = per_jumper(r["rec"], b)
    main_ = summary(rows)
    # その人のその大会の「越えられる高さ」b+d の振れ（置いた値）と比べる
    main_["mean_sd_b_plus_d"] = float(np.mean([(b[i] + d[:, i]).std() for i in range(N_JUMPERS)]))
    main_["no_rec_total"] = int(np.isnan(r["rec"]).sum())
    main_["by_jumper"] = {x["jumper"]: x for x in rows}
    order = list(np.argsort(-b))
    main_["strongest"] = NAMES[order[0]]
    main_["middle_example"] = "J01"
    out["main"] = main_

    # ---- 確かめ ----
    variants = [("共通の場（刻み3cm）", dict(), None),
                ("刻み2cm", dict(hs=heights(START, 2)), None),
                ("刻み5cm", dict(hs=heights(START, 5)), None),
                ("その日の調子0", dict(), "d0"),
                ("毎回の振れ2cm", dict(), "e2"),
                ("毎回の振れ4cm", dict(), "e4")]
    rob = []
    rows_by = {}
    for name, kw, mod in variants:
        dd, ee = d, e
        if mod == "d0":
            dd = np.zeros_like(d)
        elif mod == "e2":
            ee = e * (2.0 / 3.0)
        elif mod == "e4":
            ee = e * (4.0 / 3.0)
        rr = simulate(b, dd, ee, **kw)
        rw = per_jumper(rr["rec"], b)
        rows_by[name] = rw
        s = summary(rw)
        j21 = [x for x in rw if x["jumper"] == "J21"][0]
        j01 = [x for x in rw if x["jumper"] == "J01"][0]
        rob.append({"variant": name, "mean_sd": s["mean_sd"], "mean_q90_minus_q10": s["mean_q90_minus_q10"],
                    "min_sd": s["min_sd"], "max_sd": s["max_sd"],
                    "J21_q10": j21["q10"], "J21_q90": j21["q90"], "J21_sd": j21["sd"],
                    "J01_q10": j01["q10"], "J01_q90": j01["q90"], "J01_sd": j01["sd"],
                    "mean_rec": float(np.nanmean(rr["rec"])), "no_rec": int(np.isnan(rr["rec"]).sum())})
    out["robust"] = rob

    with open(RES / "a2381_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_jumper.csv", rows)
    wcsv(RES / "robust.csv", rob)
    # data：J21・J01 の1,000回の記録、刻みごとの1人ずつの幅
    with open(DATA / "records_J21_J01.csv", "w", encoding="utf-8") as f:
        f.write("meet,J21,J01\n")
        for m in range(r["rec"].shape[0]):
            f.write(f"{m + 1},{r['rec'][m, 20]:.0f},{r['rec'][m, 0]:.0f}\n")
    with open(DATA / "width_by_step.csv", "w", encoding="utf-8") as f:
        f.write("jumper,b,sd_step2,sd_step3,sd_step5,width_step2,width_step3,width_step5\n")
        for i in range(N_JUMPERS):
            a2, a3, a5 = rows_by["刻み2cm"][i], rows_by["共通の場（刻み3cm）"][i], rows_by["刻み5cm"][i]
            f.write(f"{NAMES[i]},{b[i]:.6f},{a2['sd']:.6f},{a3['sd']:.6f},{a5['sd']:.6f},"
                    f"{a2['q90_minus_q10']:.0f},{a3['q90_minus_q10']:.0f},{a5['q90_minus_q10']:.0f}\n")

    # ---- 図1：24人の記録の幅（力の順） ----
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ys = np.arange(N_JUMPERS)
    for y, i in enumerate(order):
        x = rows[i]
        ax.plot([x["min"], x["max"]], [y, y], color=GRAY, lw=1)
        ax.plot([x["q10"], x["q90"]], [y, y], color=BLUE, lw=6, solid_capstyle="butt")
        ax.plot(b[i], y, "o", color=ORANGE, ms=5, zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels([NAMES[i] for i in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("記録（cm）")
    ax.set_title("同じ人の1,000回の記録（刻み3cm）")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=6, label="10%点〜90%点"),
                       Line2D([], [], color=GRAY, lw=1, label="最小〜最大"),
                       Line2D([], [], color=ORANGE, marker="o", lw=0, label="本当の力 b")],
              loc="lower right", fontsize=9, frameon=False)
    ax.text(0.01, 0.99, "上ほど本当の力が強い", transform=ax.transAxes, fontsize=9, va="top", color=INK)
    save(fig, "a2381_range_by_jumper.png", SRC)

    # ---- 図2：J21 と J01 の記録の分かれ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, i, col in ((axes[0], 20, BLUE), (axes[1], 0, ORANGE)):
        x = r["rec"][:, i]; x = x[~np.isnan(x)]
        v, c = np.unique(x, return_counts=True)
        ax.bar(v, c, width=2.2, color=col)
        for vv, cc in zip(v, c):
            if cc >= 20:
                ax.text(vv, cc + 4, str(cc), ha="center", fontsize=7.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5)
        ax.axvline(b[i], color=INK, lw=1, ls="--")
        ax.set_title(f"{NAMES[i]}（本当の力 {b[i]:.1f}cm）", fontsize=11)
        ax.set_xlabel("記録（cm）")
        ax.set_xticks(v[::2] if len(v) > 6 else v)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("大会の数（1,000回のうち）")
    fig.suptitle("記録は3cm ごとの高さに乗って振れる（破線は本当の力）", y=1.02)
    save(fig, "a2381_hist_J21_J01.png", SRC)

    # ---- 図3：置き方を変えたときの振れ（標準偏差と10%点〜90%点の幅） ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    lab = [x["variant"].replace("（刻み3cm）", "\n（刻み3cm）").replace("その日の", "その日の\n").replace("毎回の振れ", "毎回の振れ\n") for x in rob]
    cols = [BLUE, LIGHT, LIGHT, GREEN, GRAY, GRAY]
    for ax, key, yl, tt in ((axes[0], "mean_sd", "標準偏差（24人の平均、cm）", "標準偏差"),
                            (axes[1], "mean_q90_minus_q10", "10%点〜90%点の幅（24人の平均、cm）", "10%点〜90%点の幅")):
        v = [x[key] for x in rob]
        ax.bar(range(len(v)), v, color=cols, width=0.6)
        for k, vv in enumerate(v):
            ax.text(k, vv + max(v) * 0.02, f"{vv:.3f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(len(v))); ax.set_xticklabels(lab, fontsize=8.5)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("置き方を変えたときの、同じ人の記録の振れ", y=1.02)
    save(fig, "a2381_width_variants.png", SRC)

    out_sec = round(time.time() - t0, 1)
    print("sec", out_sec)


if __name__ == "__main__":
    main()
