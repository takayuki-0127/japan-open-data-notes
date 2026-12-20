"""2475 厚さ0.5mmの板で決めた伸びの分の割合を厚さ6mmの板に当てはめると、切る長さは何mmずれるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の言葉と式を使う。丸み2mm（同じ型）・90度で、厚さ0.5mm と6mm。
伸びの分の割合＝D÷t（厚さ0.5mm で決める）。厚さ6mm の D をこの割合×6mm として切る長さを出し、
本当の D との差を1か所あたりと、4か所・8か所の部品（場面で置く S7_4・S7_8）で書く。
S7_n：厚さ6mm・丸み2mm・90度 n か所、辺のまっすぐな部分は全部30mm、外の寸法 F＝30＋（隣の曲げの数）×(r＋t)。
ばらつき（厚さ±3%・位置±0.2mm）は共通の場の P02 の乱数（zt[1]・zp[1]）を使う。場面の種2475は使わない。
確かめ：厚さ1〜5mm（丸み2mm）、丸みを厚さに合わせる（丸み＝厚さ）、丸み1・4mm。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, bend_ded, k_true, cut_length, finished, field_check, q_inv, FIELD_EXPECTED, T_LIST, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2475
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品、90度の曲げ"
T_SMALL, T_BIG, R0 = 0.5, 6.0, 2.0


def spread(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)),
            "q99865": float(q_inv(x, 0.99865)), "min": float(x.min()), "max": float(x.max()),
            "out_tol_pct": float(100 * np.mean(np.abs(x) > TOL))}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def ratio(t, r):
    return float(bend_ded(90.0, r, t)) / t


def shift_per_bend(t, r, c):
    """割合 c を厚さ t に当てはめたときの、1か所あたりの仕上がりのずれ（本当の D − c×t。−なら短い）"""
    return float(bend_ded(90.0, r, t)) - c * t


def s7_part(n, t=T_BIG, r=R0, s=30.0):
    adj = np.full(n + 1, 2.0); adj[0] = adj[-1] = 1.0
    F = s + adj * (r + t)
    return dict(name=f"S7_{n}", t=t, r=r, ang=[90.0] * n, F=list(F), n=n, tol=TOL)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()

    # ---- 主な値 ----
    c05 = ratio(T_SMALL, R0)
    d6 = float(bend_ded(90.0, R0, T_BIG))
    out["main"] = {"r": R0, "ratio_t05": c05, "ded_t05": float(bend_ded(90.0, R0, T_SMALL)), "ded_t6_true": d6,
                   "ded_t6_by_ratio": c05 * T_BIG, "shift_per_bend": shift_per_bend(T_BIG, R0, c05),
                   "k_t05": float(k_true(R0, T_SMALL)), "k_t6": float(k_true(R0, T_BIG)),
                   "r_over_t_05": R0 / T_SMALL, "r_over_t_6": R0 / T_BIG}

    # ---- 部品（1・4・8か所）で数える ----
    rows = []
    for n in (1, 4, 8):
        p = s7_part(n)
        L_ratio = cut_length(p, "ded", ded=c05 * T_BIG)
        L_true = cut_length(p, "true")
        S = float(np.sum(p["F"]))
        e_ratio = finished(p, zt[1], zp[1], L=L_ratio).sum(1) - S
        e_true = finished(p, zt[1], zp[1]).sum(1) - S
        sr, st = spread(e_ratio), spread(e_true)
        rows.append({"bends": n, "F_sum": S, "cut_true": L_true, "cut_by_ratio": L_ratio, "nominal_err": L_ratio - L_true,
                     "ratio_mean": sr["mean"], "ratio_q00135": sr["q00135"], "ratio_q99865": sr["q99865"],
                     "ratio_min": sr["min"], "ratio_max": sr["max"], "ratio_out_tol_pct": sr["out_tol_pct"],
                     "true_mean": st["mean"], "true_q00135": st["q00135"], "true_q99865": st["q99865"],
                     "true_out_tol_pct": st["out_tol_pct"]})
    out["parts"] = rows
    out["parts_F"] = {f"S7_{n}": s7_part(n)["F"] for n in (1, 4, 8)}

    # ---- 確かめ：厚さごと（丸み2mm）、丸み＝厚さ、丸み1・4mm ----
    by_t = []
    for t in T_LIST:
        t = float(t)
        row = {"t": t, "ratio_r2": ratio(t, 2.0), "shift_r2": shift_per_bend(t, 2.0, c05)}
        for r in (1.0, 4.0):
            row[f"ratio_r{int(r)}"] = ratio(t, r)
            row[f"shift_r{int(r)}"] = shift_per_bend(t, r, ratio(T_SMALL, r))
        row["ratio_r_eq_t"] = ratio(t, t)
        row["shift_r_eq_t"] = shift_per_bend(t, t, ratio(T_SMALL, T_SMALL))
        by_t.append(row)
    out["by_t"] = by_t
    out["robust_t6"] = [
        {"variant": "丸み2mm（主な値）", "r": 2.0, "ratio_t05": c05, "ded_t6_true": d6, "shift_per_bend": shift_per_bend(6.0, 2.0, c05)},
        {"variant": "丸み1mm", "r": 1.0, "ratio_t05": ratio(0.5, 1.0), "ded_t6_true": float(bend_ded(90.0, 1.0, 6.0)),
         "shift_per_bend": shift_per_bend(6.0, 1.0, ratio(0.5, 1.0))},
        {"variant": "丸み4mm", "r": 4.0, "ratio_t05": ratio(0.5, 4.0), "ded_t6_true": float(bend_ded(90.0, 4.0, 6.0)),
         "shift_per_bend": shift_per_bend(6.0, 4.0, ratio(0.5, 4.0))},
        {"variant": "丸み＝厚さ（0.5mm で決め、6mm には丸み6mm）", "r": None, "ratio_t05": ratio(0.5, 0.5),
         "ded_t6_true": float(bend_ded(90.0, 6.0, 6.0)), "shift_per_bend": shift_per_bend(6.0, 6.0, ratio(0.5, 0.5))},
    ]
    # 1か所あたりのずれが許容差±0.5mm に入る厚さの上限（丸み2mm、0.01mm ごと）
    tg = np.round(np.arange(0.5, 6.0001, 0.01), 2)
    sh = np.array([shift_per_bend(t, 2.0, c05) for t in tg])
    out["max_t_within_tol_per_bend_r2"] = float(tg[np.abs(sh) <= TOL].max())

    with open(RES / "a2475_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "parts.csv", rows)
    wcsv(RES / "by_t.csv", by_t)
    tf = np.round(np.arange(0.5, 6.0001, 0.1), 1)
    fine = []
    for t in tf:
        t = float(t)
        fine.append({"t": t, "ratio_r1": ratio(t, 1.0), "ratio_r2": ratio(t, 2.0), "ratio_r4": ratio(t, 4.0), "ratio_r_eq_t": ratio(t, t),
                     "shift_r1": shift_per_bend(t, 1.0, ratio(0.5, 1.0)), "shift_r2": shift_per_bend(t, 2.0, c05),
                     "shift_r4": shift_per_bend(t, 4.0, ratio(0.5, 4.0)), "shift_r_eq_t": shift_per_bend(t, t, ratio(0.5, 0.5))})
    wcsv(DATA / "ratio_shift_by_t.csv", fine)

    T = np.array([x["t"] for x in fine])
    # ---- 図1：割合 D÷t と厚さ ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(T, [x["ratio_r2"] for x in fine], color=BLUE, lw=2.2, label="丸み2mm（主な値）")
    ax.plot(T, [x["ratio_r1"] for x in fine], color=GREEN, lw=1.5, ls="--", label="丸み1mm")
    ax.plot(T, [x["ratio_r4"] for x in fine], color=GRAY, lw=1.5, ls="--", label="丸み4mm")
    ax.plot(T, [x["ratio_r_eq_t"] for x in fine], color=INK, lw=1.2, ls=":", label="丸み＝厚さ（割合は一定）")
    ax.axhline(c05, color=ORANGE, lw=1.2, ls="--")
    ax.text(5.9, c05 + 0.12, f"厚さ0.5mm で決めた割合 {c05:.4f}", color=ORANGE, ha="right", fontsize=9)
    ax.plot([T_BIG], [ratio(T_BIG, R0)], "o", color=BLUE)
    ax.annotate(f"厚さ6mm の本当の割合 {ratio(T_BIG, R0):.4f}", (T_BIG, ratio(T_BIG, R0)), textcoords="offset points",
                xytext=(-10, 26), ha="right", fontsize=9, color=BLUE)
    ax.set_xlim(0, 6.2); ax.set_ylim(0, 5)
    ax.set_xlabel("板の厚さ（mm）"); ax.set_ylabel("伸びの分÷厚さ（90度・1か所）")
    ax.set_title("伸びの分の割合は丸み÷厚さで変わる")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2475_ratio_by_t.png", SRC)

    # ---- 図2：1か所あたりのずれと厚さ ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(T, [x["shift_r2"] for x in fine], color=BLUE, lw=2.2, label="丸み2mm（主な値）")
    ax.plot(T, [x["shift_r1"] for x in fine], color=GREEN, lw=1.5, ls="--", label="丸み1mm")
    ax.plot(T, [x["shift_r4"] for x in fine], color=GRAY, lw=1.5, ls="--", label="丸み4mm")
    ax.plot(T, [x["shift_r_eq_t"] for x in fine], color=INK, lw=1.2, ls=":", label="丸み＝厚さ（ずれ0）")
    ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.5, lw=0, label="±0.5mm")
    s6 = shift_per_bend(T_BIG, R0, c05)
    ax.plot([T_BIG], [s6], "o", color=BLUE)
    ax.annotate(f"{s6:+.4f}mm", (T_BIG, s6), textcoords="offset points", xytext=(-8, -4), ha="right", fontsize=9, color=BLUE)
    ax.set_xlim(0, 6.2); ax.set_ylim(-11, 1.5)
    ax.set_xlabel("板の厚さ（mm）（割合は厚さ0.5mm・同じ丸みで決める）"); ax.set_ylabel("1か所あたりの仕上がりのずれ（mm）")
    ax.set_title("厚さ0.5mm の割合を厚い板に当てはめると、仕上がりは短くなる")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, "a2475_shift_by_t.png", SRC)

    # ---- 図3：部品の曲げの数とずれ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    xs = np.arange(len(rows))
    vals = [r["nominal_err"] for r in rows]
    ax.bar(xs, vals, color=BLUE, width=0.55)
    for i, r in enumerate(rows):
        ax.plot([i, i], [r["ratio_min"], r["ratio_max"]], color=INK, lw=1.2)
        ax.text(i + 0.3, r["nominal_err"], f"{r['nominal_err']:+.3f}mm", ha="left", va="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['bends']}か所" for r in rows]); ax.set_xlim(-0.5, 2.9)
    ax.set_ylim(-72, 3); ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("仕上がりの長さ−図面の合計（mm）")
    ax.set_title("厚さ6mm・丸み2mm の部品（棒：呼びの値、線：10,000個の最小〜最大）", fontsize=11.5)
    save(fig, "a2475_parts_bends.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
