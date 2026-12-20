"""2473 45度・90度・135度の曲げで、1か所あたりの伸びの分は角度に比例するのか？（曲げの伸び）

企画140の共通の場（場の種2469）の言葉と式を使う。厚さ2mm・丸み2mm で、曲げの角度30〜150度。
数える量：伸びの分 D（＝2×tan(角度/2)×(r＋t)−弧の長さ）と1度あたりの D、
90度の D を角度に比例させた見込み（D90×角度÷90）との差。弧の長さも並べる。
新しく数えること：比例させた見込みで切った1か所の部品（P01 の形、外の寸法50＋50mm）の仕上がりのずれを、
共通の場の P01 の乱数（厚さ±3%・位置±0.2mm）で10,000個数える。
確かめ：丸み1・6mm（厚さ2mm）、厚さ0.5・6mm（丸み2mm）、角度を内の角で数える読み違い。
場面の種2473は使わない（場の乱数をそのまま使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, bend_ded, arc_len, setback, k_true, cut_length, finished, field_check, q_inv,
                    FIELD_EXPECTED, TOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2473
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品、式どおりの値"
T0, R0 = 2.0, 2.0
ANGS = [30, 45, 60, 90, 120, 135, 150]


def per_angle(a, r=R0, t=T0):
    d = float(bend_ded(a, r, t)); d90 = float(bend_ded(90.0, r, t))
    prop = d90 * a / 90
    return {"angle": a, "r": r, "t": t, "setback": float(setback(a, r, t)), "arc": float(arc_len(a, r, t)),
            "arc_per_deg": float(arc_len(a, r, t)) / a, "ded": d, "ded_per_deg": d / a,
            "prop_from90": prop, "prop_minus_true": prop - d,
            "formula_prop_minus_true": 2 * (r + t) * (a / 90 - float(np.tan(np.deg2rad(a) / 2))), "ded_ratio_to90": d / d90, "angle_ratio_to90": a / 90}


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


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p1 = parts[0]

    # ---- 主な値：厚さ2mm・丸み2mm、角度ごと ----
    main_rows = [per_angle(a) for a in ANGS]
    out["main"] = {"t": T0, "r": R0, "k": float(k_true(R0, T0)), "by_angle": main_rows}

    # ---- 新しく数える：比例させた見込みで切った1か所の部品（P01 の形・P01 の乱数） ----
    sim = []
    for a in (45, 90, 135):
        p = dict(p1); p["ang"] = [float(a)]
        d_prop = float(bend_ded(90.0, R0, T0)) * a / 90
        L = cut_length(p, "ded", ded=d_prop)
        tot_prop = finished(p, zt[0], zp[0], L=L).sum(1) - 100.0
        tot_true = finished(p, zt[0], zp[0]).sum(1) - 100.0
        sim.append({"angle": a, "cut_prop": L, "cut_true": cut_length(p, "true"),
                    "nominal_err": L - cut_length(p, "true"), "prop": spread(tot_prop), "true": spread(tot_true)})
    out["single_bend_part"] = sim

    # ---- 確かめ：丸み・厚さを変える ----
    rob = []
    for r, t, lab in [(2.0, 2.0, "既定（厚さ2・丸み2）"), (1.0, 2.0, "丸み1mm（厚さ2）"), (6.0, 2.0, "丸み6mm（厚さ2）"),
                      (2.0, 0.5, "厚さ0.5mm（丸み2）"), (2.0, 6.0, "厚さ6mm（丸み2）")]:
        a45, a90, a135 = per_angle(45, r, t), per_angle(90, r, t), per_angle(135, r, t)
        rob.append({"variant": lab, "r": r, "t": t, "ded45": a45["ded"], "ded90": a90["ded"], "ded135": a135["ded"],
                    "per_deg45": a45["ded_per_deg"], "per_deg90": a90["ded_per_deg"], "per_deg135": a135["ded_per_deg"],
                    "prop_minus_true45": a45["prop_minus_true"], "prop_minus_true135": a135["prop_minus_true"],
                    "ratio135_over45": a135["ded"] / a45["ded"]})
    out["robust"] = rob

    # ---- 確かめ：内の角で数える読み違い ----
    mis = []
    for drawn_inner in (135, 90, 45):
        true_bend = 180 - drawn_inner          # 図面の内の角 → 本当の曲げの角度
        read_bend = drawn_inner                # 内の角を曲げの角度と読む
        d_true = float(bend_ded(true_bend, R0, T0)); d_read = float(bend_ded(read_bend, R0, T0))
        mis.append({"inner_angle_on_drawing": drawn_inner, "true_bend": true_bend, "read_bend": read_bend,
                    "ded_true": d_true, "ded_read": d_read, "finished_err": d_true - d_read})
    out["misread_inner_angle"] = mis

    # ---- 図のもと：1度ごと ----
    sweep = []
    for a in range(5, 176, 5):
        row = {"angle": a}
        for r, t, key in [(2.0, 2.0, "r2t2"), (1.0, 2.0, "r1t2"), (6.0, 2.0, "r6t2"), (2.0, 0.5, "r2t05"), (2.0, 6.0, "r2t6")]:
            pa = per_angle(a, r, t)
            row[f"ded_{key}"] = pa["ded"]; row[f"prop_minus_true_{key}"] = pa["prop_minus_true"]
        row["arc_r2t2"] = float(arc_len(a, R0, T0)); row["prop_r2t2"] = per_angle(a)["prop_from90"]
        sweep.append(row)

    with open(RES / "a2473_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_angle.csv", main_rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "misread_inner_angle.csv", mis)
    wcsv(DATA / "ded_by_angle_5deg.csv", sweep)
    simrows = [{"angle": s["angle"], "nominal_err": s["nominal_err"], "prop_mean": s["prop"]["mean"],
                "prop_q00135": s["prop"]["q00135"], "prop_q99865": s["prop"]["q99865"],
                "prop_min": s["prop"]["min"], "prop_max": s["prop"]["max"], "prop_out_tol_pct": s["prop"]["out_tol_pct"],
                "true_q00135": s["true"]["q00135"], "true_q99865": s["true"]["q99865"]} for s in sim]
    wcsv(DATA / "single_bend_part.csv", simrows)

    # ---- 図1：伸びの分と弧の長さ、比例させた見込み ----
    A = np.array([s["angle"] for s in sweep], float)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(A, [s["ded_r2t2"] for s in sweep], color=BLUE, lw=2, label="伸びの分 D（本当）")
    ax.plot(A, [s["prop_r2t2"] for s in sweep], color=ORANGE, lw=2, ls="--", label="90度の D を角度に比例させた見込み")
    ax.plot(A, [s["arc_r2t2"] for s in sweep], color=GRAY, lw=1.6, label="弧の長さ（角度に比例）")
    for r in main_rows:
        if r["angle"] in (45, 90, 135):
            ax.plot(r["angle"], r["ded"], "o", color=BLUE)
            ax.annotate(f"{r['ded']:.4f}", (r["angle"], r["ded"]), textcoords="offset points", xytext=(-38, 6), fontsize=9, color=BLUE)
            if r["angle"] != 90:
                ax.plot(r["angle"], r["prop_from90"], "s", color=ORANGE)
                ax.annotate(f"{r['prop_from90']:.4f}", (r["angle"], r["prop_from90"]), textcoords="offset points",
                            xytext=(6, -14), fontsize=9, color=ORANGE)
    ax.set_xlim(0, 180); ax.set_ylim(0, 30); ax.set_xticks(range(0, 181, 15))
    ax.set_xlabel("曲げの角度（度、平らから何度曲げるか）"); ax.set_ylabel("1か所あたりの長さ（mm）")
    ax.set_title("厚さ2mm・丸み2mm：伸びの分は角度に比例しない")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    save(fig, "a2473_ded_vs_angle.png", SRC)

    # ---- 図2：1度あたりの伸びの分（棒） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(main_rows))
    v = [r["ded_per_deg"] for r in main_rows]
    va = [r["arc_per_deg"] for r in main_rows]
    ax.bar(xs - 0.2, v, width=0.38, color=BLUE, label="伸びの分÷角度")
    ax.bar(xs + 0.2, va, width=0.38, color=GRAY, label="弧の長さ÷角度")
    for i, vv in enumerate(v):
        ax.text(i - 0.2, vv + 0.003, f"{vv:.4f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['angle']}度" for r in main_rows])
    ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel("1度あたり（mm）")
    ax.set_title("1度あたりの伸びの分は角度が大きいほど増える（弧の長さは一定）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2473_per_degree.png", SRC)

    # ---- 図3：比例させた見込み−本当（丸み・厚さを変える） ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, lab, c, ls in [("r2t2", "厚さ2・丸み2（既定）", BLUE, "-"), ("r1t2", "厚さ2・丸み1", GREEN, "--"),
                            ("r6t2", "厚さ2・丸み6", ORANGE, "-"), ("r2t05", "厚さ0.5・丸み2", GRAY, ":"),
                            ("r2t6", "厚さ6・丸み2（厚さ2・丸み6と重なる）", INK, ":")]:
        ax.plot(A, [s[f"prop_minus_true_{key}"] for s in sweep], color=c, ls=ls, lw=3.2 if key == "r6t2" else 1.8, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.5, lw=0, label="±0.5mm（仕上がりの許容差）")
    ax.set_xlim(0, 180); ax.set_ylim(-30, 5); ax.set_xticks(range(0, 181, 15))
    ax.set_xlabel("曲げの角度（度）"); ax.set_ylabel("比例させた見込み−本当の伸びの分（mm）")
    ax.set_title("90度から比例させると、90度より大きい角度で少なく見込む")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    save(fig, "a2473_prop_error_variants.png", SRC)

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
