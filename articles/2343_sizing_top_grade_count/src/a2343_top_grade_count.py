"""2343 いちばん上の等級（320g以上）の数を測った重さで数えると、本当の数よりどれだけ多く出るのか？（大きさの選別）

企画129の共通の場（場の種2337）。表示の等級5（表示≧320.0g）の数 − 本当の等級5（本当の重さ≧320g）の数を数える。
主な値はくり返し200回（種2343）の1回ごとの差の平均。共通の場1回だけの値も並べる。
確かめ：誤差8g、境を330g・340g、本当のばらつきを25g・45g（どれも同じ200回の乱数に当てる）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, field_check, field_match,
                    q_inv, round_half_up, FIELD_EXPECTED, MEAN_G, SD_G, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2343
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画129の共通の場（場の種2337）"
REPS = 200
# (名前, 誤差g, 境g, 本当のばらつきg)
VARIANTS = [("主な比べ（誤差3g・境320g・ばらつき35g）", 3.0, 320, 35.0),
            ("誤差8g", 8.0, 320, 35.0),
            ("境330g", 3.0, 330, 35.0),
            ("境340g", 3.0, 340, 35.0),
            ("本当のばらつき25g", 3.0, 320, 25.0),
            ("本当のばらつき45g", 3.0, 320, 45.0)]


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def formula(err, edge, sd, mu=MEAN_G):
    """本当の数・測った数の見込み（境より上の割合×10万）と、その差"""
    t = N * (1 - Phi((edge - mu) / sd))
    m = N * (1 - Phi((edge - mu) / math.sqrt(sd * sd + err * err)))
    return t, m, m - t


def count_top(w, e, err, edge):
    """本当の数・表示の数・下から入る個・上から出る個"""
    top_t = w >= edge
    top_m = measure_t(w, e, err_sd=err) >= edge * 10
    return int(top_t.sum()), int(top_m.sum()), int((top_m & ~top_t).sum()), int((~top_m & top_t).sum())


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # 共通の場1回
    zd, z, e1, e2 = make_field()
    field_rows = []
    for name, err, edge, sd in VARIANTS:
        w = true_weight(zd, z, sd=sd)
        nt, nm, nin, nout = count_top(w, e1, err, edge)
        ft, fm, fd = formula(err, edge, sd)
        field_rows.append({"variant": name, "err_sd_g": err, "edge_g": edge, "sd_true_g": sd, "true_n": nt, "meas_n": nm,
                           "diff": nm - nt, "in_from_lower": nin, "out_to_lower": nout,
                           "formula_true_n": ft, "formula_meas_n": fm, "formula_diff": fd})
    print("field", round(time.time() - t0, 1))

    # くり返し200回（種2343）
    per = {v[0]: {"true": [], "meas": [], "diff": [], "in": [], "out": []} for v in VARIANTS}
    for a, b, c, d in iter_fields(NO, REPS):
        for name, err, edge, sd in VARIANTS:
            w = true_weight(a, b, sd=sd)
            nt, nm, nin, nout = count_top(w, c, err, edge)
            p = per[name]
            p["true"].append(nt); p["meas"].append(nm); p["diff"].append(nm - nt); p["in"].append(nin); p["out"].append(nout)
    print("reps", round(time.time() - t0, 1))

    rep_rows = []
    for name, err, edge, sd in VARIANTS:
        p = per[name]
        diff = np.array(p["diff"], float); tr = np.array(p["true"], float)
        ft, fm, fd = formula(err, edge, sd)
        s = summ(diff)
        rep_rows.append({"variant": name, "err_sd_g": err, "edge_g": edge, "sd_true_g": sd,
                         "diff_mean": s["mean"], "diff_q10": s["q10"], "diff_q90": s["q90"], "diff_min": s["min"], "diff_max": s["max"],
                         "pct_runs_diff_pos": float(100 * np.mean(diff > 0)), "pct_runs_diff_neg": float(100 * np.mean(diff < 0)),
                         "diff_pct_of_true_mean": float(np.mean(diff / tr * 100)),
                         "diff_mean_pct_of_formula_true": float(s["mean"] / ft * 100),
                         "true_mean": float(tr.mean()), "meas_mean": float(np.mean(p["meas"])),
                         "in_mean": float(np.mean(p["in"])), "out_mean": float(np.mean(p["out"])),
                         "formula_true_n": ft, "formula_meas_n": fm, "formula_diff": fd})
    out["main"] = {"reps": REPS, "seed": NO, "main": rep_rows[0], "err8": rep_rows[1], "field_3g": field_rows[0], "field_8g": field_rows[1]}
    out["variants_reps"] = rep_rows
    out["variants_field"] = field_rows

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants_reps.csv", rep_rows)
    wcsv(RES / "variants_field.csv", field_rows)
    m0, m8 = per[VARIANTS[0][0]], per[VARIANTS[1][0]]
    wcsv(DATA / "reps_top.csv", [{"rep": i + 1, "true_n": m0["true"][i], "meas_n_3g": m0["meas"][i], "diff_3g": m0["diff"][i],
                                  "in_3g": m0["in"][i], "out_3g": m0["out"][i], "meas_n_8g": m8["meas"][i], "diff_8g": m8["diff"][i]}
                                 for i in range(REPS)])

    # ---- 図1：1回ごとの差（誤差3g） ----
    d3 = np.array(m0["diff"]); r0 = rep_rows[0]; f0 = field_rows[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(d3, bins=np.arange(-40, 121, 5), color=BLUE, alpha=0.85)
    ax.axvline(0, color=GRAY, lw=1)
    ax.axvline(r0["diff_mean"], color=INK, lw=1.3, label=f"200回の平均 +{round_half_up(r0['diff_mean'], 2):.2f}個")
    ax.axvline(r0["formula_diff"], color=ORANGE, lw=1.3, ls=":", label=f"式 +{round_half_up(r0['formula_diff'], 3):.3f}個")
    ax.axvline(f0["diff"], color=GREEN, lw=1.3, ls="--", label=f"共通の場 +{f0['diff']}個")
    ax.set_xlabel("等級5の数：表示で数えた数 − 本当の数（個）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("誤差3g：1回では振れに埋もれるが、平均すると多く出る")
    save(fig, f"a{NO}_diff_hist_3g.png", SRC + f"。くり返し200回（種{NO}）、誤差3g、境320g")

    # ---- 図2：下から入る個と、上から出る個 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["誤差3g", "誤差8g"]
    vin = [rep_rows[0]["in_mean"], rep_rows[1]["in_mean"]]; vout = [rep_rows[0]["out_mean"], rep_rows[1]["out_mean"]]
    x = np.arange(2)
    ax.bar(x - 0.18, vin, width=0.34, color=ORANGE, label="本当は320g未満なのに等級5に入る個")
    ax.bar(x + 0.18, vout, width=0.34, color=BLUE, label="本当は320g以上なのに等級5から出る個")
    for xi, a_, b_ in zip(x, vin, vout):
        ax.text(xi - 0.18, a_ + 15, f"{round_half_up(a_, 2):.2f}", ha="center", fontsize=9)
        ax.text(xi + 0.18, b_ + 15, f"{round_half_up(b_, 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(0, max(vin) * 1.25)
    ax.set_ylabel("個の数（200回の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("山のすそでは、下から入る個が上から出る個より多い")
    save(fig, f"a{NO}_in_out.png", SRC + f"。くり返し200回（種{NO}）、境320g")

    # ---- 図3：置き方ごとの差 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(rep_rows))
    mv = [r["diff_mean"] for r in rep_rows]
    lo = [r["diff_mean"] - r["diff_q10"] for r in rep_rows]; hi = [r["diff_q90"] - r["diff_mean"] for r in rep_rows]
    ax.bar(x, mv, color=[BLUE] + [LIGHT] * (len(rep_rows) - 1), width=0.6, label="200回の平均（線は10%点〜90%点）")
    ax.errorbar(x, mv, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1)
    ax.plot(x, [r["formula_diff"] for r in rep_rows], "o", color=ORANGE, ms=6, label="式")
    for xi, vv in zip(x, mv):
        ax.text(xi + 0.08, vv + 4, f"+{round_half_up(vv, 2):.2f}", ha="left", fontsize=8.5)
    names = ["誤差3g\n境320g\nばらつき35g", "誤差8g", "境330g", "境340g", "本当の\nばらつき25g", "本当の\nばらつき45g"]
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylabel("表示で数えた数 − 本当の数（個）"); ax.set_ylim(min(0, min(r["diff_q10"] for r in rep_rows)) - 10, None)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("置き方を変えても、等級5の数は多く出る（いちばん左が主な比べ）")
    save(fig, f"a{NO}_variants.png", SRC + f"。くり返し200回（種{NO}）。左から2本目以後は主な比べから1つだけ変えた", y=-0.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
