"""2347 測った重さの分布から本当の重さのばらつきを見込むと、誤差8gのとき、35gを何g大きく見るのか？（大きさの選別）

企画129の共通の場（場の種2337）。測りの誤差を8g にし（同じ e1）、表示（g＝m_t÷10）の標準偏差（n−1で割る）と
本当の重さの標準偏差を比べる。式 √(35²＋8²)−35 と比べ、誤差のばらつきを引いて戻す見込みも数える。
見込んだばらつきで等級1・等級5の割合を見込むと、どれだけ多く見込むかも数える。
くり返しは種2347 の1本の乱数から200回（iter_fields(2347, 200)）。
"""
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true,
                    field_check, field_match, FIELD_EXPECTED, q_inv, MEAN_G, SD_G, N, EDGES_G,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2347
REPS = 200
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場（場の種2337）"
ERRS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def share_from(mean, sd):
    """平均と標準偏差から、左右対称の山の形と見て見込む等級ごとの割合（%）"""
    cdf = [Phi((b - mean) / sd) for b in EDGES_G]
    p = [cdf[0]] + [cdf[i] - cdf[i - 1] for i in range(1, 4)] + [1 - cdf[3]]
    return [100 * v for v in p]


def sd_g(m_t):
    return float((m_t / 10).std(ddof=1))


def main():
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    sd_true = float(w.std(ddof=1)); mean_true = float(w.mean())
    m8 = measure_t(w, e1, err_sd=8.0); m8b = measure_t(w, e2, err_sd=8.0)
    m3 = measure_t(w, e1)
    sd8 = sd_g(m8); sd3 = sd_g(m3)
    mean8 = float((m8 / 10).mean())
    # 誤差のばらつきを2回測りの差から見込む：差の分散÷2
    err_est8 = float(math.sqrt(((m8 - m8b) / 10).var(ddof=1) / 2))
    corr_known = math.sqrt(sd8 ** 2 - 64)
    corr_est = math.sqrt(sd8 ** 2 - err_est8 ** 2)
    n_true = np.bincount(grade_true(w), minlength=5)
    shares = {"true_count_pct": (100 * n_true / N).tolist(),
              "from_true_sd": share_from(mean_true, sd_true),
              "from_meas8_sd": share_from(mean8, sd8),
              "from_corrected_sd": share_from(mean8, corr_known),
              "from_placed_35": share_from(MEAN_G, SD_G),
              "from_formula_meas8": share_from(MEAN_G, math.sqrt(SD_G ** 2 + 64))}
    out["main"] = {"sd_true_g": sd_true, "mean_true_g": mean_true,
                   "sd_meas8_g": sd8, "mean_meas8_g": mean8, "over_8g": sd8 - sd_true,
                   "formula_over_8g": math.sqrt(SD_G ** 2 + 64) - SD_G,
                   "ratio_8g": sd8 / sd_true, "formula_ratio_8g": math.sqrt(SD_G ** 2 + 64) / SD_G,
                   "sd_meas3_g": sd3, "over_3g": sd3 - sd_true, "formula_over_3g": math.sqrt(SD_G ** 2 + 9) - SD_G,
                   "corrected_known_err8_g": corr_known, "corrected_known_minus_true": corr_known - sd_true,
                   "err_est_from_two_g": err_est8, "corrected_est_g": corr_est, "corrected_est_minus_true": corr_est - sd_true,
                   "share_pct": shares,
                   "share_diff_meas8_minus_true_sd_pt": [a - b for a, b in zip(shares["from_meas8_sd"], shares["from_true_sd"])],
                   "share_diff_formula_pt": [a - b for a, b in zip(shares["from_formula_meas8"], shares["from_placed_35"])]}

    # ---- 誤差ごと（共通の場の e1） ----
    rows = []
    for err in ERRS:
        s = sd_g(measure_t(w, e1, err_sd=float(err)))
        f = math.sqrt(SD_G ** 2 + err ** 2) - SD_G
        rows.append({"err_sd_g": err, "sd_meas_g": s, "over_g": s - sd_true, "formula_over_g": f,
                     "over_minus_formula": s - sd_true - f})
    out["by_err"] = rows

    # ---- くり返し200回（種2347） ----
    rr = {"over_8g": [], "over_3g": [], "corrected_known_minus_true": [], "corrected_est_minus_true": [], "err_est_g": []}
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b); st = float(ww.std(ddof=1))
        x8 = measure_t(ww, c, err_sd=8.0); y8 = measure_t(ww, d, err_sd=8.0)
        s8 = sd_g(x8); ee = math.sqrt(((x8 - y8) / 10).var(ddof=1) / 2)
        rr["over_8g"].append(s8 - st); rr["over_3g"].append(sd_g(measure_t(ww, c)) - st)
        rr["corrected_known_minus_true"].append(math.sqrt(s8 ** 2 - 64) - st)
        rr["corrected_est_minus_true"].append(math.sqrt(s8 ** 2 - ee ** 2) - st)
        rr["err_est_g"].append(ee)
    out["reps"] = {"seed": NO, "reps": REPS, **{k: summ(v) for k, v in rr.items()},
                   "over_8g_positive_runs": int(np.sum(np.array(rr["over_8g"]) > 0))}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_err.csv", rows)
    wcsv(RES / "grade_share.csv", [{"grade": k + 1, **{kk: vv[k] for kk, vv in shares.items()}} for k in range(5)])
    with open(DATA / "reps_over.csv", "w", encoding="utf-8") as f:
        ks = list(rr.keys()); f.write("rep," + ",".join(ks) + "\n")
        for r in range(REPS):
            f.write(f"{r + 1}," + ",".join(f"{rr[k][r]:.6f}" for k in ks) + "\n")

    # ---- 図1：誤差ごとの、ばらつきを大きく見る分 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ex = [r["err_sd_g"] for r in rows]
    ax.plot(ex, [r["over_g"] for r in rows], "o", color=BLUE, ms=6, label="数えた値（共通の場）", zorder=3)
    xs = np.linspace(0, 15, 151)
    ax.plot(xs, np.sqrt(SD_G ** 2 + xs ** 2) - SD_G, color=ORANGE, lw=1.4, label="式 √(35²＋誤差²)−35")
    for r in rows:
        if r["err_sd_g"] in (3, 8, 15):
            ax.annotate(f"{r['over_g']:.3f}g", (r["err_sd_g"], r["over_g"]), xytext=(-12, 9), textcoords="offset points", fontsize=9, ha="right")
    ax.set_xlabel("測りの誤差のばらつき（g）"); ax.set_ylabel("表示の標準偏差−本当の標準偏差（g）")
    ax.set_xticks(ex); ax.set_ylim(0, 3.6)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title("誤差8gで、35gのばらつきを約0.9g大きく見る", fontsize=12)
    save(fig, f"a{NO}_over_by_err.png", SRC + "。同じ乱数 e1 で誤差だけ変えた")

    # ---- 図2：くり返し200回の、大きく見る分（誤差8g） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    v = np.array(rr["over_8g"])
    bins = np.arange(0.80, 1.0001, 0.01)
    ax.hist(v, bins=bins, color=BLUE, edgecolor="white")
    fo = math.sqrt(SD_G ** 2 + 64) - SD_G
    ax.axvline(fo, color=ORANGE, lw=1.2, ls="--")
    hmax = np.histogram(v, bins=bins)[0].max()
    ax.text(fo - 0.002, hmax * 1.05, f"式 {fo:.3f}g", color=ORANGE, fontsize=9, ha="right")
    ax.axvline(out["main"]["over_8g"], color=INK, lw=1, ls=":")
    ax.text(out["main"]["over_8g"] + 0.002, hmax * 0.9, f"共通の場 {out['main']['over_8g']:.3f}g", fontsize=9)
    ax.set_ylim(0, hmax * 1.18)
    ax.set_xlabel("表示の標準偏差−本当の標準偏差（g、誤差8g）"); ax.set_ylabel("回数（200回のうち）")
    ax.set_title(f"200回の平均 {v.mean():.3f}g：どの回も大きく見た", fontsize=12)
    save(fig, f"a{NO}_reps_over.png", f"出典：作成者が置いた架空のデータ（記事{NO}）。くり返し200回（種{NO}）")

    # ---- 図3：見込んだばらつきで見込む等級の割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    labs = ["本当の数", "本当の\n標準偏差で\n見込む", "表示（誤差8g）\nの標準偏差で\n見込む", "8²を引いて\n戻した値で\n見込む"]
    keys = ["true_count_pct", "from_true_sd", "from_meas8_sd", "from_corrected_sd"]
    cols = [GRAY, LIGHT, ORANGE, BLUE]
    for ax, k, tt in [(axes[0], 0, "等級1（200g未満）"), (axes[1], 4, "等級5（320g以上）")]:
        vals = [shares[kk][k] for kk in keys]
        ax.bar(range(4), vals, color=cols, width=0.6)
        for i, vv in enumerate(vals):
            ax.text(i, vv * 1.01 + 0.02, f"{vv:.3f}%", ha="center", fontsize=8.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.18); ax.set_title(tt, fontsize=11.5)
        ax.set_ylabel("割合（%）", fontsize=9.5)
    fig.suptitle("ばらつきを大きく見ると、両はしの等級の割合を多く見込む", y=1.02)
    save(fig, f"a{NO}_grade_share.png", SRC + "。見込みは平均と標準偏差から左右対称の山の形と見て出した", y=-0.04)


if __name__ == "__main__":
    main()
