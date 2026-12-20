"""2338 測りの誤差のばらつきを3gから8gにすると、違う等級に入る個は何倍になるのか？（大きさの選別）

企画129の共通の場（場の種2337）で、測りの誤差のばらつきだけを3g→8gにする（同じ e1 を使う）。
違う等級に入る個（表示の等級≠本当の等級）の数の比を、誤差に比例するとみた式（8÷3）と比べる。
誤差1・2・3・4・5・6・8・10・15g の曲線も数え、山の形をそのまま入れた式（数値の積分）とも並べる。
くり返しは記事の番号2338を種にした200回（iter_fields(2338, 200)）。
"""
import json
import time
from math import erf, exp, pi, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, field_check, field_match,
                    FIELD_EXPECTED, round_half_up, q_inv, N, MEAN_G, SD_G, EDGES_G,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2338
REPS = 200
ERRS = (1, 2, 3, 4, 5, 6, 8, 10, 15)
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def f_edge(b, mean=MEAN_G, sd=SD_G):
    return phi((b - mean) / sd) / sd


def formula_linear(err, sd=SD_G):
    """境の近くの山の高さが一様とみた式：10万×（4つの境の f(b) の合計）×誤差×√(2÷π)（誤差に比例）"""
    return N * sum(f_edge(b, sd=sd) for b in EDGES_G) * err * sqrt(2 / pi)


_ERF = np.vectorize(lambda t: erf(t))


def formula_shape(err, sd=SD_G):
    """山の形をそのまま入れた式：境ごとに、本当の重さが境の下で測った値が境以上になる見込みと、その逆の見込みを
    数値の積分（境の前後12×誤差の範囲を2,400等分した真ん中の点で足す）で足す。
    となりより遠い等級へ入る分は境ごとに数えるので重ねて数えるが、誤差15g でもわずか"""
    tot = 0.0
    for b in EDGES_G:
        h = 24 * err / 2400
        x = b - 12 * err + h * (np.arange(2400) + 0.5)
        dens = np.exp(-((x - MEAN_G) / sd) ** 2 / 2) / (sd * sqrt(2 * pi))
        p_up = 0.5 * (1 - _ERF((b - x) / (err * sqrt(2))))   # 測った値が境以上になる見込み
        tot += float(np.sum(dens * np.where(x < b, p_up, 1 - p_up)) * h)
    return N * tot


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def count_wrong(w, e, err):
    return int((grade_t(measure_t(w, e, err_sd=float(err))) != grade_true(w)).sum())


def main():
    t0 = time.time()
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が一致しない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    gt = grade_true(w)
    curve = []
    for err in ERRS:
        g = grade_t(measure_t(w, e1, err_sd=float(err)))
        n = int((g != gt).sum())
        curve.append({"err_g": float(err), "n_wrong": n, "pct_wrong": n / N * 100,
                      "n_jump_two_or_more": int((np.abs(g - gt) >= 2).sum()),
                      "formula_linear": formula_linear(err), "formula_shape": formula_shape(err),
                      "sim_over_linear": n / formula_linear(err), "ratio_to_3g": None})
    n3 = [c for c in curve if c["err_g"] == 3][0]["n_wrong"]
    for c in curve:
        c["ratio_to_3g"] = c["n_wrong"] / n3
    n8 = [c for c in curve if c["err_g"] == 8][0]["n_wrong"]
    main_ = {"n_wrong_3g": n3, "n_wrong_8g": n8, "ratio_8_over_3": n8 / n3, "formula_ratio_linear": 8 / 3,
             "formula_shape_3g": formula_shape(3), "formula_shape_8g": formula_shape(8),
             "formula_ratio_shape": formula_shape(8) / formula_shape(3),
             "formula_linear_3g": formula_linear(3), "formula_linear_8g": formula_linear(8)}

    # ---- くり返し200回（種2338）：1回ごとの比 ----
    rat, w3s, w8s = [], [], []
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b)
        x3, x8 = count_wrong(ww, c, 3), count_wrong(ww, c, 8)
        w3s.append(x3); w8s.append(x8); rat.append(x8 / x3)
    rat = np.array(rat)
    main_["reps"] = {"n": REPS, "seed": NO, "ratio": summ(rat), "wrong_3g": summ(w3s), "wrong_8g": summ(w8s),
                     "ratio_of_means": float(np.mean(w8s) / np.mean(w3s)),
                     "runs_ratio_below_8_3_pct": float((rat < 8 / 3).mean() * 100)}
    out["main"] = main_
    out["curve"] = curve
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：本当の重さのばらつきを変える ----
    rob = []
    for sd in (25.0, 35.0, 45.0):
        ww = true_weight(zd, z, sd=sd)
        x3, x8 = count_wrong(ww, e1, 3), count_wrong(ww, e1, 8)
        rob.append({"variant": f"本当のばらつき{sd:g}g", "true_sd_g": sd, "n_wrong_3g": x3, "n_wrong_8g": x8,
                    "ratio": x8 / x3, "formula_ratio_shape": formula_shape(8, sd=sd) / formula_shape(3, sd=sd)})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "curve.csv", curve)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "reps_ratio.csv", "w", encoding="utf-8") as f:
        f.write("rep,n_wrong_3g,n_wrong_8g,ratio\n")
        for i in range(REPS):
            f.write(f"{i + 1},{w3s[i]},{w8s[i]},{rat[i]:.6f}\n")

    # ---- 図1：3g と8g ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    v = [n3, n8]
    ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 250, f"{vv:,}個（{round_half_up(vv / N * 100, 3):.3f}%）", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["誤差のばらつき3g", "誤差のばらつき8g"])
    ax.set_ylim(0, n8 * 1.2)
    ax.set_ylabel("違う等級に入る個の数（10万個のうち）")
    ax.set_title(f"誤差を8÷3＝2.667倍にすると、違う個は{round_half_up(n8 / n3, 3):.3f}倍")
    save(fig, f"a{NO}_3g_vs_8g.png", SRC + "。共通の場、同じ e1 を使う")

    # ---- 図2：誤差の大きさと違う個 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax = axes[0]
    xs = np.array([c["err_g"] for c in curve])
    ax.plot(xs, [c["formula_linear"] for c in curve], "-", color=GRAY, lw=1.5, label="式：誤差に比例")
    ax.plot(xs, [c["n_wrong"] for c in curve], "o", color=BLUE, ms=6, label="数えた個数（共通の場）")
    for c in curve:
        if c["err_g"] in (3, 8, 15):
            ax.annotate(f"{c['n_wrong']:,}", (c["err_g"], c["n_wrong"]), textcoords="offset points", xytext=(-8, 9),
                        ha="right", fontsize=8.5)
    ax.set_xlim(0, 16); ax.set_ylim(0, None)
    ax.set_xlabel("測りの誤差のばらつき（g）"); ax.set_ylabel("違う等級に入る個の数（10万個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("ほぼ誤差に比例する", fontsize=12)
    ax = axes[1]
    ax.axhline(1, color=GRAY, lw=1.5, label="式：誤差に比例（＝1）")
    xx = np.linspace(0.5, 15, 60)
    ax.plot(xx, [formula_shape(e) / formula_linear(e) for e in xx], "--", color=ORANGE, lw=1.8,
            label="式：山の形をそのまま入れる")
    ax.plot(xs, [c["sim_over_linear"] for c in curve], "o", color=BLUE, ms=6, label="数えた個数（共通の場）")
    ax.set_xlim(0, 16); ax.set_ylim(0.975, 1.005)
    ax.set_xlabel("測りの誤差のばらつき（g）"); ax.set_ylabel("比例の式に対する倍率")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("誤差が大きいほど、比例の式より少し下に出る", fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_err_curve.png", SRC + "。共通の場、誤差の配列 e1 は同じで大きさだけを変える")

    # ---- 図3：1回ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(rat.min() * 100) / 100, rat.max() + 0.01, 0.01)
    ax.hist(rat, bins=bins, color=LIGHT, edgecolor="white")
    ax.axvline(8 / 3, color=GRAY, lw=2, label="式（比例）8÷3＝2.667")
    ax.axvline(main_["formula_ratio_shape"], color=ORANGE, lw=2.5, ls="--", zorder=3,
               label=f"式（山の形）{round_half_up(main_['formula_ratio_shape'], 3):.3f}")
    ax.axvline(rat.mean(), color=BLUE, lw=1.5, ls=":", zorder=4, label=f"200回の比の平均 {round_half_up(rat.mean(), 3):.3f}")
    ax.set_xlabel("8gの違う個 ÷ 3gの違う個（1回ごと）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("場を引き直すと、比は2.6〜2.7倍あたりで振れる")
    save(fig, f"a{NO}_reps_ratio.png", SRC + f"。場の引き直し200回（種{NO}）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
