"""2337 測りの誤差のばらつきが3gのとき、本当の等級と違う等級に入る個は、10万個のうち何個なのか？（大きさの選別）

企画129の共通の場（場の種2337）のまま（誤差3g・癖0）。表示の等級と本当の等級が違う個を数え、
境の近くの山の高さが一様とみたときの式（10万×4つの境の f(b) の合計×誤差×√(2÷π)）と比べる。
くり返しは記事の番号2337を種にした200回（iter_fields(2337, 200)。1回目は共通の場と同じ値になる。作りどおり）。
"""
import json
import time
from math import erf, exp, pi, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, field_check, field_match,
                    FIELD_EXPECTED, round_half_up, q_inv, N, MEAN_G, SD_G, ERR_SD, EDGES_G, GRADE_NAMES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2337
REPS = 200
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def r3(x):
    return round_half_up(x, 3)


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def f_edge(b, mean=MEAN_G, sd=SD_G):
    """境 b の近くの山の高さ（1gあたりの個数の割合）"""
    return phi((b - mean) / sd) / sd


def formula_wrong(err, sd=SD_G):
    """違う等級に入る個の式：10万×（4つの境の f(b) の合計）×誤差×√(2÷π)"""
    return N * sum(f_edge(b, sd=sd) for b in EDGES_G) * err * sqrt(2 / pi)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def count_wrong(w, e, err=ERR_SD):
    return int((grade_t(measure_t(w, e, err_sd=err)) != grade_true(w)).sum())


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
    g1 = grade_t(measure_t(w, e1))
    wrong = g1 != gt
    n_true = np.bincount(gt, minlength=5)
    out_by_true = [int(((gt == k) & wrong).sum()) for k in range(5)]
    n_meas = np.bincount(g1, minlength=5)
    in_by_meas = [int(((g1 == k) & wrong).sum()) for k in range(5)]
    fsum = sum(f_edge(b) for b in EDGES_G)
    main_ = {
        "n_wrong": int(wrong.sum()), "pct_wrong": float(wrong.mean() * 100),
        "formula_wrong": formula_wrong(ERR_SD), "formula_f_by_edge": [f_edge(b) for b in EDGES_G], "formula_f_sum": fsum,
        "sim_over_formula": float(wrong.sum() / formula_wrong(ERR_SD)),
        "n_true_by_grade": n_true.tolist(), "wrong_out_by_true_grade": out_by_true,
        "wrong_out_pct_by_true_grade": [float(a / b * 100) for a, b in zip(out_by_true, n_true)],
        "n_meas_by_grade": n_meas.tolist(), "wrong_in_by_meas_grade": in_by_meas,
        "n_jump_two_or_more": int((np.abs(g1 - gt) >= 2).sum()),
    }

    # ---- くり返し200回（種2337） ----
    reps, reps_pct = [], []
    first_equal = None
    for i, (a, b, c, d) in enumerate(iter_fields(NO, REPS)):
        ww = true_weight(a, b)
        n = count_wrong(ww, c)
        if i == 0:
            first_equal = bool(np.array_equal(b, z) and np.array_equal(c, e1)) and n == main_["n_wrong"]
        reps.append(n)
    reps = np.array(reps)
    main_["reps"] = {"n": REPS, "seed": NO, "wrong": summ(reps), "rep1_equals_field": first_equal,
                     "mean_over_formula": float(reps.mean() / formula_wrong(ERR_SD))}
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：本当の重さのばらつき、誤差の大きさ ----
    rob = []
    for sd in (25.0, 35.0, 45.0):
        ww = true_weight(zd, z, sd=sd)
        n = count_wrong(ww, e1)
        fm = formula_wrong(ERR_SD, sd=sd)
        rob.append({"variant": f"本当のばらつき{sd:g}g（誤差3g）", "true_sd_g": sd, "err_g": ERR_SD, "n_wrong": n,
                    "pct_wrong": n / N * 100, "formula": fm, "sim_over_formula": n / fm})
    for err in (1, 2, 4, 5, 6, 8, 10):
        n = count_wrong(w, e1, float(err))
        fm = formula_wrong(float(err))
        rob.append({"variant": f"誤差{err}g（ばらつき35g）", "true_sd_g": SD_G, "err_g": float(err), "n_wrong": n,
                    "pct_wrong": n / N * 100, "formula": fm, "sim_over_formula": n / fm})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_true_grade.csv", [{"grade": k + 1, "n_true": int(n_true[k]), "wrong_out": out_by_true[k],
                                      "wrong_out_pct": out_by_true[k] / n_true[k] * 100,
                                      "n_meas": int(n_meas[k]), "wrong_in": in_by_meas[k]} for k in range(5)])
    with open(DATA / "reps_wrong.csv", "w", encoding="utf-8") as f:
        f.write("rep,n_wrong\n")
        for i, n in enumerate(reps):
            f.write(f"{i + 1},{n}\n")
    # ---- 図1：本当の等級ごとに、違う等級へ出た個 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(5)
    ax.bar(x, out_by_true, color=BLUE, width=0.6)
    for xi, v, p in zip(x, out_by_true, main_["wrong_out_pct_by_true_grade"]):
        ax.text(xi, v + 40, f"{v:,}個\n（{round_half_up(p, 2):.2f}%）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([g.replace("（", "\n（") for g in GRADE_NAMES], fontsize=8.5)
    ax.set_ylim(0, max(out_by_true) * 1.25)
    ax.set_ylabel("違う等級へ出た個の数")
    ax.set_xlabel("本当の等級（括弧の中はその等級の本当の個数に対する割合）", fontsize=9)
    ax.set_title(f"誤差3gで違う等級に入る個は10万個のうち{main_['n_wrong']:,}個")
    save(fig, f"a{NO}_by_true_grade.png", SRC + "。共通の場（誤差3g・癖0）")

    # ---- 図2：くり返し200回と式 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(reps.min() / 25) * 25, reps.max() + 50, 25)
    ax.hist(reps, bins=bins, color=LIGHT, edgecolor="white")
    ax.axvline(formula_wrong(ERR_SD), color=ORANGE, lw=2, label=f"式 {round_half_up(formula_wrong(ERR_SD), 1):,.1f}個")
    ax.axvline(reps.mean(), color=BLUE, lw=2, ls="--", label=f"200回の平均 {round_half_up(reps.mean(), 1):,.1f}個")
    ax.axvline(main_["n_wrong"], color=INK, lw=1.2, ls=":", label=f"共通の場 {main_['n_wrong']:,}個")
    ax.set_xlabel("違う等級に入る個の数（10万個のうち）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("場を引き直しても、式の値のまわりに集まる")
    save(fig, f"a{NO}_reps_vs_formula.png", SRC + f"。場の引き直し200回（種{NO}）")

    # ---- 図3：本当の重さのばらつきを変える ----
    sds = [r for r in rob if r["err_g"] == ERR_SD]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(sds))
    ax.bar(x - 0.18, [r["n_wrong"] for r in sds], width=0.36, color=BLUE, label="数えた個数（同じ z・e1）")
    ax.bar(x + 0.18, [r["formula"] for r in sds], width=0.36, color=ORANGE, label="式の値")
    for xi, r in zip(x, sds):
        ax.text(xi - 0.18, r["n_wrong"] + 60, f"{r['n_wrong']:,}", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, r["formula"] + 60, f"{round_half_up(r['formula'], 1):,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"本当のばらつき{r['true_sd_g']:g}g" for r in sds])
    ax.set_ylim(0, max(max(r["n_wrong"], r["formula"]) for r in sds) * 1.3)
    ax.set_ylabel("違う等級に入る個の数（10万個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("本当のばらつきを変えても、式とよく合う（誤差3g）")
    save(fig, f"a{NO}_true_sd_check.png", SRC + "。平均250g・境は200・240・280・320g のまま")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
