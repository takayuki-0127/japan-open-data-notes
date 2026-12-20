"""2346 上の等級の境を5g上げて違う個が入らないようにすると、上の等級の個は何個減るのか？（大きさの選別）

企画129の共通の場（場の種2337）。等級5の表示の境だけを320g→325g に上げる（edges_t=(2000,2400,2800,3250)）。
本当の等級は320g のまま。表示の等級5の数の減り、等級5に入る本当は320g 未満の個（入る違う個）、
本当は320g 以上なのに等級5から外れる個を数え、式の値と比べる。
くり返しは種2346 の1本の乱数から200回（iter_fields(2346, 200)）。
"""
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t,
                    field_check, field_match, FIELD_EXPECTED, q_inv, MEAN_G, SD_G, N,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2346
REPS = 200
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場（場の種2337）"
TOP = 320.0
EDGES = (320, 321, 322, 323, 324, 325, 326, 328, 330)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def f_true(x, mu=MEAN_G, sd=SD_G):
    return math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def formulas(edge, err):
    """式の値（置いた250g・35g・誤差から）：
    入る違う個 ＝ 10万×∫_0^∞ f(320−u)×（誤差が edge−320＋u 以上の割合）du
    外れる本当の等級5 ＝ 10万×∫_0^∞ f(320＋u)×（誤差が edge−320−u 未満の割合）du
    等級5の数 ＝ 10万×（測った値が edge 以上の割合、ばらつき√(35²＋誤差²)）"""
    d = edge - TOP
    us = np.arange(0.0005, 60, 0.001)
    win = sum(f_true(TOP - u) * (1 - Phi((d + u) / err)) for u in us) * 0.001
    tout = sum(f_true(TOP + u) * Phi((d - u) / err) for u in us) * 0.001
    s = math.sqrt(SD_G ** 2 + err ** 2)
    top = 1 - Phi((edge - MEAN_G) / s)
    return {"wrong_in": N * win, "true_top_out": N * tout, "top": N * top}


def count(w, m_t, edge):
    top = m_t >= edge * 10
    return {"edge_g": edge, "top": int(top.sum()), "wrong_in": int((top & (w < TOP)).sum()),
            "true_top_out": int((~top & (w >= TOP)).sum()), "true_top_in": int((top & (w >= TOP)).sum())}


def main():
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    m1 = measure_t(w, e1); m8 = measure_t(w, e1, err_sd=8.0)
    n_true_top = int((w >= TOP).sum())
    # 境を325g にしたときの5等級の数（表示）
    g320 = grade_t(m1); g325 = grade_t(m1, edges_t=np.array([2000, 2400, 2800, 3250]))
    rows3, rows8 = [], []
    for e in EDGES:
        a = count(w, m1, e); a.update({f"formula_{k}": v for k, v in formulas(e, 3.0).items()}); rows3.append(a)
    for e in (320, 325, 330, 335, 340, 345):
        b = count(w, m8, e); b.update({f"formula_{k}": v for k, v in formulas(e, 8.0).items()}); rows8.append(b)
    r320 = rows3[0]; r325 = [r for r in rows3 if r["edge_g"] == 325][0]
    out["main"] = {"n_true_top": n_true_top,
                   "edge320": r320, "edge325": r325,
                   "drop_top": r320["top"] - r325["top"],
                   "drop_top_pct_of_top320": 100 * (r320["top"] - r325["top"]) / r320["top"],
                   "drop_true_top_in": r320["true_top_in"] - r325["true_top_in"],
                   "drop_wrong_in": r320["wrong_in"] - r325["wrong_in"],
                   "n_by_grade_edge320": np.bincount(g320, minlength=5).tolist(),
                   "n_by_grade_edge325": np.bincount(g325, minlength=5).tolist(),
                   "true_w_of_wrong_in_325": sorted(float(v) for v in w[(m1 >= 3250) & (w < TOP)]),
                   "formula_drop_top": formulas(320, 3.0)["top"] - formulas(325, 3.0)["top"]}
    out["by_edge_err3"] = rows3
    out["by_edge_err8"] = rows8

    # ---- くり返し200回（種2346） ----
    rr = {"drop_top": [], "wrong_in_320": [], "wrong_in_325": [], "true_top_out_320": [], "true_top_out_325": [], "top_320": []}
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b); x = measure_t(ww, c)
        c0 = count(ww, x, 320); c5 = count(ww, x, 325)
        rr["drop_top"].append(c0["top"] - c5["top"]); rr["top_320"].append(c0["top"])
        rr["wrong_in_320"].append(c0["wrong_in"]); rr["wrong_in_325"].append(c5["wrong_in"])
        rr["true_top_out_320"].append(c0["true_top_out"]); rr["true_top_out_325"].append(c5["true_top_out"])
    out["reps"] = {"seed": NO, "reps": REPS, **{k: summ(v) for k, v in rr.items()},
                   "wrong_in_325_zero_runs": int(np.sum(np.array(rr["wrong_in_325"]) == 0)),
                   "wrong_in_325_hist": np.bincount(rr["wrong_in_325"]).tolist()}
    f320, f325 = formulas(320, 3.0), formulas(325, 3.0)
    fm = {"drop_top": f320["top"] - f325["top"], "wrong_in_320": f320["wrong_in"], "wrong_in_325": f325["wrong_in"],
          "true_top_out_320": f320["true_top_out"], "true_top_out_325": f325["true_top_out"], "top_320": f320["top"]}
    out["reps_minus_formula"] = {k: float(np.mean(rr[k]) - fm[k]) for k in fm}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_edge_err3.csv", rows3)
    wcsv(RES / "by_edge_err8.csv", rows8)
    with open(DATA / "reps_edge325.csv", "w", encoding="utf-8") as f:
        f.write("rep,top_320,drop_top,wrong_in_320,wrong_in_325,true_top_out_320,true_top_out_325\n")
        for r in range(REPS):
            f.write(f"{r + 1},{rr['top_320'][r]},{rr['drop_top'][r]},{rr['wrong_in_320'][r]},{rr['wrong_in_325'][r]},"
                    f"{rr['true_top_out_320'][r]},{rr['true_top_out_325'][r]}\n")
    # 境の近くの個（本当の重さ310〜335g）の本当の重さと表示
    near = (w >= 310) & (w < 335)
    hist_edges = np.arange(310, 335.5, 0.5)
    h_all = np.histogram(w[near], bins=hist_edges)[0]
    h320 = np.histogram(w[near & (m1 >= 3200)], bins=hist_edges)[0]
    h325 = np.histogram(w[near & (m1 >= 3250)], bins=hist_edges)[0]
    with open(DATA / "true_weight_near_top.csv", "w", encoding="utf-8") as f:
        f.write("true_g_from,true_g_to,n_items,n_top_edge320,n_top_edge325\n")
        for i in range(len(h_all)):
            f.write(f"{hist_edges[i]:.1f},{hist_edges[i + 1]:.1f},{h_all[i]},{h320[i]},{h325[i]}\n")

    # ---- 図1：境を上げたときの3つの数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ex = [r["edge_g"] for r in rows3]
    ax.plot(ex, [r["top"] for r in rows3], "-o", color=BLUE, ms=4, label="表示の等級5の数")
    ax.plot(ex, [r["true_top_out"] for r in rows3], "-o", color=ORANGE, ms=4, label="本当は320g以上なのに等級5から外れる個")
    ax.plot(ex, [r["wrong_in"] for r in rows3], "-o", color=GRAY, ms=4, label="本当は320g未満なのに等級5に入る個")
    ax.axhline(n_true_top, color=INK, lw=0.8, ls=":")
    ax.text(330, n_true_top + 40, f"本当の等級5 {n_true_top:,}個", ha="right", fontsize=8.5)
    for r in rows3:
        if r["edge_g"] in (320, 325):
            ax.annotate(f"{r['top']:,}", (r["edge_g"], r["top"]), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=BLUE)
            ax.annotate(f"{r['wrong_in']:,}", (r["edge_g"], r["wrong_in"]), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color="#555")
            ax.annotate(f"{r['true_top_out']:,}", (r["edge_g"], r["true_top_out"]), xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=ORANGE)
    ax.set_xticks(ex); ax.set_xticklabels([f"{e}g" for e in ex])
    ax.set_xlabel("等級5の表示の境（本当の等級の境は320gのまま）"); ax.set_ylabel("個数（10万個のうち）")
    ax.set_ylim(0, 2700)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.8, frameon=False, ncol=2)
    ax.set_title("等級5の表示の境を上げると：入る違う個は減り、外れる個が増える", fontsize=11.5)
    save(fig, f"a{NO}_by_edge.png", SRC + "。表示の誤差3g", y=-0.13)

    # ---- 図2：本当の重さで見た、等級5に入った個 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    mids = (hist_edges[:-1] + hist_edges[1:]) / 2
    ax.bar(mids, h_all, width=0.5, color="#e4e3df", label="その重さの個（全部）")
    ax.bar(mids, h320, width=0.5, color=LIGHT, label="境320gで等級5に入った個")
    ax.bar(mids, h325, width=0.5, color=BLUE, label="境325gで等級5に入った個")
    ax.axvline(320, color=INK, lw=1)
    ax.text(319.6, max(h_all) * 1.02, "本当の境320g", ha="right", fontsize=9)
    ax.set_xlabel("本当の重さ（g、0.5gずつ）"); ax.set_ylabel("個数")
    ax.set_ylim(0, max(h_all) * 1.15)
    ax.legend(loc="upper right", fontsize=8.8, frameon=False)
    ax.set_title("境を325gにすると、320gのすぐ上の個も等級5から外れる", fontsize=12)
    save(fig, f"a{NO}_true_weight_near_top.png", SRC + "。表示の誤差3g・本当の重さ310〜335gの個")

    # ---- 図3：くり返し200回の、境325gで入る違う個 ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    hh = out["reps"]["wrong_in_325_hist"]
    ax.bar(np.arange(len(hh)), hh, color=BLUE, width=0.75)
    fw = formulas(325, 3.0)["wrong_in"]
    ax.axvline(fw, color=ORANGE, lw=1.2, ls="--")
    ax.text(fw + 0.3, max(hh) * 1.02, f"式 {fw:.3f}個", color=ORANGE, fontsize=9)
    ax.axvline(np.mean(rr["wrong_in_325"]), color=INK, lw=1, ls=":")
    ax.text(np.mean(rr["wrong_in_325"]) - 0.3, max(hh) * 1.1, f"200回の平均 {np.mean(rr['wrong_in_325']):.3f}個", ha="right", fontsize=9)
    ax.set_xlabel("境325gで等級5に入った、本当は320g未満の個"); ax.set_ylabel("回数（200回のうち）")
    ax.set_ylim(0, max(hh) * 1.22)
    ax.set_title("境を325gにしても、200回とも違う個が3個以上入った", fontsize=12)
    save(fig, f"a{NO}_reps_wrong_in.png", f"出典：作成者が置いた架空のデータ（記事{NO}）。くり返し200回（種{NO}）・表示の誤差3g")


if __name__ == "__main__":
    main()
