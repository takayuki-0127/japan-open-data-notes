"""2345 1箱20個の箱に、違う等級の個が1個以上入る箱は何%なのか？（大きさの選別）

企画129の共通の場（場の種2337）。表示（誤差3g）の等級ごとに、流れた順に20個ずつ箱に入れる（common.boxes のとおり）。
違う等級の個（表示の等級≠本当の等級）が1個以上入る箱の割合を、全体と等級ごとに数え、
等級の中の違う個の割合 p から出した式 1−(1−p)^20 と比べる。
くり返しは種2345 の1本の乱数から200回（iter_fields(2345, 200)）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, grade_avg2, boxes,
                    field_check, field_match, FIELD_EXPECTED, q_inv, EDGES_G, GRADE_NAMES, BOX,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2345
REPS = 200
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場（場の種2337）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def box_stats(g_meas, g_true, box=BOX):
    bx, mc = boxes(g_meas, g_true, box=box)
    nb = [b[0] for b in bx]; mx = [b[1] for b in bx]
    p = [float(((g_meas == k) & (g_true != k)).sum() / (g_meas == k).sum()) for k in range(5)]
    return {"boxes_by_grade": nb, "mixed_by_grade": mx,
            "mixed_pct_all": 100 * sum(mx) / sum(nb),
            "mixed_pct_by_grade": [100 * m / n for m, n in zip(mx, nb)],
            "wrong_rate_in_grade_pct": [100 * v for v in p],
            "formula_pct_by_grade": [100 * (1 - (1 - v) ** box) for v in p],
            "formula_pct_all_box_weighted": 100 * sum(n * (1 - (1 - v) ** box) for n, v in zip(nb, p)) / sum(nb)}, mc


def main():
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z); gt = grade_true(w)
    m1 = measure_t(w, e1); g1 = grade_t(m1)
    main_s, mc = box_stats(g1, gt)
    allw = np.concatenate(mc)
    hist = np.bincount(allw).tolist()
    hist_by_grade = [np.bincount(c, minlength=len(hist)).tolist() for c in mc]
    # 違う等級の個（全体）の、本当の重さと近い境との差
    wrong = g1 != gt
    edges = np.array(EDGES_G, dtype=float)
    dist = np.min(np.abs(w[wrong][:, None] - edges[None, :]), axis=1)
    main_s.update({"n_boxes": int(allw.size), "n_mixed": int((allw > 0).sum()),
                   "wrong_per_box_hist": hist, "wrong_per_box_hist_by_grade": hist_by_grade,
                   "wrong_per_box_mean": float(allw.mean()),
                   "n_items_in_boxes": int(allw.size * BOX), "n_items_not_boxed": int(len(w) - allw.size * BOX),
                   "n_wrong_total": int(wrong.sum()), "n_wrong_in_boxes": int(allw.sum()),
                   "wrong_dist_to_edge_g": {"mean": float(dist.mean()), "q50": float(q_inv(dist, 0.5)),
                                            "q90": float(q_inv(dist, 0.9)), "q99": float(q_inv(dist, 0.99)),
                                            "max": float(dist.max()),
                                            "within_3g_pct": float(100 * (dist < 3).mean()),
                                            "within_5g_pct": float(100 * (dist < 5).mean())}})
    out["main"] = main_s

    # ---- くり返し200回（種2345） ----
    rep_all, rep_by = [], []
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b)
        s, _ = box_stats(grade_t(measure_t(ww, c)), grade_true(ww))
        rep_all.append(s["mixed_pct_all"]); rep_by.append(s["mixed_pct_by_grade"])
    rep_by = np.array(rep_by)
    out["reps"] = {"seed": NO, "reps": REPS, "mixed_pct_all": summ(rep_all),
                   "mixed_pct_by_grade_mean": rep_by.mean(axis=0).tolist(),
                   "mixed_pct_by_grade_q10": [float(q_inv(rep_by[:, k], 0.1)) for k in range(5)],
                   "mixed_pct_by_grade_q90": [float(q_inv(rep_by[:, k], 0.9)) for k in range(5)]}

    # ---- 確かめ：箱の個数、誤差8g、2回の平均で決めた等級 ----
    m2 = measure_t(w, e2)
    variants = [("1箱10個", g1, 10), ("1箱20個（主な値）", g1, 20), ("1箱40個", g1, 40),
                ("誤差8g・1箱20個", grade_t(measure_t(w, e1, err_sd=8.0)), 20),
                ("2回の平均の等級・1箱20個", grade_avg2(m1, m2), 20)]
    rob = []
    for name, gm, bs in variants:
        s, _ = box_stats(gm, gt, box=bs)
        rob.append({"variant": name, "box": bs, "n_boxes": sum(s["boxes_by_grade"]), "n_mixed": sum(s["mixed_by_grade"]),
                    "mixed_pct_all": s["mixed_pct_all"], "formula_pct_all": s["formula_pct_all_box_weighted"],
                    "n_wrong": int((gm != gt).sum()),
                    **{f"mixed_pct_g{k + 1}": s["mixed_pct_by_grade"][k] for k in range(5)}})
    out["robust"] = rob
    avg = [r for r in rob if r["variant"].startswith("2回")][0]
    out["compare"] = {"max_abs_diff_formula_pt_by_grade": max(abs(a - b) for a, b in zip(main_s["mixed_pct_by_grade"], main_s["formula_pct_by_grade"])),
                      "avg2_wrong_drop_pct": 100 * (1 - avg["n_wrong"] / main_s["n_wrong_total"]),
                      "avg2_mixed_drop_pt": main_s["mixed_pct_all"] - avg["mixed_pct_all"]}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_grade.csv", [{"grade": k + 1, "boxes": main_s["boxes_by_grade"][k], "mixed": main_s["mixed_by_grade"][k],
                                  "mixed_pct": main_s["mixed_pct_by_grade"][k], "wrong_rate_in_grade_pct": main_s["wrong_rate_in_grade_pct"][k],
                                  "formula_pct": main_s["formula_pct_by_grade"][k], "reps_mean_pct": float(rep_by[:, k].mean())}
                                 for k in range(5)])
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "wrong_per_box.csv", "w", encoding="utf-8") as f:
        f.write("grade,box_in_grade,n_wrong\n")
        for k, c in enumerate(mc):
            for i, v in enumerate(c):
                f.write(f"{k + 1},{i + 1},{int(v)}\n")
    with open(DATA / "reps_mixed_pct.csv", "w", encoding="utf-8") as f:
        f.write("rep,mixed_pct_all," + ",".join(f"mixed_pct_g{k + 1}" for k in range(5)) + "\n")
        for r in range(REPS):
            f.write(f"{r + 1},{rep_all[r]:.6f}," + ",".join(f"{v:.6f}" for v in rep_by[r]) + "\n")

    # ---- 図1：等級ごとの、まざる箱の割合（数えた値と式） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(5)
    v1 = main_s["mixed_pct_by_grade"]; v2 = main_s["formula_pct_by_grade"]
    ax.bar(x - 0.19, v1, width=0.38, color=BLUE, label="数えた値（共通の場）")
    ax.bar(x + 0.19, v2, width=0.38, color=LIGHT, label="式 1−(1−p)^20")
    for i in range(5):
        ax.text(i - 0.19, v1[i] + 1.2, f"{v1[i]:.1f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.19, v2[i] + 1.2, f"{v2[i]:.1f}%", ha="center", fontsize=8.5, color="#3d5f86")
    labs = [f"等級{k + 1}\n{main_s['boxes_by_grade'][k]:,}箱\np={main_s['wrong_rate_in_grade_pct'][k]:.2f}%" for k in range(5)]
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("違う等級の個が1個以上入る箱（%）")
    ax.axhline(main_s["mixed_pct_all"], color=ORANGE, lw=1, ls="--", label=f"5等級の全体 {main_s['mixed_pct_all']:.1f}%")
    ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)
    ax.set_title("1箱20個：違う等級の個がまざる箱の割合（p＝その等級の中の違う個の割合）", fontsize=11.5)
    save(fig, f"a{NO}_mixed_by_grade.png", SRC + "。表示の誤差3g")

    # ---- 図2：箱ごとの違う個の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(hist))
    ax.bar(xs, hist, color=[GRAY] + [BLUE] * (len(hist) - 1), width=0.7)
    for i, v in enumerate(hist):
        ax.text(i, v + 25, f"{v:,}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{i}個" for i in xs])
    ax.set_xlabel("1箱（20個）の中の、違う等級の個の数"); ax.set_ylabel("箱の数")
    ax.set_ylim(0, max(hist) * 1.15)
    ax.set_title(f"{main_s['n_boxes']:,}箱のうち、違う個が0個の箱は{hist[0]:,}箱", fontsize=12)
    save(fig, f"a{NO}_wrong_per_box.png", SRC + "。表示の誤差3g・5等級の箱をまとめて数えた")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    names = [r["variant"] for r in rob]; vals = [r["mixed_pct_all"] for r in rob]; fv = [r["formula_pct_all"] for r in rob]
    yy = np.arange(len(rob))[::-1]
    cols = [BLUE if "主な値" in n else GRAY for n in names]
    ax.barh(yy, vals, color=cols, height=0.55, label="数えた値")
    ax.scatter(fv, yy, color=ORANGE, zorder=3, s=28, label="式（等級ごとの式を箱の数で重みづけ）")
    for y_, v, f_ in zip(yy, vals, fv):
        ax.text(max(v, f_) + 1.8, y_, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, 112); ax.set_xlabel("違う等級の個が1個以上入る箱（全体、%）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5, frameon=False, ncol=2)
    ax.set_title("箱の大きさ・誤差・2回測りで変えた場合", fontsize=12)
    save(fig, f"a{NO}_variants.png", SRC, y=-0.1)


if __name__ == "__main__":
    main()
