"""2341 境目の前後5gだけ測り直すと、違う等級に入る個は何割減り、測り直す個は全体の何%なのか？（大きさの選別）

企画129の共通の場（場の種2337）。1回目の表示が「境−5.0g 以上、境＋5.0g 未満」の個だけ2回目を測り（e2）、
1回目と2回目の平均（grade_avg2）で等級を決める。ほかの個は1回目の表示の等級のまま。
確かめ：幅を±1〜15g、2回目だけで決める置き方、誤差8g、くり返し200回（種2341）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, grade_avg2, field_check, field_match,
                    q_inv, FIELD_EXPECTED, EDGES_G, EDGES_T, MEAN_G, SD_G, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2341
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画129の共通の場（場の種2337）"
HALVES = (1, 2, 3, 4, 5, 6, 8, 10, 15)   # 測り直す幅（境の前後 ±g）
REPS = 200


def f_edge(b, mu=MEAN_G, sd=SD_G):
    """境 b の近くの山の高さ（1gあたりの個数の割合）"""
    x = (b - mu) / sd
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi) / sd


F_SUM = sum(f_edge(b) for b in EDGES_G)


def near_mask(m_t, half_g):
    """1回目の表示が 境×10−half×10 ≦ m_t ＜ 境×10＋half×10 の個"""
    h = int(round(half_g * 10))
    nm = np.zeros(len(m_t), bool)
    for b in EDGES_T:
        nm |= (m_t >= b - h) & (m_t < b + h)
    return nm


def remeasure(m1, m2, half_g, how="avg"):
    """測り直した個の等級を決め直す。how="avg"：2回の平均、"second"：2回目だけ"""
    g1 = grade_t(m1)
    nm = near_mask(m1, half_g)
    g2 = grade_avg2(m1, m2) if how == "avg" else grade_t(m2)
    return np.where(nm, g2, g1), nm


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def one_setting(w, e1, e2, err_sd, halves):
    gt = grade_true(w)
    m1 = measure_t(w, e1, err_sd=err_sd); m2 = measure_t(w, e2, err_sd=err_sd)
    g1 = grade_t(m1)
    wrong1 = int((g1 != gt).sum())
    wrong_all2 = int((grade_avg2(m1, m2) != gt).sum())
    rows = []
    for h in halves:
        g, nm = remeasure(m1, m2, h)
        wr = int((g != gt).sum())
        rows.append({"err_sd_g": err_sd, "half_g": h, "n_remeasure": int(nm.sum()), "pct_remeasure": 100 * nm.mean(),
                     "formula_pct_remeasure": 100 * F_SUM * 2 * h,
                     "wrong_before": wrong1, "wrong_after": wr, "cut_pct": 100 * (1 - wr / wrong1),
                     "wrong_after_in_window": int(((g != gt) & nm).sum()), "wrong_after_outside": int(((g != gt) & ~nm).sum()),
                     "wrong_all_twice": wrong_all2, "cut_pct_all_twice": 100 * (1 - wrong_all2 / wrong1)})
    return rows, (gt, m1, m2, g1)


def main():
    t0 = time.time()
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    rows3, (gt, m1, m2, g1) = one_setting(w, e1, e2, 3.0, HALVES)
    main5 = [r for r in rows3 if r["half_g"] == 5][0]
    g_sec, nm5 = remeasure(m1, m2, 5, how="second")
    wrong_second = int((g_sec != gt).sum())
    # 1回目で違う等級だった個のうち、測り直しの幅に入った個
    wrong1_mask = g1 != gt
    wrong1_in_window = int((wrong1_mask & nm5).sum())
    # 境からの距離（本当の重さと、いちばん近い境との差の絶対値）で、1回目に違う等級に入った個
    dist = np.min(np.abs(w[:, None] - np.asarray(EDGES_G, float)[None, :]), axis=1)
    out["main"] = {
        "half_g": 5, "n_remeasure": main5["n_remeasure"], "pct_remeasure": main5["pct_remeasure"],
        "formula_pct_remeasure": main5["formula_pct_remeasure"], "f_sum_per_g": F_SUM,
        "wrong_before": main5["wrong_before"], "wrong_after": main5["wrong_after"], "cut_pct": main5["cut_pct"],
        "wrong_all_twice": main5["wrong_all_twice"], "cut_pct_all_twice": main5["cut_pct_all_twice"],
        "formula_cut_pct_all_twice": 100 * (1 - 1 / math.sqrt(2)),
        "share_of_all_twice_cut_pct": main5["cut_pct"] / main5["cut_pct_all_twice"] * 100,
        "wrong1_in_window": wrong1_in_window, "wrong1_in_window_pct": 100 * wrong1_in_window / main5["wrong_before"],
        "wrong1_max_dist_g": float(dist[wrong1_mask].max()),
        "wrong_after_in_window": main5["wrong_after_in_window"], "wrong_after_outside": main5["wrong_after_outside"],
        "wrong_second_only": wrong_second, "cut_pct_second_only": 100 * (1 - wrong_second / main5["wrong_before"]),
    }
    print("main", round(time.time() - t0, 1))

    # 誤差8g（同じ e1・e2）
    rows8, _ = one_setting(w, e1, e2, 8.0, (5, 10, 15, 20))
    out["err8"] = rows8
    out["window_3g"] = rows3

    # くり返し200回（種2341）
    cut, pr, wb, wa = [], [], [], []
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b); t_ = grade_true(ww)
        x1 = measure_t(ww, c); x2 = measure_t(ww, d)
        gg = grade_t(x1); g, nm = remeasure(x1, x2, 5)
        n0 = int((gg != t_).sum()); n1 = int((g != t_).sum())
        wb.append(n0); wa.append(n1); cut.append(100 * (1 - n1 / n0)); pr.append(100 * nm.mean())
    out["reps"] = {"seed": NO, "reps": REPS, "half_g": 5, "cut_pct": summ(cut), "pct_remeasure": summ(pr),
                   "wrong_before": summ(wb), "wrong_after": summ(wa)}
    print("reps", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "window_3g.csv", rows3)
    wcsv(RES / "window_8g.csv", rows8)
    wcsv(DATA / "reps_cut.csv", [{"rep": i + 1, "wrong_before": wb[i], "wrong_after": wa[i], "cut_pct": cut[i], "pct_remeasure": pr[i]}
                                 for i in range(REPS)])
    # 境からの距離ごとの、1回目に違う等級に入った個（0.5g刻み）
    bins = np.arange(0, 12.5, 0.5)
    hd, _ = np.histogram(dist[wrong1_mask], bins=bins)
    ha, _ = np.histogram(dist[g_sec != gt], bins=bins)
    g5, _ = remeasure(m1, m2, 5)
    hb, _ = np.histogram(dist[g5 != gt], bins=bins)
    wcsv(DATA / "wrong_by_dist.csv", [{"dist_from_g": float(bins[i]), "dist_to_g": float(bins[i + 1]), "wrong_1st": int(hd[i]),
                                        "wrong_after_window5_avg": int(hb[i])} for i in range(len(hd))])

    # ---- 図1：幅と、測り直す割合・減り ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    hs = [r["half_g"] for r in rows3]
    ax = axes[0]
    ax.plot(hs, [r["pct_remeasure"] for r in rows3], "o-", color=BLUE, label="数えた値")
    ax.plot(hs, [r["formula_pct_remeasure"] for r in rows3], "--", color=GRAY, label="式：4つの境の山の高さの合計×幅")
    ax.set_xlabel("測り直す幅（境の前後 ±g）"); ax.set_ylabel("測り直す個の割合（%）")
    ax.set_ylim(0, None); ax.set_xlim(0, 16); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("測り直す個は幅にほぼ比例して増える", fontsize=11.5)
    ax = axes[1]
    ax.plot(hs, [r["cut_pct"] for r in rows3], "o-", color=ORANGE, label="境の前後だけ測り直す")
    ax.axhline(main5["cut_pct_all_twice"], color=INK, lw=1, ls=":", label=f"全部を2回測る（{main5['cut_pct_all_twice']:.3f}%）")
    for r in rows3:
        if r["half_g"] in (2, 5, 10):
            ax.annotate(f"{r['cut_pct']:.3f}%", (r["half_g"], r["cut_pct"]), textcoords="offset points", xytext=(4, -14), fontsize=8.5)
    ax.set_xlabel("測り直す幅（境の前後 ±g）"); ax.set_ylabel("違う等級に入る個の減り（%）")
    ax.set_ylim(0, 35); ax.set_xlim(0, 16); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("減りは±5gでほぼ頭打ち", fontsize=11.5)
    fig.suptitle("境の前後だけ測り直す（誤差3g、2回の平均で決める）", y=1.02)
    save(fig, f"a{NO}_window_curve.png", SRC + "。10万個・1回の場")

    # ---- 図2：境からの距離ごとの、違う等級に入る個 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = bins[:-1] + 0.25
    ax.bar(x - 0.11, hd, width=0.22, color=LIGHT, label=f"1回目の表示だけ（計{main5['wrong_before']:,}個）")
    ax.bar(x + 0.11, hb, width=0.22, color=ORANGE, label=f"境の前後5gだけ2回の平均（計{main5['wrong_after']:,}個）")
    ax.set_xlabel("本当の重さと、いちばん近い境との差（g、0.5g刻み）"); ax.set_ylabel("違う等級に入る個の数")
    ax.set_xlim(0, 12); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9)
    ax.set_title("違う等級に入る個は、ほとんどが境から数g以内")
    save(fig, f"a{NO}_wrong_by_distance.png", SRC + "。誤差3g")

    # ---- 図3：くり返し200回の減り ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(cut, bins=np.arange(25, 33.01, 0.25), color=BLUE, alpha=0.85)
    ax.axvline(np.mean(cut), color=INK, lw=1.2, label=f"200回の平均 {np.mean(cut):.3f}%")
    ax.axvline(main5["cut_pct"], color=ORANGE, lw=1.2, ls="--", label=f"共通の場 {main5['cut_pct']:.3f}%")
    ax.axvline(100 * (1 - 1 / math.sqrt(2)), color=GRAY, lw=1.2, ls=":", label="全部を2回測る式 29.289%")
    ax.set_xlabel("違う等級に入る個の減り（%、境の前後±5gだけ測り直す）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("場を引き直しても、減りは約3割")
    save(fig, f"a{NO}_reps_cut.png", SRC + f"。くり返し200回（種{NO}）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
