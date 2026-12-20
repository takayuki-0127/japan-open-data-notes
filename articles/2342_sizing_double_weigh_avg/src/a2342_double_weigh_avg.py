"""2342 全部を2回測って平均すると、違う等級に入る個は何割減るのか？（大きさの選別）

企画129の共通の場（場の種2337）。全10万個を2回測り（e1・e2）、2回の表示の平均（grade_avg2、平均は丸めない）で等級を決め、
1回目の表示だけで決めた等級と比べる。
確かめ：くり返し200回（種2342）、誤差8g、3回・4回測る（3回目・4回目の誤差 e3・e4 は共通の場にないので、
np.random.default_rng(2342) の別の乱数から e3（10万）→ e4（10万）の順に引き、共通の場の個に当てる）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, grade_avg2, field_check, field_match,
                    q_inv, FIELD_EXPECTED, EDGES_G, EDGES_T, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2342
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画129の共通の場（場の種2337）"
REPS = 200


def grade_avgk(ms):
    """k 回の表示の平均での等級：合計 ≧ k×境×10 なら上（平均は丸めない）"""
    s = np.sum(ms, axis=0)
    return np.searchsorted(len(ms) * np.asarray(EDGES_T), s, side="right")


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

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z); gt = grade_true(w)
    rng_extra = np.random.default_rng(NO)
    e3 = rng_extra.standard_normal(N); e4 = rng_extra.standard_normal(N)

    def by_k(err_sd):
        ms = [measure_t(w, e, err_sd=err_sd) for e in (e1, e2, e3, e4)]
        rows = []
        w1 = int((grade_t(ms[0]) != gt).sum())
        for k in (1, 2, 3, 4):
            g = grade_t(ms[0]) if k == 1 else grade_avgk(ms[:k])
            wr = int((g != gt).sum())
            rows.append({"err_sd_g": err_sd, "k": k, "err_sd_of_mean_g": err_sd / math.sqrt(k), "wrong": wr,
                         "cut_pct": 100 * (1 - wr / w1), "formula_cut_pct": 100 * (1 - 1 / math.sqrt(k)),
                         "ratio_to_1": wr / w1, "formula_ratio_to_1": 1 / math.sqrt(k)})
        return rows, ms

    rows3, ms3 = by_k(3.0)
    rows8, _ = by_k(8.0)
    m1, m2 = ms3[0], ms3[1]
    g1 = grade_t(m1); ga = grade_avg2(m1, m2); g2 = grade_t(m2)
    w1 = int((g1 != gt).sum()); wa = int((ga != gt).sum()); w2 = int((g2 != gt).sum())
    # 入れかわり：1回目で違い・平均で正しい／1回目で正しい・平均で違う
    fixed = int(((g1 != gt) & (ga == gt)).sum()); broken = int(((g1 == gt) & (ga != gt)).sum())
    out["main"] = {"wrong1": w1, "wrong_avg2": wa, "cut_pct": 100 * (1 - wa / w1), "ratio": wa / w1,
                   "formula_cut_pct": 100 * (1 - 1 / math.sqrt(2)), "formula_ratio": 1 / math.sqrt(2),
                   "err_sd_of_mean_g": 3 / math.sqrt(2),
                   "fixed_by_avg": fixed, "broken_by_avg": broken,
                   "wrong_second_only": w2, "same_display_n": int((m1 == m2).sum())}
    out["by_k_3g"] = rows3
    out["by_k_8g"] = rows8
    print("main", round(time.time() - t0, 1))

    # くり返し200回（種2342）
    cut, rat, wb, wv = [], [], [], []
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b); t_ = grade_true(ww)
        x1 = measure_t(ww, c); x2 = measure_t(ww, d)
        n0 = int((grade_t(x1) != t_).sum()); n1 = int((grade_avg2(x1, x2) != t_).sum())
        wb.append(n0); wv.append(n1); cut.append(100 * (1 - n1 / n0)); rat.append(n1 / n0)
    out["reps"] = {"seed": NO, "reps": REPS, "cut_pct": summ(cut), "ratio": summ(rat), "wrong1": summ(wb), "wrong_avg2": summ(wv),
                   "cut_pct_of_mean_counts": 100 * (1 - np.mean(wv) / np.mean(wb))}
    print("reps", round(time.time() - t0, 1))

    # 境からの距離ごとの違う個（1回／2回の平均）
    dist = np.min(np.abs(w[:, None] - np.asarray(EDGES_G, float)[None, :]), axis=1)
    bins = np.arange(0, 12.5, 0.5)
    h1, _ = np.histogram(dist[g1 != gt], bins=bins)
    h2, _ = np.histogram(dist[ga != gt], bins=bins)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_k.csv", rows3 + rows8)
    wcsv(DATA / "reps_cut.csv", [{"rep": i + 1, "wrong1": wb[i], "wrong_avg2": wv[i], "cut_pct": cut[i]} for i in range(REPS)])
    wcsv(DATA / "wrong_by_dist.csv", [{"dist_from_g": float(bins[i]), "dist_to_g": float(bins[i + 1]), "wrong_1": int(h1[i]),
                                        "wrong_avg2": int(h2[i])} for i in range(len(h1))])

    # ---- 図1：測る回数ごとの違う個 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, rows, tt in [(axes[0], rows3, "誤差3g"), (axes[1], rows8, "誤差8g")]:
        ks = [r["k"] for r in rows]; v = [r["wrong"] for r in rows]
        ax.bar(ks, v, color=[LIGHT, BLUE, BLUE, BLUE], width=0.6, label="数えた値")
        ax.plot(ks, [rows[0]["wrong"] * r["formula_ratio_to_1"] for r in rows], "o", color=INK, ms=5, label="式：1回の数÷√回数")
        for kk, vv, r in zip(ks, v, rows):
            lab = f"{vv:,}" if kk == 1 else f"{vv:,}\n（{r['cut_pct']:.1f}%減）"
            ax.text(kk, vv + max(v) * 0.02, lab, ha="center", fontsize=8.5)
        ax.set_xticks(ks); ax.set_xticklabels([f"{k}回の平均" if k > 1 else "1回" for k in ks])
        ax.set_ylim(0, max(v) * 1.22); ax.set_ylabel("違う等級に入る個（10万個のうち）")
        ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("測る回数を増やして平均すると、違う個は√回数分の1に近づく", y=1.02)
    save(fig, f"a{NO}_by_times.png", SRC + "。3回目・4回目の誤差は種2342の別の乱数")

    # ---- 図2：境からの距離ごと（2回の平均の数÷1回の数） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = bins[:-1] + 0.25
    ax = axes[0]
    ax.bar(x - 0.11, h1, width=0.22, color=LIGHT, label=f"1回目の表示（計{w1:,}個）")
    ax.bar(x + 0.11, h2, width=0.22, color=BLUE, label=f"2回の平均（計{wa:,}個）")
    ax.set_xlabel("本当の重さといちばん近い境との差（g）"); ax.set_ylabel("違う等級に入る個の数")
    ax.set_xlim(0, 8); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("個の数（0.5g刻み）", fontsize=11.5)
    ax = axes[1]
    ok = h1 >= 20
    ax.bar(x[ok], h2[ok] / h1[ok], width=0.4, color=BLUE)
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_xlabel("本当の重さといちばん近い境との差（g）"); ax.set_ylabel("2回の平均の数 ÷ 1回目の数")
    ax.set_xlim(0, 8); ax.set_ylim(0, 1.1)
    ax.set_title("境から離れた個ほど大きく減る", fontsize=11.5)
    fig.suptitle("2回の平均でも、境のすぐ近くの個はほとんど減らない", y=1.02)
    save(fig, f"a{NO}_wrong_by_distance.png", SRC + "。誤差3g。右は1回目の数が20個以上の刻みだけ")

    # ---- 図3：くり返し200回の減り ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(cut, bins=np.arange(25, 34.01, 0.25), color=BLUE, alpha=0.85)
    ax.axvline(np.mean(cut), color=INK, lw=1.2, label=f"200回の平均 {np.mean(cut):.3f}%")
    ax.axvline(out["main"]["cut_pct"], color=ORANGE, lw=1.2, ls="--", label=f"共通の場 {out['main']['cut_pct']:.3f}%")
    ax.axvline(100 * (1 - 1 / math.sqrt(2)), color=GRAY, lw=1.2, ls=":", label="式 1−1/√2＝29.289%")
    ax.set_xlabel("違う等級に入る個の減り（%、全部を2回測って平均）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("200回の平均は式の29.289%に近い")
    save(fig, f"a{NO}_reps_cut.png", SRC + f"。くり返し200回（種{NO}）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
