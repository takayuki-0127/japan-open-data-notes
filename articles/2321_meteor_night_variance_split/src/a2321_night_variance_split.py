"""2321 観察会10回の夜ごとの数の違いのうち、群れの活発さの違いの分と空の条件の違いの分は、それぞれどれだけなのか？（流れ星の数）

観察会の記録（10人の誰か1人でも見た群れの星）の一晩の合計を10夜で並べ、10夜の分散（÷10）を組ごとに出して1,000組で平均する。
4通り（記事の種2321で場を引き直す。山の高さを変えると流れる数そのものが変わるため）：
 ①両方そのまま ②活発さだけ違う（全夜 LM 6.0・雲0.15＝6区画） ③空の条件だけ違う（全夜 山の高さ60） ④どちらもそろえる
活発さの分＝②−④、空の分＝③−④、残り＝①−②−③＋④。
①と②は同じ乱数（山の高さそのまま）、③と④は同じ乱数（山の高さ60）に、見える条件を当てる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, field_check, q_inv, FIELD_EXPECTED, PEAK_PER_NIGHT, LM_PER_NIGHT,
                    CLOUD_PER_NIGHT, NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT, expected_per_hour,
                    hours_from_midnight, MINUTES, coverage_group, R_POP, LM_REF)

NO = 2321
SEED = 2321
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。流れ星の数・見える条件は架空の値"
P, L, C = PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT
EVEN_LM, EVEN_CLOUD = 6.0, 0.15
P60 = (60,) * NIGHTS


def totals_pass(peaks, conds):
    """場を種2321で引き直し、conds（名前→(LM の並び, 雲の並び)）ごとに、組×夜の一晩の合計（観察会・1人）を返す"""
    out = {k: (np.zeros((1000, NIGHTS), int), np.zeros((1000, NIGHTS), int)) for k in conds}
    for r, nights in enumerate(iter_field(seed=SEED, peaks=peaks)):
        for k, nt in enumerate(nights):
            sh = nt["shower"]
            for name, (lms, cls) in conds.items():
                v, sn = seen_matrix(nt, lms[k], cls[k])
                out[name][0][r, k] = int((sn.any(1) & sh).sum())
                out[name][1][r, k] = int((sn[:, 0] & sh).sum())
    return out


def split(v1, v2, v3, v4):
    act, sky, rnd = v2 - v4, v3 - v4, v4
    inter = v1 - v2 - v3 + v4
    return {"v1_both": v1, "v2_activity_only": v2, "v3_sky_only": v3, "v4_even": v4,
            "activity": act, "sky": sky, "random": rnd, "interaction": inter,
            "activity_pct": 100 * act / v1, "sky_pct": 100 * sky / v1, "random_pct": 100 * rnd / v1,
            "interaction_pct": 100 * inter / v1}


def mean_var(tot):
    return float(np.var(tot, axis=1).mean())


def mean_logvar(tot):
    return float(np.var(np.log(np.maximum(tot, 1)), axis=1).mean())


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    even60 = ([EVEN_LM] * NIGHTS, [EVEN_CLOUD] * NIGHTS)
    even65 = ([6.5] * NIGHTS, [EVEN_CLOUD] * NIGHTS)
    A = totals_pass(P, {"real": (L, C), "even60": even60, "even65": even65})
    print("pass A", round(time.time() - t0, 1))
    B = totals_pass(P60, {"real": (L, C), "even60": even60, "even65": even65})
    print("pass B", round(time.time() - t0, 1))

    T1, T2, T3, T4 = A["real"][0], A["even60"][0], B["real"][0], B["even60"][0]
    main_split = split(mean_var(T1), mean_var(T2), mean_var(T3), mean_var(T4))
    # 夜ごとの平均（1,000組）
    nightly = []
    tm = hours_from_midnight(np.arange(MINUTES) + 0.5)
    F = coverage_group()
    for k in range(NIGHTS):
        e_sky = float((expected_per_hour(tm, P[k], L[k]) / 60).sum())
        nightly.append({"night": k + 1, "peak": P[k], "lm": L[k], "cloud": C[k],
                        "mean_both": float(T1[:, k].mean()), "mean_activity_only": float(T2[:, k].mean()),
                        "mean_sky_only": float(T3[:, k].mean()), "mean_even": float(T4[:, k].mean()),
                        "sd_both": float(T1[:, k].std()), "sd_even": float(T4[:, k].std()),
                        "formula_visible_sky_nocloud": e_sky,
                        "lm_factor": R_POP ** (L[k] - LM_REF),
                        "sky_factor": R_POP ** (L[k] - LM_REF) * (1 - C[k])})
    m1 = np.array([x["mean_both"] for x in nightly])
    out["main"] = {
        "n_runs": 1000, "seed": SEED, "variance": "10夜の分散（÷10）を組ごとに出して1,000組で平均",
        "split": main_split,
        "mean_total_both": float(T1.mean()), "mean_total_even": float(T4.mean()),
        "var_of_night_means_both": float(np.var(m1)),
        "nightly": nightly,
        "coverage_group_formula": F,
        "cv_peak": float(np.std(P) / np.mean(P)),
        "cv_sky_factor": float(np.std([x["sky_factor"] for x in nightly]) / np.mean([x["sky_factor"] for x in nightly])),
        "sky_factor_note": "sky_factor＝2.5^(LM−6.5)×(1−雲の割合)。置いた値から出した目安（雲は空全体の割合で、低い空に多い効きは入れていない）",
    }
    # 確かめ
    rob = []
    rob.append(dict(variant="分散（主）", **pick(main_split)))
    rob.append(dict(variant="合計の対数の分散", **pick(split(mean_logvar(T1), mean_logvar(T2), mean_logvar(T3), mean_logvar(T4)))))
    rob.append(dict(variant="そろえる明るさを6.5等", **pick(split(mean_var(T1), mean_var(A["even65"][0]), mean_var(T3),
                                                         mean_var(B["even65"][0])))))
    O1, O2, O3, O4 = A["real"][1], A["even60"][1], B["real"][1], B["even60"][1]
    rob.append(dict(variant="1人の記録", **pick(split(mean_var(O1), mean_var(O2), mean_var(O3), mean_var(O4)))))
    out["robust"] = rob
    out["robust_mean_total"] = {"one_both": float(O1.mean()), "one_even": float(O4.mean()),
                                "union_even65": float(A["even65"][0].mean()), "union_even65_p60": float(B["even65"][0].mean())}
    print("done calc", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "nightly.csv", nightly)
    with open(DATA / "runs_variance.csv", "w", encoding="utf-8") as f:
        f.write("run,var_both,var_activity_only,var_sky_only,var_even\n")
        v = [np.var(T, axis=1) for T in (T1, T2, T3, T4)]
        for r in range(1000):
            f.write(f"{r + 1},{v[0][r]:.2f},{v[1][r]:.2f},{v[2][r]:.2f},{v[3][r]:.2f}\n")

    # 図1：4通りの分散と内わけ
    s = main_split
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    names = ["①両方\nそのまま", "②活発さ\nだけ違う", "③空の条件\nだけ違う", "④どちらも\nそろえる"]
    vals = [s["v1_both"], s["v2_activity_only"], s["v3_sky_only"], s["v4_even"]]
    ax.bar(range(4), vals, color=[INK, BLUE, ORANGE, GRAY], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.015, f"{v:,.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15); ax.set_ylabel("一晩の合計の10夜の分散（1,000組の平均）", fontsize=9)
    ax.set_title("4通りの置き方の分散", fontsize=12)
    ax = axes[1]
    parts = [("空の条件の分", s["sky_pct"], ORANGE), ("活発さの分", s["activity_pct"], BLUE),
             ("重なり（残り）", s["interaction_pct"], LIGHT), ("でたらめな振れ", s["random_pct"], GRAY)]
    left = 0
    for lab, v, col in parts:
        ax.barh(0, v, left=left, color=col, height=0.5)
        left += v
    ax.set_xlim(0, 100); ax.set_yticks([])
    ax.set_xlabel("①の分散に対する割合（%）", fontsize=9)
    ax.set_title("①の分散の内わけ", fontsize=12)
    for i, (lab, v, col) in enumerate(parts):
        ax.text(0, -0.55 - 0.22 * i, "■", color=col, fontsize=11, va="center")
        ax.text(5, -0.55 - 0.22 * i, f"{lab} {v:.1f}%", color=INK, fontsize=9.5, va="center")
    ax.set_ylim(-1.5, 0.45)
    ax.spines["left"].set_visible(False)
    save(fig, f"a{NO}_split.png", SRC + "。観察会の記録（10人の誰か1人でも）、種2321で1,000組")

    # 図2：夜ごとの平均の一晩の合計
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(NIGHTS)
    w = 0.27
    ax.bar(x - w, [n["mean_both"] for n in nightly], w, color=INK, label="①両方そのまま")
    ax.bar(x, [n["mean_activity_only"] for n in nightly], w, color=BLUE, label="②活発さだけ違う")
    ax.bar(x + w, [n["mean_sky_only"] for n in nightly], w, color=ORANGE, label="③空の条件だけ違う")
    ax.axhline(float(T4.mean()), color=GRAY, ls="--", lw=1, label=f"④どちらもそろえる（10夜の平均 {T4.mean():.1f}）")
    ax.set_xticks(x)
    ax.set_xticklabels([f"夜{k + 1}\n山{P[k]}\n{L[k]:.1f}等\n雲{C[k]:.1f}" for k in range(NIGHTS)], fontsize=8)
    ax.set_ylabel("一晩の合計の平均（個、1,000組）", fontsize=9.5)
    ax.set_title("夜ごとの一晩の合計（観察会の記録）", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    ax.set_ylim(0, max(n["mean_both"] for n in nightly) * 1.25)
    save(fig, f"a{NO}_by_night.png", SRC + "。山は山の高さ（1時間あたり）、等は見える限界の明るさ、雲は空の割合", y=-0.06)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(9, 4.0))
    labs = [r["variant"] for r in rob]
    keys = [("sky_pct", "空の条件の分", ORANGE), ("activity_pct", "活発さの分", BLUE),
            ("interaction_pct", "重なり（残り）", LIGHT), ("random_pct", "でたらめな振れ", GRAY)]
    y = np.arange(len(rob))[::-1]
    left = np.zeros(len(rob))
    for k, lab, col in keys:
        v = np.maximum(np.array([r[k] for r in rob]), 0.0)
        ax.barh(y, v, left=left, color=col, height=0.55, label=lab)
        for yi, l0, vv in zip(y, left, v):
            if vv >= 6:
                ax.text(l0 + vv / 2, yi, f"{vv:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if col in (ORANGE, BLUE, GRAY) else INK)
        left += v
    for yi, r, l0 in zip(y, rob, left):
        if r["interaction_pct"] < 0:
            ax.text(l0 + 1.5, yi, f"重なり {r['interaction_pct']:.1f}%\n（ほかの合計が\n100%を超える）", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5)
    ax.set_xlim(0, 135); ax.set_xlabel("①に対する割合（%）", fontsize=9.5)
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.set_title("数え方を変えた確かめ", fontsize=12, pad=26)
    save(fig, f"a{NO}_robust.png", SRC + "。重なりが負の置き方は棒から外した（値は results/robust.csv）")
    out_t = round(time.time() - t0, 1)
    print("total", out_t)


def pick(s):
    return {k: s[k] for k in ("v1_both", "v2_activity_only", "v3_sky_only", "v4_even",
                              "activity_pct", "sky_pct", "random_pct", "interaction_pct")}


if __name__ == "__main__":
    main()
