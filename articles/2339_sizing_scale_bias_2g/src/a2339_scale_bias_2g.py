"""2339 測りに+2gの癖があると、等級ごとの割合はどれだけ上の等級へ動くのか？（大きさの選別）

企画129の共通の場（場の種2337）で、測りに+2g の癖を足す（誤差3g のまま、同じ e1）。
等級ごとの割合を、癖なし（誤差3g）の表示の割合と比べ、差（ポイント）を、境を下から上へ越える個の式
（10万×f(b)×2g）から出した「入る分−出る分」と比べる。本当の割合も並べる。
この場面はくり返しを使わない（場面の種2339は使わない）。
"""
import json
import time
from math import exp, pi, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, true_weight, measure_t, grade_true, grade_t, field_check, field_match,
                    FIELD_EXPECTED, round_half_up, N, MEAN_G, SD_G, ERR_SD, EDGES_G, EDGES_T, GRADE_NAMES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2339
BIAS2 = 2.0
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def f_edge(b, mean=MEAN_G, sd=SD_G):
    return phi((b - mean) / sd) / sd


def formula_flow(bias):
    """境 b を下から上へ越える個の式：10万×f(b)×癖"""
    return [N * f_edge(b) * bias for b in EDGES_G]


def formula_diff_pt(bias):
    fl = formula_flow(bias)
    d = [-fl[0], fl[0] - fl[1], fl[1] - fl[2], fl[2] - fl[3], fl[3]]
    return [v / N * 100 for v in d]


def shares(g):
    return (np.bincount(g, minlength=5) / N * 100).tolist()


def compare(w, e, err, bias):
    """同じ e で、癖なしと癖ありの等級の割合の差（ポイント）と、境ごとに癖で上へ越えた個"""
    m0 = measure_t(w, e, err_sd=err, bias=0.0)
    mb = measure_t(w, e, err_sd=err, bias=bias)
    g0, gb = grade_t(m0), grade_t(mb)
    s0, sb = shares(g0), shares(gb)
    cross = [int(((m0 < b) & (mb >= b)).sum()) for b in EDGES_T]
    gt = grade_true(w)
    return {"share_nobias_pct": s0, "share_bias_pct": sb, "diff_pt": [b - a for a, b in zip(s0, sb)],
            "crossed_up_by_edge": cross, "n_wrong_nobias": int((g0 != gt).sum()), "n_wrong_bias": int((gb != gt).sum())}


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
    c = compare(w, e1, ERR_SD, BIAS2)
    main_ = {"share_true_pct": shares(gt), **c,
             "formula_flow_by_edge": formula_flow(BIAS2), "formula_diff_pt": formula_diff_pt(BIAS2),
             "upper_two_grades_pct_nobias": c["share_nobias_pct"][3] + c["share_nobias_pct"][4],
             "upper_two_grades_pct_bias": c["share_bias_pct"][3] + c["share_bias_pct"][4]}
    # 等級3の出入り（癖で等級2から入った個・等級4へ出た個）
    m0 = measure_t(w, e1); mb = measure_t(w, e1, bias=BIAS2)
    g0, gb = grade_t(m0), grade_t(mb)
    main_["grade3_in_from_2"] = int(((g0 == 1) & (gb == 2)).sum())
    main_["grade3_out_to_4"] = int(((g0 == 2) & (gb == 3)).sum())
    out["main"] = main_

    # ---- 確かめ ----
    rob = []
    c1 = compare(w, e1, ERR_SD, 1.0)
    rob.append({"variant": "誤差3g・癖+1g", "err_g": 3.0, "bias_g": 1.0, **{f"diff_pt_{k + 1}": c1["diff_pt"][k] for k in range(5)},
                **{f"formula_pt_{k + 1}": formula_diff_pt(1.0)[k] for k in range(5)},
                "n_wrong_nobias": c1["n_wrong_nobias"], "n_wrong_bias": c1["n_wrong_bias"]})
    rob.append({"variant": "誤差3g・癖+2g（主な比べ）", "err_g": 3.0, "bias_g": 2.0, **{f"diff_pt_{k + 1}": c["diff_pt"][k] for k in range(5)},
                **{f"formula_pt_{k + 1}": formula_diff_pt(2.0)[k] for k in range(5)},
                "n_wrong_nobias": c["n_wrong_nobias"], "n_wrong_bias": c["n_wrong_bias"]})
    c8 = compare(w, e1, 8.0, 2.0)
    rob.append({"variant": "誤差8g・癖+2g", "err_g": 8.0, "bias_g": 2.0, **{f"diff_pt_{k + 1}": c8["diff_pt"][k] for k in range(5)},
                **{f"formula_pt_{k + 1}": formula_diff_pt(2.0)[k] for k in range(5)},
                "n_wrong_nobias": c8["n_wrong_nobias"], "n_wrong_bias": c8["n_wrong_bias"]})
    # 誤差0（癖だけ）：本当の重さに+2g だけ足して表示（0.1g 未満を切り捨て）
    c0 = compare(w, np.zeros(N), 0.0, 2.0)
    rob.append({"variant": "誤差0・癖+2g（癖だけ）", "err_g": 0.0, "bias_g": 2.0, **{f"diff_pt_{k + 1}": c0["diff_pt"][k] for k in range(5)},
                **{f"formula_pt_{k + 1}": formula_diff_pt(2.0)[k] for k in range(5)},
                "n_wrong_nobias": c0["n_wrong_nobias"], "n_wrong_bias": c0["n_wrong_bias"]})
    out["robust"] = rob
    out["formula_wrong_bias_only_2g"] = sum(formula_flow(2.0))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    rows = [{"grade": k + 1, "share_true_pct": main_["share_true_pct"][k], "share_nobias_pct": c["share_nobias_pct"][k],
             "share_bias2_pct": c["share_bias_pct"][k], "diff_pt": c["diff_pt"][k], "formula_diff_pt": main_["formula_diff_pt"][k]}
            for k in range(5)]
    wcsv(RES / "shares_by_grade.csv", rows)
    wcsv(DATA / "crossed_up_by_edge.csv", [{"edge_g": EDGES_G[k], "crossed_up": c["crossed_up_by_edge"][k],
                                             "formula": formula_flow(BIAS2)[k], "f_b": f_edge(EDGES_G[k])} for k in range(4)])

    # ---- 図1：等級ごとの割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(5)
    for off, key, col, lab in [(-0.27, "share_true_pct", GRAY, "本当の重さ"), (0, "share_nobias_pct", BLUE, "表示（癖なし）"),
                               (0.27, "share_bias_pct", ORANGE, "表示（癖+2g）")]:
        v = main_[key] if key == "share_true_pct" else c[key]
        ax.bar(x + off, v, width=0.27, color=col, label=lab)
    for xi in x:
        top = max(main_["share_true_pct"][xi], c["share_nobias_pct"][xi], c["share_bias_pct"][xi])
        ax.text(xi, top + 1.0, f"{round_half_up(c['share_nobias_pct'][xi], 3):.3f}%\n→{round_half_up(c['share_bias_pct'][xi], 3):.3f}%",
                ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([g.replace("（", "\n（") for g in GRADE_NAMES], fontsize=8.5)
    ax.set_ylim(0, 52); ax.set_ylabel("等級の割合（%、10万個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("等級ごとの割合（数字は癖なし→癖+2g、誤差3g）")
    save(fig, f"a{NO}_shares.png", SRC + "。共通の場、癖なしと癖+2g は同じ誤差の配列 e1")

    # ---- 図2：差（ポイント）と式 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    d = c["diff_pt"]; fm = main_["formula_diff_pt"]
    ax.bar(x, d, color=[ORANGE if v > 0 else BLUE for v in d], width=0.55, label="数えた差（癖+2g − 癖なし）")
    ax.plot(x, fm, "D", color=INK, ms=6, label="式（10万×f(b)×2g の入る分−出る分）")
    for xi, v in zip(x, d):
        ax.text(xi + 0.08, v + (0.08 if v > 0 else -0.08), f"{'+' if v > 0 else '−'}{abs(round_half_up(v, 3)):.3f}",
                ha="left", va="bottom" if v > 0 else "top", fontsize=9)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([g.replace("（", "\n（") for g in GRADE_NAMES], fontsize=8.5)
    ax.set_ylim(-1.8, 1.8); ax.set_ylabel("割合の差（ポイント）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("下の2つの等級が減り、上の3つの等級が増える")
    save(fig, f"a{NO}_diff_pt.png", SRC + "。差は同じ誤差の配列での癖+2g と癖なしの割合の差")

    # ---- 図3：境ごとに、癖で上へ越えた個 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xe = np.arange(4)
    cr = c["crossed_up_by_edge"]; ff = formula_flow(BIAS2)
    ax.bar(xe - 0.18, cr, width=0.36, color=ORANGE, label="癖で境を下から上へ越えた個（数えた）")
    ax.bar(xe + 0.18, ff, width=0.36, color=LIGHT, label="式：10万×f(b)×2g")
    for xi, a, b in zip(xe, cr, ff):
        ax.text(xi - 0.18, a + 40, f"{a:,}", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, b + 40, f"{round_half_up(b, 1):,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xe); ax.set_xticklabels([f"境 {b}g" for b in EDGES_G])
    ax.set_ylim(0, max(max(cr), max(ff)) * 1.25); ax.set_ylabel("個の数（10万個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("越える個は、境の近くの山の高さに比例する")
    save(fig, f"a{NO}_crossed_by_edge.png", SRC + "。癖なしの表示が境未満で、癖+2g の表示が境以上の個")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
