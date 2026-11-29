"""1484 テストで5人中4人がつまずいた問題は、使う人全体の何割がつまずく問題なのか、課題に入れた操作をふだん使う人の割合でどれだけ変わるのか？（架空のデータ）

作成者が置いた架空の会員サイトの画面。画面の問題（使いにくい所）は、どれか1つの操作（登録の変更・お知らせの設定など）の中にある。
・問題ごとの「その操作をした人がつまずく割合」s は、作成者が置いた形から引く（基本：平均0.3の右に長い形。形を決める2つの値 0.9・2.1）
・テストでは、5人全員がその操作を課題として行う。5人のうち何人がつまずくかは、s からの乱数（人ごとの揺れは s の中に平均として入る）
・使う人全体のうち、ある月にその操作をする人の割合を u と置く（課題に入れた操作をふだん使う人の割合）
・使う人全体でその月につまずく人の割合＝u×s（置いた式どおり）
数える値：
 ①5人中4人がつまずいた問題の、本当の s（20万個の問題を引いて、4人だった問題を取り出す）。5人中k人ごとにも数える
 ②その問題の、使う人全体でつまずく割合 u×s（u＝100%・60%・30%・10%・3%）
 ③12個の問題がそれぞれ別の操作にあり、u がばらつく（3%〜100%で、対数で等しい間隔に散らす）とき、
   テストでつまずいた人数のいちばん多い問題が、使う人全体でつまずく割合でもいちばんの問題か（4,000回）
確かめ：s の形4通り（基本・平均0.3の広い形・平均0.5のまん中に寄った形・平均0.2の0に寄った形）、
       ③は u をばらつかせる幅（全部100%・30〜100%・10〜100%・3〜100%）
seed 1484
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1484
SRC = "架空の会員サイトの画面の問題（作成者が置いたつまずく割合・操作を使う人の割合からの乱数、seed 1484）"
NP = 5
NPROB = 200_000
SHAPES = {"base": (0.9, 2.1), "wide": (0.45, 1.05), "middle": (3.0, 3.0), "low": (0.6, 2.4)}
SHAPE_LABEL = {"base": "基本（平均0.3・右に長い）", "wide": "平均0.3・0と1の近くに多い",
               "middle": "平均0.5・まん中に寄る", "low": "平均0.2・0に寄る"}
US = [1.0, 0.6, 0.3, 0.1, 0.03]
NRANK = 12
REPS = 4000
URANGES = {"all100": (1.0, 1.0), "30to100": (0.3, 1.0), "10to100": (0.1, 1.0), "3to100": (0.03, 1.0)}
URANGE_LABEL = {"all100": "全部100%", "30to100": "30〜100%", "10to100": "10〜100%", "3to100": "3〜100%"}


def r(x, d=3):
    return round(float(x), d) + 0.0


def main():
    rng = np.random.default_rng(SEED)

    # ①② 5人中k人の問題の本当の s
    krows = []
    keep = {}
    for sh, (a, b) in SHAPES.items():
        s = rng.beta(a, b, NPROB)
        k = rng.binomial(NP, s)
        if sh == "base":
            pd.DataFrame({"problem": np.arange(2000), "true_s": np.round(s[:2000], 4),
                          "stumbled_of_5": k[:2000]}).to_csv(DATA / "problems_first2000.csv", index=False)
        for kk in range(NP + 1):
            sel = s[k == kk]
            row = {"shape": sh, "shape_label": SHAPE_LABEL[sh], "shape_a": a, "shape_b": b,
                   "stumbled_of_5": kk, "share_of_problems_pct": r(len(sel) / NPROB * 100, 2),
                   "naive_pct": r(kk / NP * 100, 1),
                   "true_s_mean_pct": r(sel.mean() * 100, 2),
                   "true_s_p10_pct": r(np.percentile(sel, 10) * 100, 2),
                   "true_s_p90_pct": r(np.percentile(sel, 90) * 100, 2),
                   "formula_mean_pct": r((a + kk) / (a + b + NP) * 100, 2)}
            krows.append(row)
            if kk == 4:
                keep[sh] = sel
    kd = pd.DataFrame(krows)
    kd.to_csv(RES / "by_stumbled.csv", index=False)

    # ② u ごとの、使う人全体でつまずく割合（5人中4人の問題）
    urows = []
    for sh in SHAPES:
        sel = keep[sh]
        for u in US:
            v = u * sel
            urows.append({"shape": sh, "usage_pct": r(u * 100, 1),
                          "population_mean_pct": r(v.mean() * 100, 2),
                          "population_p10_pct": r(np.percentile(v, 10) * 100, 2),
                          "population_p90_pct": r(np.percentile(v, 90) * 100, 2),
                          "naive_80pct_times_u": r(0.8 * u * 100, 2)})
    ud = pd.DataFrame(urows)
    ud.to_csv(RES / "by_usage.csv", index=False)

    # 2つの問題の比べ：P（5人中4人、u＝10%）と Q（5人中2人、u＝80%）
    a, b = SHAPES["base"]
    sP = rng.beta(a + 4, b + 1, 200_000) * 0.10
    sQ = rng.beta(a + 2, b + 3, 200_000) * 0.80
    pair = {"P_test": "5人中4人", "P_usage_pct": 10.0, "Q_test": "5人中2人", "Q_usage_pct": 80.0,
            "P_population_mean_pct": r(sP.mean() * 100, 2), "Q_population_mean_pct": r(sQ.mean() * 100, 2),
            "Q_larger_pct": r((sQ > sP).mean() * 100, 2)}

    # ③ 12個の問題の、いちばんの問題が当たるか
    rrows = []
    for sh in ("base", "middle"):
        a, b = SHAPES[sh]
        for key, (lo, hi) in URANGES.items():
            s = rng.beta(a, b, (REPS, NRANK))
            k = rng.binomial(NP, s)
            u = np.exp(rng.uniform(np.log(lo), np.log(hi), (REPS, NRANK))) if lo < hi else np.ones((REPS, NRANK))
            pop = u * s
            true_top = pop.argmax(1)
            # テストの1位：人数のいちばん多い問題。同じ人数ならでたらめに1つ
            tie = rng.random((REPS, NRANK)) * 1e-3
            test_top = (k + tie).argmax(1)
            hit = (test_top == true_top).mean()
            idx = np.arange(REPS)
            pop_rank_of_test_top = (pop > pop[idx, test_top][:, None]).sum(1) + 1
            ratio = pop[idx, test_top] / pop[idx, true_top]
            rrows.append({"shape": sh, "usage_range": key, "usage_label": URANGE_LABEL[key],
                          "test_top_is_true_top_pct": r(hit * 100, 2),
                          "test_top_true_rank_mean": r(pop_rank_of_test_top.mean(), 3),
                          "test_top_true_rank_median": r(np.median(pop_rank_of_test_top), 1),
                          "test_top_pop_over_true_top_mean_pct": r(ratio.mean() * 100, 2),
                          "test_top_stumbled_mean": r(k[idx, test_top].mean(), 3)})
    rk = pd.DataFrame(rrows)
    rk.to_csv(RES / "ranking.csv", index=False)

    base4 = kd[(kd["shape"] == "base") & (kd["stumbled_of_5"] == 4)].iloc[0]
    main_json = {
        "setting": {"people": NP, "problems": NPROB, "shapes": SHAPES, "usages": US,
                    "ranking_problems": NRANK, "ranking_reps": REPS},
        "base_4of5": {"share_of_problems_pct": base4["share_of_problems_pct"],
                      "true_s_mean_pct": base4["true_s_mean_pct"],
                      "true_s_p10_pct": base4["true_s_p10_pct"], "true_s_p90_pct": base4["true_s_p90_pct"],
                      "formula_mean_pct": base4["formula_mean_pct"]},
        "4of5_true_s_mean_range_pct_over_shapes": [r(kd[kd["stumbled_of_5"] == 4]["true_s_mean_pct"].min(), 2),
                                                   r(kd[kd["stumbled_of_5"] == 4]["true_s_mean_pct"].max(), 2)],
        "pair": pair,
        "max_abs_formula_minus_sim_pt": r((kd["true_s_mean_pct"] - kd["formula_mean_pct"]).abs().max(), 2),
    }
    (RES / "a1484_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：5人中4人の問題の本当の s
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.hist(keep["base"] * 100, bins=np.arange(0, 101, 2.5), color=BLUE)
    m = base4["true_s_mean_pct"]
    ax.axvline(m, color=ORANGE, lw=1.5); ax.text(m - 1, ax.get_ylim()[1] * 0.92, f"平均 {m:.2f}%", ha="right", color=ORANGE, fontsize=10)
    ax.axvline(80, color=INK, lw=1, ls="--"); ax.text(81, ax.get_ylim()[1] * 0.92, "5人中4人＝80%", color=INK, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("その操作をした人がつまずく、本当の割合（%）"); ax.set_ylabel("問題の数")
    ax.set_title("5人中4人がつまずいた問題の、本当のつまずく割合")
    save(fig, "a1484_true_s.png", "出典：" + SRC + "。問題20万個から、5人中4人だった問題を取り出した（基本の形）")

    # 図2：u ごとの使う人全体でつまずく割合
    sub = ud[ud["shape"] == "base"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(sub))
    ax.bar(x, sub["population_mean_pct"], color=BLUE, width=0.6)
    ax.errorbar(x, sub["population_mean_pct"],
                yerr=[sub["population_mean_pct"] - sub["population_p10_pct"], sub["population_p90_pct"] - sub["population_mean_pct"]],
                fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, v in enumerate(sub["population_mean_pct"]):
        ax.text(i + 0.33, v, f"{v:.2f}%", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}%" for v in sub["usage_pct"]])
    ax.set_ylim(0, 100)
    ax.set_xlabel("その月にその操作をする人の割合（使う人全体のうち）")
    ax.set_ylabel("使う人全体でつまずく割合（%）")
    ax.set_title("5人中4人の問題でも、使う人全体では操作を使う人の割合で決まる")
    save(fig, "a1484_usage.png", "出典：" + SRC + "\n棒は平均、線は10〜90%の範囲。使う人全体の割合＝操作を使う割合×つまずく割合（置いた式どおり）")

    # 図3：いちばんの問題が当たる割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    keys = list(URANGES)
    x = np.arange(len(keys)); w = 0.36
    for j, (sh, col) in enumerate((("base", BLUE), ("middle", ORANGE))):
        v = [rk[(rk["shape"] == sh) & (rk["usage_range"] == kk)]["test_top_is_true_top_pct"].iloc[0] for kk in keys]
        ax.bar(x + (j - 0.5) * w, v, w, color=col, label=SHAPE_LABEL[sh])
        for i, vv in enumerate(v):
            ax.text(i + (j - 0.5) * w, vv + 1, f"{vv:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([URANGE_LABEL[k] for k in keys])
    ax.set_ylim(0, 100)
    ax.set_xlabel("12個の問題がある操作を、その月に使う人の割合の幅")
    ax.set_ylabel("テストの1位が、使う人全体でも1位だった割合（%）")
    ax.set_title("操作を使う人の割合がばらつくほど、テストの1位は当たりにくくなる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1484_ranking.png", "出典：" + SRC + "。12個の問題を5人で試すことを4,000回")


if __name__ == "__main__":
    main()
