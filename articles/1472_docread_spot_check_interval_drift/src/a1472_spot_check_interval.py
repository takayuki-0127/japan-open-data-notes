"""1472 確かめのぬき取りを100枚に1枚にすると、読み取りの調子が落ちたことに気づくまでに何枚の書類が通るのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1枚120文字。欄の値はすべて架空の品番と数字）を、読み取りの仕組みが1枚ずつ読む。
・ふだんの1文字の読み違えの割合は0.5%。ある1枚から先、調子が落ちて3%になる（基本。確かめで1%・2%・6%）
・紙ごとの読みにくさ h は平均1（右に長い分布。形を決める値2、散らばり0.71）。確かめで「読みにくさの差なし」
・1枚の読み違えの文字数は、120文字×割合×h からの数のばらつき
・ぬき取り：N 枚に1枚（基本 N＝100）を人が全部見て、読み違えの文字数を数える。読み違えが c 文字（基本 c＝3）以上なら「調子が落ちた」と気づく
  ぬき取った書類は人が見るので、その書類の読み違えは直る（残る誤りに入れない）
・調子が落ちた1枚目が、ぬき取りの並びのどこに来るかは等しい確からしさ
数える値：調子が落ちてから気づくまでに通った書類（気づいたぬき取りの1枚の手前まで）、その中のぬき取られなかった書類に残った読み違えの文字数と、読み違えを1つでも含む書類の枚数。
 ふだんの調子で、気づいたつもりになる（空振り）の回数（10,000枚あたり）。
式：ぬき取り1枚で気づく確からしさ p（100万枚を引いて数えた値。読みにくさの差なしでは数のばらつきの式とも照らす）のとき、通る枚数の平均は (N−1)/2＋N×(1−p)/p（読みにくさの差なしの p は数のばらつきの式）。
確かめ：落ちた後の割合4通り × N（10・20・50・100・200・500）× 読みにくさの差（なし・あり）× c（2・3・4）＝144通り、各2,000回（基本の N を変える比べは各4,000回）。
seed 1472
"""
import json
from math import exp, factorial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1472
SRC = "架空の伝票の読み取り（作成者が置いた読み違えの割合・紙の読みにくさ・調子の落ち方からの乱数、seed 1472）"
CH = 120
R0 = 0.005
H_SHAPE = 2.0
REPS = 4000
MAXS = 600   # 1回に用意するぬき取りの数（気づかないまま尽きたら、さらに足す）
NS = [10, 20, 50, 100, 200, 500]
R1S = [0.01, 0.02, 0.03, 0.06]
CS = [2, 3, 4]
BASE = {"r1": 0.03, "N": 100, "c": 3, "het": True}


def r(x, d=3):
    return round(float(x), d) + 0.0


def draw_h(rng, size, het):
    return rng.gamma(H_SHAPE, 1 / H_SHAPE, size) if het else np.ones(size)


def p_detect_formula(lam, c):
    return 1 - sum(exp(-lam) * lam ** j / factorial(j) for j in range(c))


def simulate(rng, r1, N, c, het, reps=REPS, keep=False):
    U = rng.integers(0, N, reps)                      # 落ちた1枚目から、最初のぬき取りまでの枚数
    j = np.full(reps, -1)
    base = 0
    todo = np.arange(reps)
    while len(todo):
        e = rng.poisson(CH * r1 * draw_h(rng, (len(todo), MAXS), het))
        hit = e >= c
        anyhit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        j[todo[anyhit]] = base + first[anyhit]
        todo = todo[~anyhit]; base += MAXS
    passed = U + j * N                                # 気づいたぬき取りの手前まで通った書類
    unchecked = passed - j                            # そのうち、ぬき取られなかった書類
    # 残る誤り：ぬき取られなかった書類ごとの読み違え（読みにくさ込み）。合計を正しい分布から引く
    if het:
        hsum = np.where(unchecked > 0, rng.gamma(np.maximum(unchecked, 1) * H_SHAPE, 1 / H_SHAPE), 0.0)
    else:
        hsum = unchecked.astype(float)
    left_chars = rng.poisson(CH * r1 * hsum)
    p_doc = 1 - (1 + CH * r1 / H_SHAPE) ** (-H_SHAPE) if het else 1 - exp(-CH * r1)
    left_docs = rng.binomial(unchecked, p_doc)
    out = {"passed_mean": r(passed.mean(), 1), "passed_median": r(np.median(passed), 1), "passed_p90": r(np.percentile(passed, 90), 1),
           "share_within_N_pct": r((passed < N).mean() * 100, 2),
           "left_chars_mean": r(left_chars.mean(), 1), "left_chars_p90": r(np.percentile(left_chars, 90), 1),
           "left_docs_mean": r(left_docs.mean(), 1), "checks_until_detect_mean": r((j + 1).mean(), 2)}
    if keep:
        out["_passed"] = passed
        out["_left"] = left_chars
    return out


def false_alarm(rng, c, het, n=2_000_000):
    e = rng.poisson(CH * R0 * draw_h(rng, n, het))
    return float((e >= c).mean())


def main():
    rng = np.random.default_rng(SEED)
    # ぬき取り1枚で気づく確からしさ（大きく引いて数える）
    pdet = {}
    for het in [False, True]:
        for c in CS:
            for rr in [R0] + R1S:
                e = rng.poisson(CH * rr * draw_h(rng, 1_000_000, het))
                pdet[(het, c, rr)] = float((e >= c).mean())
    prow = [{"paper_difference": "あり" if het else "なし", "c_chars": c, "char_error_pct": rr * 100,
             "detect_per_check_pct": r(v * 100, 2),
             "formula_pct": r(p_detect_formula(CH * rr, c) * 100, 2) if not het else ""} for (het, c, rr), v in pdet.items()]
    pd.DataFrame(prow).to_csv(RES / "detect_per_check.csv", index=False)

    # 基本：N を変える
    rows, keep = [], None
    for N in NS:
        o = simulate(rng, BASE["r1"], N, BASE["c"], BASE["het"], keep=(N == BASE["N"]))
        if N == BASE["N"]:
            keep = (o.pop("_passed"), o.pop("_left"))
        p = pdet[(True, BASE["c"], BASE["r1"])]
        rows.append({"every_N": N, **o, "passed_mean_over_N": r(o["passed_mean"] / N, 2), "formula_passed_mean": r((N - 1) / 2 + N * (1 - p) / p, 1),
                     "false_alarms_per_10000_docs": r(10000 / N * pdet[(True, BASE["c"], R0)], 2)})
    ndf = pd.DataFrame(rows)
    ndf.to_csv(RES / "by_interval.csv", index=False)

    # 確かめ 144通り
    grows = []
    for het in [False, True]:
        for c in CS:
            for r1 in R1S:
                for N in NS:
                    o = simulate(rng, r1, N, c, het, reps=2000)
                    p = pdet[(het, c, r1)]
                    grows.append({"paper_difference": "あり" if het else "なし", "c_chars": c, "after_char_error_pct": r1 * 100, "every_N": N,
                                  "detect_per_check_pct": r(p * 100, 2), "passed_mean": o["passed_mean"], "passed_p90": o["passed_p90"],
                                  "formula_passed_mean": r((N - 1) / 2 + N * (1 - p) / p, 1), "passed_mean_over_N": r(o["passed_mean"] / N, 2),
                                  "left_chars_mean": o["left_chars_mean"],
                                  "false_alarms_per_10000_docs": r(10000 / N * pdet[(het, c, R0)], 2)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    passed, left = keep
    pd.DataFrame({"run": np.arange(1, 1001), "docs_passed_before_notice": passed[:1000], "chars_left_wrong": left[:1000]}).to_csv(DATA / "runs_base_first1000.csv", index=False)

    b = ndf[ndf.every_N == BASE["N"]].iloc[0].to_dict()
    res = {"setup": {"normal_char_error_pct": R0 * 100, "after_char_error_pct": BASE["r1"] * 100, "chars_per_doc": CH, "every_N": BASE["N"],
                     "c_chars": BASE["c"], "reps": REPS,
                     "normal_mean_errors_per_doc": r(CH * R0, 2), "after_mean_errors_per_doc": r(CH * BASE["r1"], 2)},
           "detect_per_check_after_pct": r(pdet[(True, 3, 0.03)] * 100, 2), "false_alarm_per_check_pct": r(pdet[(True, 3, R0)] * 100, 2),
           "detect_per_check_after_no_paper_diff_pct": r(pdet[(False, 3, 0.03)] * 100, 2),
           "false_alarm_per_check_no_paper_diff_pct": r(pdet[(False, 3, R0)] * 100, 2),
           "max_abs_gap_detect_vs_formula_no_paper_diff_pt": r(max(abs(v - p_detect_formula(CH * rr, c)) for (het, c, rr), v in pdet.items() if not het) * 100, 2),
           "base": b,
           "grid_range": {"passed_mean_over_N": [r(grid.passed_mean_over_N.min(), 2), r(grid.passed_mean_over_N.max(), 2)],
                          "max_rel_gap_to_formula_pct": r(((grid.passed_mean - grid.formula_passed_mean).abs() / grid.formula_passed_mean).max() * 100, 2),
                          "N100_passed_mean": [r(grid[grid.every_N == 100].passed_mean.min(), 1), r(grid[grid.every_N == 100].passed_mean.max(), 1)]}}
    with open(RES / "a1472_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：基本の通った枚数の分布
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.hist(passed, bins=np.arange(0, 701, 20), color=LIGHT, edgecolor="white")
    top = ax.get_ylim()[1]
    for v, lab, col, yy, ha in [(BASE["N"], f"{BASE['N']}枚", GRAY, 0.97, "right"), (b["passed_mean"], f"平均{b['passed_mean']:.1f}枚", ORANGE, 0.88, "left"),
                                (b["passed_p90"], f"90%点{b['passed_p90']:.0f}枚", BLUE, 0.75, "left")]:
        ax.axvline(v, color=col, lw=1.6)
        ax.text(v + (6 if ha == "left" else -6), top * yy, lab, color=col, fontsize=9.5, ha=ha)
    ax.set_xlim(0, 700)
    ax.set_xlabel("調子が落ちてから気づくまでに通った書類（枚）"); ax.set_ylabel("回数（4,000回のうち）")
    ax.set_title("100枚に1枚のぬき取り：100枚以内に気づいたのは一部", fontsize=12)
    save(fig, "a1472_passed_hist.png", "出典：" + SRC + "。読み違え0.5%→3%、3文字以上で気づく")

    # 図2：N と通った枚数（落ちた後の割合ごと、基本の読みにくさ・c=3）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    g = grid[(grid.paper_difference == "あり") & (grid.c_chars == 3)]
    for r1, col in zip(R1S, [GRAY, GREEN, ORANGE, BLUE]):
        gg = g[g.after_char_error_pct == r1 * 100]
        ax.plot(gg.every_N, gg.passed_mean, "o-", color=col, label=f"落ちた後 {r1*100:.0f}%")
    ax.plot(NS, NS, ":", color=INK, lw=1, label="ぬき取りの間隔と同じ枚数")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("何枚に1枚ぬき取るか"); ax.set_ylabel("気づくまでに通った書類の平均（枚）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("落ち方が小さいほど、間隔の何倍も通る", fontsize=12)
    save(fig, "a1472_interval.png", "出典：" + SRC + "。3文字以上で気づく、各2,000回")

    # 図3：気づく線 c と空振り・通った枚数（N=100、落ちた後3%）
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.8))
    g = grid[(grid.every_N == 100) & (grid.after_char_error_pct == 3.0)]
    for ax, col, ylab in [(axs[0], "passed_mean", "通った書類の平均（枚）"), (axs[1], "false_alarms_per_10000_docs", "ふだんの空振り（1万枚あたり、回）")]:
        x = np.arange(3); wdt = 0.38
        for k, (pdiff, cc) in enumerate([("なし", LIGHT), ("あり", BLUE)]):
            gg = g[g.paper_difference == pdiff]
            ax.bar(x + (k - 0.5) * wdt, gg[col], wdt, color=cc, label=f"紙の読みにくさの差{pdiff}")
            for i, v in enumerate(gg[col]):
                ax.text(x[i] + (k - 0.5) * wdt, v * 1.02 + 0.5, f"{v:.1f}" if col == "passed_mean" else f"{v:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{c}文字以上" for c in CS])
        ax.set_ylabel(ylab); ax.set_ylim(0, g[col].max() * 1.2 + 1)
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("100枚に1枚・落ちた後3%：気づく線を下げると早いが空振りが増える", fontsize=11.5)
    fig.tight_layout()
    save(fig, "a1472_threshold.png", "出典：" + SRC + "。各2,000回")


if __name__ == "__main__":
    main()
