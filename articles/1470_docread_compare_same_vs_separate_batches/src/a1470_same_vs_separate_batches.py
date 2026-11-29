"""1470 2つの読み取りの仕組みを、別々の書類の束で測るのと同じ束で測るのとで、どちらが良いかの答えはどれだけ入れかわるのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1枚120文字。品番・数量・金額などの欄の値はすべて架空の品番と数字）。
・書類は「束」（受け付けた日ごとのまとまり）で届く。束ごとの読みにくさ b は、平均の対数が0・対数の散らばり σ_b（基本0.5）で置く
・束の中の1枚ごとの読みにくさ h は、平均1・散らばり0.71（右に長い分布。形を決める値2）
・仕組み s の1文字の読み違えの割合は r_s × b × h。仕組みXは r＝1.0%、仕組みYは r＝0.9%（本当はYが1割少ない）
・1枚の読み違えの数は、その割合と120文字からの数のばらつき（どちらの仕組みも、同じ紙の読みにくさの上で別々に起きる）
くらべ方：
 ①別々の束：Xは k 束、Yはそれとは別の k 束で測る（例：Xは先月の書類、Yは今月の書類）
 ②同じ束：XとYを、同じ k 束で測る
 それぞれ、読み違えの文字数÷読んだ文字数の小さい方を「良い」とする。1束は200枚。
 20,000回くり返し、Yが良いという本当の答えと逆（Xが良い）になった割合を数える。同じ値は半分ずつ数える。
 「入れかわり」：①でXとYに使った束のうち、Xの束で②を行ったときと答えが違った割合
確かめ：本当の差（Yが5%・10%・20%少ない）× σ_b（0.2・0.5・0.8）× 1束の枚数（50・200・1,000）の27通り、k＝1、各20,000回。
式：1束の枚数が多いとき、①でXを選んでしまう割合は、2つの束の読みにくさの比が本当の差を上回る確からしさ（束の読みにくさの置き方からの式）。
seed 1470
"""
import json
from math import erf, sqrt, log
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1470
SRC = "架空の伝票の束（作成者が置いた束と紙の読みにくさ・読み違えの割合からの乱数、seed 1470）"
CH = 120
H_SHAPE = 2.0
RX = 0.010
TRIALS = 20000
KS = [1, 2, 5, 10, 20]
BASE = {"diff": 0.10, "sb": 0.5, "n": 200}


def r(x, d=3):
    return round(float(x), d) + 0.0


def batches(rng, size, sb, n):
    """束の読みにくさ b と、束の中の読みにくさの合計 Σh"""
    b = np.exp(rng.normal(0, sb, size))
    hs = rng.gamma(H_SHAPE * n, 1 / H_SHAPE, size)
    return b, hs


def errs(rng, rate, b, hs):
    return rng.poisson(CH * rate * b * hs)


def wrong(x_rate, y_rate):
    return np.where(x_rate < y_rate, 1.0, np.where(x_rate == y_rate, 0.5, 0.0))


def simulate(rng, diff, sb, n, k, trials=TRIALS, keep=False):
    ry = RX * (1 - diff)
    bA, hA = batches(rng, (trials, k), sb, n)   # Xの束（②ではXとYの両方）
    bB, hB = batches(rng, (trials, k), sb, n)   # ①でYに使う別の束
    chars_A = CH * n * k
    xA = errs(rng, RX, bA, hA).sum(axis=1) / chars_A
    yA = errs(rng, ry, bA, hA).sum(axis=1) / chars_A      # ②同じ束
    yB = errs(rng, ry, bB, hB).sum(axis=1) / chars_A      # ①別々の束
    w_sep, w_same = wrong(xA, yB), wrong(xA, yA)
    pick_sep, pick_same = xA < yB, xA < yA
    out = {"wrong_separate_pct": r(w_sep.mean() * 100, 2), "wrong_same_pct": r(w_same.mean() * 100, 2),
           "disagree_pct": r((pick_sep != pick_same).mean() * 100, 2),
           "ratio_separate_p5": r(np.percentile(yB / xA, 5)), "ratio_separate_p95": r(np.percentile(yB / xA, 95)),
           "ratio_same_p5": r(np.percentile(yA / xA, 5)), "ratio_same_p95": r(np.percentile(yA / xA, 95))}
    if keep:
        out["_detail"] = (bA[:, 0], bB[:, 0], xA, yA, yB)
    return out


def formula_sep(diff, sb):
    z = log(1 / (1 - diff)) / (sb * sqrt(2))
    return 0.5 * (1 - erf(z / sqrt(2)))


def main():
    rng = np.random.default_rng(SEED)
    # 基本：k を変える
    rows, detail = [], None
    for k in KS:
        o = simulate(rng, BASE["diff"], BASE["sb"], BASE["n"], k, keep=(k == 1))
        if k == 1:
            detail = o.pop("_detail")
        rows.append({"batches_each": k, "docs_each": k * BASE["n"], **o})
    kdf = pd.DataFrame(rows)
    kdf.to_csv(RES / "by_batches.csv", index=False)

    # ②同じ束1つと同じくらいになる①の束の数（k を細かく）
    fine = []
    for k in [40, 80, 160]:
        o = simulate(rng, BASE["diff"], BASE["sb"], BASE["n"], k, trials=5000)
        fine.append({"batches_each": k, "docs_each": k * BASE["n"], "wrong_separate_pct": o["wrong_separate_pct"], "wrong_same_pct": o["wrong_same_pct"]})
    pd.DataFrame(fine).to_csv(RES / "separate_many_batches.csv", index=False)

    # 束の読みにくさの差がないとき（σ_b＝0）の物差し
    o0 = simulate(rng, BASE["diff"], 0.0, BASE["n"], 1)

    # 確かめ 27通り
    grows = []
    for diff in [0.05, 0.10, 0.20]:
        for sb in [0.2, 0.5, 0.8]:
            for n in [50, 200, 1000]:
                o = simulate(rng, diff, sb, n, 1)
                grows.append({"true_diff_pct": int(diff * 100), "batch_sd_log": sb, "docs_per_batch": n,
                              "wrong_separate_pct": o["wrong_separate_pct"], "wrong_same_pct": o["wrong_same_pct"],
                              "disagree_pct": o["disagree_pct"], "formula_separate_large_n_pct": r(formula_sep(diff, sb) * 100, 2)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    # データ：基本・k=1 の最初の1,000回
    bA, bB, xA, yA, yB = detail
    m = 1000
    pd.DataFrame({"trial": np.arange(1, m + 1), "x_batch_difficulty": np.round(bA[:m], 4), "other_batch_difficulty": np.round(bB[:m], 4),
                  "x_error_pct": np.round(xA[:m] * 100, 4), "y_same_batch_error_pct": np.round(yA[:m] * 100, 4),
                  "y_other_batch_error_pct": np.round(yB[:m] * 100, 4)}).to_csv(DATA / "trials_k1_first1000.csv", index=False)

    base_row = rows[0]
    res = {"setup": {"x_char_error_pct": RX * 100, "y_char_error_pct": r(RX * (1 - BASE["diff"]) * 100, 3), "chars_per_doc": CH,
                     "docs_per_batch": BASE["n"], "batch_sd_log": BASE["sb"], "trials": TRIALS},
           "k1": base_row, "formula_separate_large_n_pct": r(formula_sep(BASE["diff"], BASE["sb"]) * 100, 2),
           "no_batch_difference": {"wrong_separate_pct": o0["wrong_separate_pct"], "wrong_same_pct": o0["wrong_same_pct"]},
           "difficulty_ratio_share_above_true_gap_pct": r(((bB / bA) > 1 / (1 - BASE["diff"])).mean() * 100, 2),
           "grid_range": {"wrong_separate_pct": [r(grid.wrong_separate_pct.min(), 2), r(grid.wrong_separate_pct.max(), 2)],
                          "wrong_same_pct": [r(grid.wrong_same_pct.min(), 2), r(grid.wrong_same_pct.max(), 2)],
                          "disagree_pct": [r(grid.disagree_pct.min(), 2), r(grid.disagree_pct.max(), 2)],
                          "max_abs_gap_separate_vs_formula_n1000": r((grid[grid.docs_per_batch == 1000].wrong_separate_pct - grid[grid.docs_per_batch == 1000].formula_separate_large_n_pct).abs().max(), 2),
                          "separate_minus_same_min": r((grid.wrong_separate_pct - grid.wrong_same_pct).min(), 2)}}
    with open(RES / "a1470_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：束の数ごとの、答えが逆になった割合
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    x = np.arange(len(KS)); wdt = 0.38
    ax.bar(x - wdt / 2, kdf.wrong_separate_pct, wdt, color=ORANGE, label="①別々の束で測る")
    ax.bar(x + wdt / 2, kdf.wrong_same_pct, wdt, color=BLUE, label="②同じ束で測る")
    for i in range(len(KS)):
        ax.text(x[i] - wdt / 2, kdf.wrong_separate_pct[i] + 0.8, f"{kdf.wrong_separate_pct[i]:.2f}%", ha="center", fontsize=8.5)
        ax.text(x[i] + wdt / 2, kdf.wrong_same_pct[i] + 0.8, f"{kdf.wrong_same_pct[i]:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}束ずつ\n（{k*BASE['n']:,}枚）" for k in KS])
    ax.set_ylim(0, 55); ax.set_ylabel("本当は悪い方（X）を選んだ割合（%）")
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("本当はYの読み違えが1割少ない。束の選び方で答えの外れ方が変わる", fontsize=11.5)
    save(fig, "a1470_wrong.png", "出典：" + SRC + "。各20,000回")

    # 図2：束の読みにくさの比と、測った比
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    m = 3000
    ax.scatter(bB[:m] / bA[:m], yB[:m] / xA[:m], s=5, color=ORANGE, alpha=0.35, label="①別々の束")
    ax.scatter(bB[:m] / bA[:m], yA[:m] / xA[:m], s=5, color=BLUE, alpha=0.35, label="②同じ束")
    ax.axhline(1, color=INK, lw=0.8, label="1（これより上は「Xが良い」と出る）")
    ax.axhline(1 - BASE["diff"], color=GRAY, lw=1.0, ls="--", label="本当の比 0.9")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Yに使った別の束の読みにくさ ÷ Xの束の読みにくさ（作成者が置いた値）")
    ax.set_ylabel("Yの読み違えの割合 ÷ Xの割合（測った値）")
    ax.legend(frameon=False, fontsize=9, markerscale=3, loc="upper left")
    ax.set_title("別々の束では、測った比は束の読みにくさの比についていく", fontsize=12)
    save(fig, "a1470_scatter.png", "出典：" + SRC + "。1束200枚ずつ・最初の3,000回")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    lab = [f"差{d}%\n散らばり{s}" for d in [5, 10, 20] for s in [0.2, 0.5, 0.8]]
    xx = np.arange(9)
    for n, mk in zip([50, 200, 1000], ["o", "s", "^"]):
        g = grid[grid.docs_per_batch == n]
        ax.plot(xx, g.wrong_separate_pct, mk, color=ORANGE, ms=6, label=f"①別々（1束{n:,}枚）")
        ax.plot(xx, g.wrong_same_pct, mk, color=BLUE, ms=6, label=f"②同じ（1束{n:,}枚）")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_xlabel("本当の差（Yが何%少ないか）と、束どうしの読みにくさの散らばり（対数）")
    ax.set_ylim(0, 64); ax.set_ylabel("本当は悪い方を選んだ割合（%）")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.set_title("27通り：同じ束は束どうしの散らばりでほぼ動かず、別々の束は21.88〜48.76%", fontsize=11)
    save(fig, "a1470_grid.png", "出典：" + SRC + "。1束ずつ、各20,000回")


if __name__ == "__main__":
    main()
