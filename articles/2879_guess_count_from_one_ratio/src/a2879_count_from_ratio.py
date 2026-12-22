"""2879 1回の手がかりで候補が平均何分の1になるかから回数を見込むと、2,000語を当てる回数の本当の平均とどれだけずれるのか？（言葉当て）

共通の場（一覧の種2877）で、見込み＝log(2,000)÷log(2,000÷最初の語のあとに残る平均)＋1 と、数えた回数の平均を比べる。
確かめに、回ごとの残りの候補の数、作り直した40の一覧（種は[2879, 0]〜[2879, 39]）、番号10おきの200語を最初に試した場合を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, play_left, text, field_check, FIELD_EXPECTED,
                    BLOCK, RES, DATA, save, BLUE, GRAY, INK)

NO = 2879
SRC = "出典：作成者が置いた架空のデータ（記事2879）。答えの一覧の乱数の種 2877"
N_LIST = 40


def ci(x):
    """作り直した一覧の値の平均と、その平均の95%の幅、1つの一覧の値の最小・最大"""
    x = np.asarray(x, float); m = float(x.mean()); h = float(1.96 * x.std(ddof=1) / len(x) ** 0.5)
    return {"mean": m, "lo": m - h, "hi": m + h, "min": float(x.min()), "max": float(x.max()), "n_lists": len(x)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def clue_rounds(left, n=BLOCK):
    """毎回同じ割合で減るとしたとき、候補が1語になるまでの手がかりの回数"""
    return float(np.log(n) / np.log(n / left))


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    A = make_field()["words"][:BLOCK]; C = clues(A, A); ml = mean_left(first_split(C)); b = int(ml.argmin())
    c, left = play_left(C, b, trace=True); e = clue_rounds(ml[b])
    out["main"] = {"first_word": text(A[b]), "mean_left": float(ml[b]), "ratio": float(BLOCK / ml[b]), "clue_rounds": e, "estimate": e + 1,
                   "actual_mean": float(c.mean()), "gap": float(c.mean() - e - 1), "gap_pct_of_actual": float(100 * (c.mean() - e - 1) / c.mean()),
                   "gap_without_last_guess": float(c.mean() - e), "answers_over_3": int((c > 3).sum()), "answers_3_or_less": int((c <= 3).sum())}
    rounds = []; prev = float(BLOCK)
    for t, z in enumerate(left):
        k = c > t                                                # その回を試した答え（前の回までに当たっていない答え）
        m = float(z[k].mean())
        rounds.append({"round": t + 1, "answers_tried": int(k.sum()), "hit_this_round": int((c == t + 1).sum()), "mean_left": m,
                       "before": prev, "one_over": prev / m, "formula_left": float(max(BLOCK / (BLOCK / ml[b]) ** (t + 1), 0)),
                       "one_left_pct": float(100 * (z[k] == 1).mean())})
        k2 = c > t + 1                                           # 次の回に進む答えだけの、次の回の前に残っている数
        prev = float(z[k2].mean()) if k2.any() else float("nan")
    out["by_round"] = rounds
    rows = []
    for k in range(N_LIST):
        X = make_field(seed=[NO, k], n_blocks=1)["words"]; cc = clues(X, X); m = mean_left(first_split(cc)); i = int(m.argmin())
        u = play_left(cc, i); g = clue_rounds(m[i])
        rows.append({"list": k, "mean_left": float(m[i]), "ratio": float(BLOCK / m[i]), "estimate": g + 1, "actual_mean": float(u.mean()),
                     "gap": float(u.mean() - g - 1)})
    out["remade_lists"] = {k: ci([r[k] for r in rows]) for k in ("ratio", "estimate", "actual_mean", "gap")}
    out["remade_lists"]["estimate_fewer"] = int(sum(r["gap"] > 0 for r in rows))
    f = []
    for i in range(0, BLOCK, 10):
        a = float(play_left(C, i).mean()); g = clue_rounds(ml[i]) + 1
        f.append({"word_no": i, "mean_left": float(ml[i]), "estimate": g, "actual_mean": a, "gap": a - g})
    g = np.array([r["gap"] for r in f])
    out["every_10th_first_word"] = {"n": len(f), "gap_mean": float(g.mean()), "gap_min": float(g.min()), "gap_max": float(g.max()),
                                    "estimate_fewer": int((g > 0).sum()), "estimate_min": min(r["estimate"] for r in f), "estimate_max": max(r["estimate"] for r in f),
                                    "actual_min": min(r["actual_mean"] for r in f), "actual_max": max(r["actual_mean"] for r in f)}
    with open(RES / "a2879_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    wcsv(RES / "remade_lists.csv", rows); wcsv(DATA / "by_round.csv", rounds); wcsv(DATA / "every_10th_first_word.csv", f)

    M = out["main"]
    # 図1：回ごとの残りの候補
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); T = 5
    t = np.arange(0, T + 1); y = [BLOCK] + [r["mean_left"] for r in rounds[:T]]
    ax.plot(t, y, "o-", color=BLUE, lw=2, label="数えた値（その回を試した答えの平均）")
    ax.plot([0, e], [BLOCK, 1], ":", color=INK, lw=1.6, label=f"見込み：毎回{M['ratio']:.1f}分の1")
    ax.axhline(1, color=GRAY, lw=.8)
    for a, v in zip(t, y):
        ax.text(a + .07, v * 1.25, f"{v:,.0f}語" if a == 0 else f"{v:.3f}語" if a == 1 else f"{v:.2f}語", fontsize=9.5)
    ax.set_yscale("log"); ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"]); ax.minorticks_off()
    ax.set_ylim(.8, 4000); ax.set_xlim(-.1, T + .5)
    ax.set_xticks(t); ax.set_xticklabels(["試す前"] + [f"{i}回目" for i in t[1:]]); ax.set_ylabel("残る候補の数（語、1目盛りで10倍）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("2回目からは、1回目ほどの割合では減らない")
    save(fig, "a2879_left_by_round.png", SRC)

    # 図2：見込みと本当の平均
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.bar(np.arange(1, c.max() + 1), np.bincount(c)[1:], color=BLUE, width=.7)
    for i, v in enumerate(np.bincount(c)[1:]):
        ax.text(i + 1, v + 14, f"{v:,}", ha="center", fontsize=8.5, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
    ax.axvline(M["estimate"], color=INK, ls=":", lw=1.8); ax.axvline(M["actual_mean"], color=INK, lw=1.4)
    ax.text(M["estimate"] - .06, 1010, f"見込み {M['estimate']:.4f}回", ha="right", fontsize=9.5)
    ax.text(M["actual_mean"] + .06, 1010, f"数えた平均 {M['actual_mean']:.3f}回", fontsize=9.5)
    ax.set_ylim(0, 1080); ax.set_xticks(range(1, c.max() + 1)); ax.set_xlabel("当てるまでの回数（当てた1回も数える）"); ax.set_ylabel("答えの数（2,000語のうち）")
    ax.set_title(f"見込みは、数えた平均より{M['gap']:.4f}回少ない")
    save(fig, "a2879_estimate_vs_actual.png", SRC)

    # 図3：一覧を作り直す・最初の語を変える
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.plot([2.8, 4.8], [2.8, 4.8], ":", color=INK, lw=1.4); ax.text(4.28, 4.36, "見込みどおりの線", fontsize=9, ha="right")
    ax.scatter([r["estimate"] for r in f], [r["actual_mean"] for r in f], s=16, color=GRAY, label="主な一覧で、最初の語を変える（200語）")
    ax.scatter([r["estimate"] for r in rows], [r["actual_mean"] for r in rows], s=22, facecolors="none", edgecolors=BLUE, label="作り直した40の一覧（最も減らす語から）")
    ax.scatter([M["estimate"]], [M["actual_mean"]], s=70, color=BLUE, zorder=4, label=f"主な一覧の {M['first_word']}")
    ax.set_xlabel("見込みの回数"); ax.set_ylabel("数えた回数の平均"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_ylim(2.7, 4.9); ax.set_title("見込みは最初の語で3.1〜6.5回に広がるが、\n数えた平均は3.6〜4.0回に収まる", fontsize=12)
    save(fig, "a2879_scatter.png", SRC + "、作り直した一覧の種は 2879 と0〜39の組")


if __name__ == "__main__":
    main()
