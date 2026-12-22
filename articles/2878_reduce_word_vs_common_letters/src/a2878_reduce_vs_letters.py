"""2878 候補を平均で最も減らす最初の語と、よく出る文字の多い最初の語とで、当てるまでの回数の平均はどれだけ違うのか？（言葉当て）

共通の場（一覧の種2877）の答え2,000語の全部を、2つの最初の語から同じ試し方（2回目からは残った候補から選ぶ）で当て、回数の平均を比べる。
確かめに、作り直した60の一覧（種は[2878, 0]〜[2878, 59]）、2回目からも文字の多い候補を選ぶ決まり、番号10おきの200語を最初に試した値を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, letter_score, play_left, text, field_check, FIELD_EXPECTED, q_inv,
                    BLOCK, LIMIT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO = 2878
SRC = "出典：作成者が置いた架空のデータ（記事2878）。答えの一覧の乱数の種 2877"
N_LIST = 60


def ci(x):
    """作り直した一覧の値の平均と、その平均の95%の幅、1つの一覧の値の最小・最大"""
    x = np.asarray(x, float); m = float(x.mean()); h = float(1.96 * x.std(ddof=1) / len(x) ** 0.5)
    return {"mean": m, "lo": m - h, "hi": m + h, "min": float(x.min()), "max": float(x.max()), "n_lists": len(x)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def setup(A):
    C = clues(A, A); ml = mean_left(first_split(C)); sc = letter_score(A, A)
    return C, ml, sc, int(ml.argmin()), int(sc.argmax())


def summ(c):
    return {"total": int(c.sum()), "mean": float(c.mean()), "over6": int((c > LIMIT).sum()), "longest": int(c.max())}


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    A = make_field()["words"][:BLOCK]; C, ml, sc, b, q = setup(A)
    x, y, z = play_left(C, b), play_left(C, q), play_left(C, q, choose="letters", score=sc)
    out["main"] = {
        "reduce": {"word": text(A[b]), "no": b, "mean_left": float(ml[b]), "letter_score": int(sc[b]), **summ(x)},
        "letters": {"word": text(A[q]), "no": q, "mean_left": float(ml[q]), "letter_score": int(sc[q]), **summ(y)},
        "diff_mean": float(y.mean() - x.mean()), "diff_total": int(y.sum() - x.sum()),
        "answers_letters_more": int((y > x).sum()), "answers_same": int((y == x).sum()), "answers_letters_fewer": int((y < x).sum()),
        "letters_every_time": {**summ(z), "diff_mean": float(z.mean() - x.mean())}}
    rnd = np.array([play_left(C, i).mean() for i in range(0, BLOCK, 10)])
    out["every_10th_first_word"] = {"n": len(rnd), "mean": float(rnd.mean()), "min": float(rnd.min()), "max": float(rnd.max()),
                                    "q10": float(q_inv(rnd, .1)), "q50": float(q_inv(rnd, .5)), "q90": float(q_inv(rnd, .9)),
                                    "fewer_than_reduce": int((rnd < x.mean()).sum()), "fewer_than_letters": int((rnd < y.mean()).sum())}
    rows = []
    for k in range(N_LIST):
        X = make_field(seed=[NO, k], n_blocks=1)["words"]; cc, m, s, i, j = setup(X)
        u, v, w = play_left(cc, i), play_left(cc, j), play_left(cc, j, choose="letters", score=s)
        rows.append({"list": k, "same_word": int(i == j), "reduce_total": int(u.sum()), "letters_total": int(v.sum()),
                     "every_total": int(w.sum()), "reduce_mean": float(u.mean()), "letters_mean": float(v.mean()),
                     "every_mean": float(w.mean()), "diff": float((v.sum() - u.sum()) / BLOCK), "diff_every": float((w.sum() - u.sum()) / BLOCK)})
    d = np.array([r["diff"] for r in rows]); same = np.array([r["same_word"] for r in rows]) == 1
    out["remade_lists"] = {**{k: ci([r[k] for r in rows]) for k in ("reduce_mean", "letters_mean", "every_mean", "diff", "diff_every")},
                           "letters_more": int((d > 0).sum()), "same_word": int(same.sum()), "zero_but_other_word": int(((d == 0) & ~same).sum()),
                           "letters_fewer": int((d < 0).sum()), "diff_q10": float(q_inv(d, .1)), "diff_q90": float(q_inv(d, .9)),
                           "every_more": int(sum(r["diff_every"] > 0 for r in rows))}
    with open(RES / "a2878_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "remade_lists.csv", rows)
    K = int(max(x.max(), y.max(), z.max()))
    dist = [{"guesses": t, "reduce_first": int((x == t).sum()), "letters_first": int((y == t).sum()), "letters_every_time": int((z == t).sum())}
            for t in range(1, K + 1)]
    wcsv(DATA / "guess_counts.csv", dist)
    wcsv(DATA / "every_10th_first_word.csv", [{"word_no": 10 * i, "mean_guesses": float(v)} for i, v in enumerate(rnd)])

    M, L = out["main"], out["remade_lists"]
    # 図1：回数の分布
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); t = np.arange(1, K + 1)
    for o, key, col, lab in ((-.2, "reduce_first", BLUE, f"最も減らす語 {M['reduce']['word']}（平均{M['reduce']['mean']:.3f}回）"),
                             (.2, "letters_first", ORANGE, f"文字の多い語 {M['letters']['word']}（平均{M['letters']['mean']:.2f}回）")):
        v = [r[key] for r in dist]; ax.bar(t + o, v, width=.38, color=col, label=lab)
        for a, h in zip(t + o, v):
            if h:
                ax.text(a, h + 10, f"{h:,}", ha="center", fontsize=8)
    ax.set_xticks(t); ax.set_ylim(0, 1000); ax.set_xlabel("当てるまでの回数（当てた1回も数える）"); ax.set_ylabel("答えの数（2,000語のうち）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("最初の語だけを変えたときの、当てるまでの回数")
    save(fig, "a2878_guess_counts.png", SRC)

    # 図2：作り直した60の一覧の差
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); o = np.argsort(d, kind="stable"); n = np.arange(1, N_LIST + 1)
    col = np.where(d[o] > 0, ORANGE, np.where(d[o] < 0, BLUE, GRAY))
    ax.axhspan(L["diff"]["lo"], L["diff"]["hi"], color=GRAY, alpha=.3, lw=0)
    ax.axhline(0, color=INK, lw=.8); ax.axhline(M["diff_mean"], color=INK, ls=":", lw=1.4)
    ax.scatter(n, d[o], c=col, s=26, zorder=3)
    for c, lab in ((ORANGE, f"文字の多い語が多くかかる（{L['letters_more']}）"), (GRAY, f"2つが同じ語で差0（{L['same_word']}）"),
                   (BLUE, f"逆に、最も減らす語が多くかかる（{L['letters_fewer']}）")):
        ax.scatter([], [], c=c, s=26, label=lab)
    ax.text(N_LIST + 1, M["diff_mean"] - .003, f"主な一覧 {M['diff_mean']:.3f}", fontsize=9, va="top", ha="right")
    ax.text(1, L["diff"]["hi"] + .003, f"60の平均 {L['diff']['mean']:.4f}（帯は平均の95%の幅）", fontsize=9)
    ax.set_xlabel("作り直した一覧（差の小さい順）"); ax.set_ylabel("回数の平均の差（文字の多い語−最も減らす語）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_ylim(-.04, .14)
    ax.set_title("差は小さく、一覧によっては逆になる")
    save(fig, "a2878_diff_by_list.png", SRC + "、作り直した一覧の種は 2878 と0〜59の組")

    # 図3：最初の語だけの違いと、毎回の選び方の違い
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    R = out["every_10th_first_word"]
    ax.hist(rnd, bins=np.arange(3.5, 4.11, .025), color=GRAY, label="番号10おきの200語を最初に試す（2回目からは最も減らす候補）")
    ax.vlines(M["reduce"]["mean"], 0, 27, color=BLUE, lw=2, label=f"{M['reduce']['word']} から、毎回最も減らす候補（{M['reduce']['mean']:.3f}回）")
    ax.vlines(M["letters"]["mean"], 0, 27, color=ORANGE, lw=2, label=f"{M['letters']['word']} から、2回目からは最も減らす候補（{M['letters']['mean']:.2f}回）")
    ax.vlines(M["letters_every_time"]["mean"], 0, 27, color=ORANGE, lw=2, ls="--", label=f"毎回、文字の多い候補（{M['letters_every_time']['mean']:.3f}回）")
    ax.set_ylim(0, 45); ax.set_yticks(range(0, 26, 5)); ax.set_xlabel("当てるまでの回数の平均（答え2,000語）"); ax.set_ylabel("最初に試した語の数")
    ax.legend(frameon=False, fontsize=8.8, loc="upper right"); ax.set_title("毎回の選び方を変えた差は、最初の語だけの差より大きい")
    save(fig, "a2878_first_word_vs_every_time.png", SRC, y=-.07)


if __name__ == "__main__":
    main()
