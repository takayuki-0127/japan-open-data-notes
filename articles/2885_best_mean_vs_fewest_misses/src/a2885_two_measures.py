"""2885 平均の回数がいちばん少ない最初の語と、6回で当てられない答えがいちばん少ない最初の語は、同じ語になるのか？（言葉当て）

共通の場（場の種2877）の答え2,000語を1つずつ最初に試し、2回目からは基本の試し方（残った候補の中から、次の手がかりのあとに残る候補の
平均がいちばん少ない語）で当てる。最初の語ごとに、回数の平均と、7回以上かかる答えの数を出す。
確かめは種 [2885, k] で作り直した20の一覧（最初に試すのは番号0〜299の300語）と、そのうち k＝0・1・2 の3つの一覧（2,000語全部）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, play_left, field_check, text, q_inv, FIELD_EXPECTED, BLOCK, LIMIT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK)


def band(x):
    """一覧を作り直した値の、平均・平均の95%の幅（平均±1.96×標準偏差÷√一覧の数）・最小・最大"""
    x = np.asarray(x, dtype=float); m = x.mean(); h = 1.96 * x.std(ddof=1) / len(x) ** 0.5
    return {"n": len(x), "mean": float(m), "lo": float(m - h), "hi": float(m + h), "min": float(x.min()), "max": float(x.max()),
            "positive": int((x > 0).sum()), "zero": int((x == 0).sum()), "negative": int((x < 0).sum())}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + "\n")


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = field_check(); ok = got == FIELD_EXPECTED
    if not ok:
        raise SystemExit("共通の場の確かめの値が合わない")
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}

N_LISTS, N_FULL, N_TRY = 20, 3, 300
SRC = "出典：作成者が置いた架空のデータ（記事2885。共通の場の乱数の種 2877）"


def all_first(C, n):
    """番号0〜n−1の語をそれぞれ最初に試したときの、回数の平均と7回以上の答えの数"""
    m = np.zeros(n); f = np.zeros(n, dtype=int)
    for i in range(n):
        c = play_left(C, i); m[i] = c.mean(); f[i] = (c > LIMIT).sum()
    return m, f


def two_best(m, f):
    """平均がいちばん少ない語（同じなら番号の小さい語）と、当てられない答えがいちばん少ない語の全部、その中で平均がいちばん少ない語"""
    b = int(m.argmin()); k = np.flatnonzero(f == f.min()); return b, k, int(k[m[k].argmin()])


def remade(k, n):
    X = make_field(seed=[2885, k], n_blocks=1)["words"]; m, f = all_first(clues(X, X), n); b, ks, j = two_best(m, f)
    return {"list": k, "tried_first_words": n, "same_word": int(bool((m[ks] == m.min()).any())), "best_mean": float(m[b]), "best_mean_misses": int(f[b]),
            "fewest_misses": int(f.min()), "fewest_words": len(ks), "fewest_mean": float(m[j]),
            "extra_misses": int(f[b] - f.min()), "extra_mean": float(m[j] - m[b])}


def main():
    t0 = time.time(); out = start()
    A = make_field()["words"][:BLOCK]; C = clues(A, A); ml = mean_left(first_split(C)); B = int(ml.argmin())
    m, f = all_first(C, BLOCK); print("2,000語", round(time.time() - t0, 1), flush=True)
    b, ks, j = two_best(m, f)

    def info(i):
        c = play_left(C, i)
        return {"word": text(A[i]), "no": int(i), "mean": float(m[i]), "total": int(c.sum()), "misses": int(f[i]), "left_after_first": float(ml[i]),
                "rank_mean": int((m < m[i]).sum() + 1), "rank_misses": int((f < f[i]).sum() + 1), "rank_left": int((ml < ml[i]).sum() + 1),
                "counts_0_to_max": np.bincount(c).tolist()}

    out["main"] = {
        "best_mean_word": info(b), "fewest_misses_words": [info(int(i)) for i in ks], "fewest_misses_chosen": text(A[j]), "base_first_word": info(B),
        "same_word": bool(b in ks),
        "misses_all": {"min": int(f.min()), "q50": int(q_inv(f, .5)), "max": int(f.max())}, "mean_all": {"min": float(m.min()), "q50": float(q_inv(m, .5)), "max": float(m.max())},
        "corr_mean_misses": float(np.corrcoef(m, f)[0, 1]),
        "words_within_1_of_fewest": int((f <= f.min() + 1).sum()), "words_within_3_of_fewest": int((f <= f.min() + 3).sum()),
        "words_beating_best_mean_word_on_misses": int((f < f[b]).sum())}
    L = [remade(k, N_TRY) for k in range(N_LISTS)]; print("300語", round(time.time() - t0, 1), flush=True)
    G = [remade(k, BLOCK) for k in range(N_FULL)]; print("全部", round(time.time() - t0, 1), flush=True)
    out["remade_300"] = {"lists": N_LISTS, "same_word_lists": sum(r["same_word"] for r in L), "extra_misses": band([r["extra_misses"] for r in L]), "extra_mean": band([r["extra_mean"] for r in L])}
    out["remade_all"] = {"lists": N_FULL, "note": "作り直した20の一覧のうち番号0・1・2と同じ一覧", "same_word_lists": sum(r["same_word"] for r in G), "rows": G}
    dump("a2885_main.json", out)
    wcsv(RES / "remade_lists.csv", list(L[0]), [list(r.values()) for r in L + G])
    wcsv(DATA / "first_words.csv", ["no", "mean_guesses", "misses", "mean_left_after_first"], [(i, m[i], f[i], ml[i]) for i in range(BLOCK)])

    # ---- 図1：2,000通りの最初の語 ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.scatter(m, f, s=9, color=GRAY, alpha=.45, lw=0, label="最初の語2,000通り")
    for i, col, mk, lab in ((b, ORANGE, "o", "平均がいちばん少ない"), (j, ORANGE, "s", "当てられない答えがいちばん少ない"), (B, BLUE, "D", "最初の手がかりで最も減らす（基本の最初の語）")):
        ax.scatter(m[i], f[i], s=62, color=col, marker=mk, edgecolor="white", lw=1, zorder=5, label=f"{text(A[i])}：{lab}")
    for i in ks:
        if i != j:
            ax.scatter(m[i], f[i], s=52, facecolor="white", edgecolor=ORANGE, marker="s", lw=1.6, zorder=5, label=f"{text(A[i])}：同じく、いちばん少ない")
    ax.set_xlabel("当てるまでの回数の平均（回）"); ax.set_ylabel("6回で当てられない答え（語、2,000語のうち）"); ax.set_ylim(0, f.max() + 14)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("平均がいちばん少ない語と、当てられない答えがいちばん少ない語は別")
    save(fig, "a2885_two_measures.png", SRC + "。2回目からは基本の試し方")

    # ---- 図2：3つの語の、回数ごとの答えの数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    tr = [(b, ORANGE, ""), (j, "#f7c3aa", "//"), (B, BLUE, "")]
    N = [np.bincount(play_left(C, i), minlength=12) for i, _, _ in tr]; top = max(int(np.flatnonzero(x).max()) for x in N)
    for ax, xs in ((axes[0], range(1, 7)), (axes[1], range(7, top + 1))):
        for q, ((i, col, h), x) in enumerate(zip(tr, N)):
            p = np.array(list(xs)) + (q - 1) * .27; v = x[list(xs)]
            ax.bar(p, v, width=.25, color=col, hatch=h, edgecolor="white", lw=0, label=f"{text(A[i])}（平均{m[i]:.4f}回・当てられない{f[i]}語）")
            for a, z in zip(p, v):
                ax.text(a, z, f"{z}", ha="center", va="bottom", fontsize=7 if ax is axes[0] else 9)
        ax.set_xticks(list(xs)); ax.set_xlabel("当てるまでの回数"); ax.set_ylabel("答えの数（語）")
    axes[0].set_title("6回以内"); axes[1].set_title("7回以上（縦の目盛りは左と別）"); axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.05)
    hs, ls = axes[0].get_legend_handles_labels(); fig.tight_layout(); fig.legend(hs, ls, frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.06))
    save(fig, "a2885_counts.png", SRC, y=-.08)

    # ---- 図3：作り直した一覧 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, yl, tt in ((axes[0], "extra_misses", "多い分（語）", "平均がいちばん少ない語は、\n当てられない答えが多い"), (axes[1], "extra_mean", "多い分（回）", "当てられない答えがいちばん少ない語は、\n平均の回数が多い")):
        ax.bar([r["list"] for r in L], [r[key] for r in L], color=ORANGE, width=.65, label="300語から選ぶ（20の一覧）")
        ax.scatter([r["list"] for r in G], [r[key] for r in G], s=52, facecolor="white", edgecolor=INK, lw=1.4, zorder=5, label="2,000語全部から選ぶ（同じ一覧の0・1・2）")
        ax.set_xticks(range(0, 20, 2)); ax.set_xlabel("作り直した一覧の番号"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=11.5)
        ax.set_ylim(0, max(r[key] for r in L + G) * 1.12)
    axes[0].set_yticks(range(0, 21, 5))
    hs, ls = axes[0].get_legend_handles_labels(); fig.tight_layout(); fig.legend(hs, ls, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.06))
    save(fig, "a2885_remade.png", "出典：作成者が置いた架空のデータ（記事2885。一覧を作り直した乱数の種 [2885, 0]〜[2885, 19]）", y=-.08)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
