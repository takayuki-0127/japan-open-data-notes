"""2887 2回目の手がかりのあとに候補が1語だけ残る割合は、最初の語の選び方でどれだけ違うのか？（言葉当て）

共通の場（場の種2877）の答え2,000語を1つずつ最初に試し、2回目の語は基本の試し方で選ぶ。2回目の手がかりのあとに候補が1語だけの答え
（1回目・2回目で当たった答えも入れる）の割合を数える。確かめは種 [2887, k] で作り直した40の一覧（でたらめな語は番号0〜49の50語の平均）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, letter_score, play_left, field_check, text, q_inv, FIELD_EXPECTED, BLOCK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)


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

N_LISTS, N_RANDOM = 40, 50
SRC = "出典：作成者が置いた架空のデータ（記事2887。共通の場の乱数の種 2877）"


def one_left(C, i):
    """（1語だけの答え、そのうち1回目・2回目で当たった答え）の割合（%）"""
    c, left = play_left(C, i, trace=True); hit = c <= 2
    return float(((left[1] == 1) | (c == 1)).mean() * 100), float(hit.mean() * 100)


def setup(X):
    C = clues(X, X); ml = mean_left(first_split(C)); return C, ml, int(ml.argmin()), int(letter_score(X, X).argmax())


def main():
    t0 = time.time(); out = start()
    A = make_field()["words"][:BLOCK]; C, ml, B, Q = setup(A)
    a = np.array([one_left(C, i) for i in range(BLOCK)]); p, h = a[:, 0], a[:, 1]; print("2,000語", round(time.time() - t0, 1), flush=True)

    def info(i):
        return {"word": text(A[i]), "no": int(i), "one_left_pct": float(p[i]), "answers": int(round(p[i] * BLOCK / 100)), "hit_by_two_pct": float(h[i]), "one_left_not_hit_pct": float(p[i] - h[i]),
                "left_after_first": float(ml[i]), "rank_one_left": int((p > p[i]).sum() + 1), "rank_left": int((ml < ml[i]).sum() + 1)}

    out["main"] = {"reduce_word": info(B), "letters_word": info(Q), "lowest": info(int(p.argmin())), "highest": info(int(p.argmax())),
                   "words_at_lowest": int((p == p.min()).sum()), "words_at_highest": int((p == p.max()).sum()),
                   "all_words": {"mean": float(p.mean()), "q10": float(q_inv(p, .1)), "q50": float(q_inv(p, .5)), "q90": float(q_inv(p, .9)), "hit_by_two_mean": float(h.mean())},
                   "reduce_minus_letters": float(p[B] - p[Q]), "reduce_minus_all_mean": float(p[B] - p.mean()), "highest_minus_lowest": float(p.max() - p.min()),
                   "corr_with_left_after_first": float(np.corrcoef(p, ml)[0, 1])}
    rows = []
    for k in range(N_LISTS):
        X = make_field(seed=[2887, k], n_blocks=1)["words"]; cc, _, b, q = setup(X)
        rows.append((k, int(b == q), one_left(cc, b)[0], one_left(cc, q)[0], float(np.mean([one_left(cc, i)[0] for i in range(N_RANDOM)]))))
    R = np.array(rows, dtype=float); D, E = np.round(R[:, 2] - R[:, 3], 9), R[:, 2] - R[:, 4]
    out["remade"] = {"lists": N_LISTS, "same_first_word_lists": int(R[:, 1].sum()), "reduce": band(R[:, 2]), "letters": band(R[:, 3]), "random50": band(R[:, 4]), "reduce_minus_letters": band(D), "reduce_minus_random": band(E)}
    dump("a2887_main.json", out)
    wcsv(RES / "remade_lists.csv", ["list", "same_first_word", "reduce_pct", "letters_pct", "random50_pct"], rows)
    wcsv(DATA / "first_words.csv", ["no", "one_left_pct", "hit_by_two_pct", "mean_left_after_first"], [(i, p[i], h[i], ml[i]) for i in range(BLOCK)])
    print("remade", round(time.time() - t0, 1), flush=True)

    # ---- 図1：2,000通りの散らばり ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); n, _, _ = ax.hist(p, bins=np.arange(10, 37.5, 1), color=GRAY, alpha=.75, rwidth=.92); top = n.max()
    for x, col, ls, lab, y, ha, dx in ((p.mean(), INK, ":", f"2,000語の平均\n{p.mean():.3f}%", 1.17, "right", -.25), (p[Q], ORANGE, "-", f"文字の多い{text(A[Q])}\n{p[Q]:.1f}%", 1.17, "left", .25), (p[B], BLUE, "-", f"最も減らす{text(A[B])}\n{p[B]:.1f}%", .8, "left", .25)):
        ax.plot([x, x], [0, top * y], color=col, ls=ls, lw=2); ax.text(x + dx, top * y, lab, color=INK, fontsize=9.5, va="top", ha=ha)
    ax.set_ylim(0, top * 1.22); ax.set_xlim(9, 40); ax.set_xlabel("2回目の手がかりのあとに候補が1語だけの答えの割合（%）"); ax.set_ylabel("最初の語の数（2,000語のうち）"); ax.set_title("最初の語で、候補が1語に決まる割合は大きく違う")
    save(fig, "a2887_all_first_words.png", SRC + "。1回目・2回目で当たった答えも入れる")

    # ---- 図2：1回目のあとの残りとの関係 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); ax.scatter(ml, p, s=9, color=GRAY, alpha=.45, lw=0, label="最初の語2,000通り"); w = int(p.argmax())
    ax.scatter(ml[B], p[B], s=62, color=BLUE, marker="D", edgecolor="white", zorder=5, label=f"{text(A[B])}：最も減らす"); ax.scatter(ml[Q], p[Q], s=62, color=ORANGE, marker="o", edgecolor="white", zorder=5, label=f"{text(A[Q])}：文字の多い語")
    ax.scatter(ml[w], p[w], s=62, color="white", marker="^", edgecolor=INK, lw=1.3, zorder=5, label=f"{text(A[w])}：割合がいちばん高い")
    ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400, 700]); ax.set_xticklabels(["50", "100", "200", "400", "700"]); ax.minorticks_off(); ax.set_ylim(0, 40)
    ax.set_xlabel("1回目の手がかりのあとに残る候補の平均（語。目盛りは倍々の幅）"); ax.set_ylabel("2回目のあとに1語だけの答えの割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("1回目で多く減らす語ほど高いが、順は同じではない")
    save(fig, "a2887_vs_left.png", SRC)

    # ---- 図3：作り直した一覧 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); o = np.argsort(R[:, 2], kind="stable"); x = np.arange(N_LISTS)
    ax.scatter(x, R[o, 4], color=GRAY, s=26, label="でたらめな50語の平均"); ax.scatter(x, R[o, 3], facecolor="white", edgecolor=ORANGE, lw=1.8, s=46, label="文字の多い語", zorder=3); ax.scatter(x, R[o, 2], color=BLUE, s=20, label="最も減らす語", zorder=4)
    ax.set_ylim(0, 42); ax.set_xticks([]); ax.set_xlabel("作り直した40の一覧（最も減らす語の割合の低い順）"); ax.set_ylabel("2回目のあとに1語だけの答えの割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower center"); ax.set_title("一覧を作り直しても、でたらめな語よりは高い")
    save(fig, "a2887_remade.png", "出典：作成者が置いた架空のデータ（記事2887。一覧を作り直した乱数の種 [2887, 0]〜[2887, 39]）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
