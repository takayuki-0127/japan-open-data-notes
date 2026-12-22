"""2877 最初の1語を試したあと、答えの2,000語の候補は平均何語まで減り、いちばん減らない手がかりでは何語残るのか？（言葉当て）

共通の場（一覧の種2877）の答え2,000語について、最初の語を試したときの手がかりごとに残る候補の数を数える。
確かめに、2,000語それぞれを最初に試した値、試してよい10,000語から選んだ場合、作り直した40の一覧（種は[2877, 0]〜[2877, 39]）を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, text, field_check, FIELD_EXPECTED, q_inv, BLOCK, N_LETTERS,
                    RES, DATA, save, BLUE, GRAY, INK)

NO = 2877
SRC = "出典：作成者が置いた架空のデータ（記事2877）。答えの一覧の乱数の種 2877"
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


def words_of(v, w):
    """手がかりの番号を言葉にする"""
    s = np.base_repr(v, 3).zfill(5)
    hit = [f"{i + 1}番目の{text(w[[i]])}は場所も合う" for i in range(5) if s[i] == "2"]
    part = [f"{text(w[[i]])}は文字だけ合う" for i in range(5) if s[i] == "1"]
    return "・".join(hit + part) or "どの文字もない"


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    W = make_field()["words"]; A = W[:BLOCK]
    C = clues(A, A); sp = first_split(C); ml = mean_left(sp); b = int(ml.argmin())
    r = sp[b]; own = r[C[b]]                                   # 答えごとの、残る候補の数
    kinds = int((r > 0).sum()); order = np.argsort(-r, kind="stable")[:kinds]
    top = [{"rank": i + 1, "clue": np.base_repr(int(v), 3).zfill(5), "meaning": words_of(int(v), A[b]), "left": int(r[v]),
            "answers_pct": float(100 * r[v] / BLOCK)} for i, v in enumerate(order)]
    out["main"] = {
        "first_word": text(A[b]), "first_no": b, "mean_left": float(ml[b]), "mean_left_pct": float(100 * ml[b] / BLOCK),
        "sum_squares": int((r.astype(np.int64) ** 2).sum()), "largest_left": int(r.max()), "largest_meaning": top[0]["meaning"],
        "largest_pct_of_answers": top[0]["answers_pct"], "clue_kinds": kinds, "clues_with_one_word": int((r == 1).sum()),
        "mean_over_kinds": float(BLOCK / kinds), "median_left_by_answer": int(q_inv(own, .5)),
        "q10_left_by_answer": int(q_inv(own, .1)), "q90_left_by_answer": int(q_inv(own, .9)),
        "answers_left_over_mean": int((own > ml[b]).sum()), "answers_left_10_or_less": int((own <= 10).sum()),
        "kinds_over_mean": int((r > ml[b]).sum()), "top5_answers": int(r[order[:5]].sum())}

    big = sp.max(1); hi = int(ml.argmax())
    out["all_first_words"] = {
        "mean": float(ml.mean()), "q10": float(q_inv(ml, .1)), "q50": float(q_inv(ml, .5)), "q90": float(q_inv(ml, .9)),
        "worst_word": text(A[hi]), "worst_mean_left": float(ml[hi]), "largest_left_mean": float(big.mean()),
        "largest_left_min": int(big.min()), "words_with_largest_left_below_best": int((big < big[b]).sum())}
    m10 = mean_left(first_split(clues(W, A))); b10 = int(m10.argmin())
    out["from_10000"] = {"first_word": text(W[b10]), "first_no": b10, "mean_left": float(m10[b10]), "same_word": b10 == b}

    rows = []
    for k in range(N_LIST):
        X = make_field(seed=[NO, k], n_blocks=1)["words"]
        s = first_split(clues(X, X)); m = mean_left(s); i = int(m.argmin())
        rows.append({"list": k, "mean_left": float(m[i]), "largest_left": int(s[i].max()), "clue_kinds": int((s[i] > 0).sum()),
                     "all_words_mean_left": float(m.mean())})
    out["remade_lists"] = {k: ci([x[k] for x in rows]) for k in ("mean_left", "largest_left", "clue_kinds", "all_words_mean_left")}
    out["remade_lists"]["mean_left_pct"] = {k: (v / BLOCK * 100 if k != "n_lists" else v) for k, v in out["remade_lists"]["mean_left"].items()}

    with open(RES / "a2877_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "remade_lists.csv", rows)
    wcsv(DATA / "left_by_clue.csv", top)
    wcsv(DATA / "first_words.csv", [{"word_no": i, "mean_left": float(ml[i]), "largest_left": int(big[i])} for i in range(BLOCK)])

    # 図1：手がかりごとに残る候補の数
    M = out["main"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(np.arange(1, kinds + 1), r[order], color=BLUE, width=0.85)
    ax.axhline(M["mean_left"], color=INK, ls=":", lw=1.4); ax.axhline(M["mean_over_kinds"], color=GRAY, ls="--", lw=1.4)
    ax.text(kinds, M["mean_left"] + 2, f"答えごとの平均 {M['mean_left']:.3f}語", ha="right", fontsize=9.5)
    ax.text(kinds, M["mean_over_kinds"] + 2, f"手がかりの種類で割った平均 {M['mean_over_kinds']:.1f}語", ha="right", fontsize=9.5, color="#6b6a65")
    ax.annotate(f"{M['largest_left']}語：2番目のAだけ場所も合う", (1.6, r.max() - 2), (12, r.max() - 7), fontsize=9.5,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlim(0, kinds + 1); ax.set_ylim(0, 160)
    ax.set_xlabel(f"手がかりの種類（残る候補の多い順、{kinds}種類）"); ax.set_ylabel("残る候補の数（語）")
    ax.set_title(f"最初に {M['first_word']} を試したあとに残る候補（答え2,000語）")
    save(fig, "a2877_left_by_clue.png", SRC)

    # 図2：2,000語それぞれを最初に試した値
    a = out["all_first_words"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(ml, bins=np.arange(0, 761, 20), color=GRAY, edgecolor="white", lw=0.5)
    ax.axvline(ml[b], color=BLUE, lw=2, label=f"最も減らす語 {M['first_word']}（{ml[b]:.3f}語）")
    ax.axvline(a["mean"], color=INK, ls=":", lw=1.4, label=f"2,000語の平均（{a['mean']:.4f}語）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_xlim(0, 760); ax.set_xlabel("最初に試したあとに残る候補の平均（語）"); ax.set_ylabel("最初に試した語の数")
    ax.set_title("最初の語しだいで、残る候補の平均は大きく違う")
    save(fig, "a2877_all_first_words.png", SRC)

    # 図3：作り直した40の一覧
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, key, v0, t in ((axes[0], "mean_left", ml[b], "残る候補の平均（語）"), (axes[1], "largest_left", int(r.max()), "最も減らない手がかりの残り（語）")):
        x = np.sort([q[key] for q in rows]); c = out["remade_lists"][key]
        ax.plot(np.arange(1, N_LIST + 1), x, "o", ms=4.5, color=GRAY, label="作り直した一覧")
        ax.axhspan(c["lo"], c["hi"], color=GRAY, alpha=0.25, lw=0, label="40の平均の95%の幅")
        ax.axhline(v0, color=BLUE, lw=1.8, label=f"主な一覧（{v0:.3f}）" if key == "mean_left" else f"主な一覧（{v0}）")
        ax.set_ylim(0, max(x.max(), v0) * 1.12); ax.set_xlabel("一覧（少ない順）"); ax.set_ylabel(t)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("一覧を作り直しても、残る候補の平均は38.5〜47.3語に収まる", y=1.0)
    fig.tight_layout()
    save(fig, "a2877_remade_lists.png", SRC + "、作り直した一覧の種は 2877 と0〜39の組")


if __name__ == "__main__":
    main()
