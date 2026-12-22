"""2880 残った候補からしか試さない決まりと、答えになり得ない語も試してよい決まりとで、6回で当てられない答えは何語違うのか？（言葉当て）

共通の場（一覧の種2877）の答え2,000語の全部を、同じ最初の語から2つの決まりで当て、7回以上かかる答えを数える。
確かめに、試してよい語を答えの2,000語だけにする場合、上限5回・4回、作り直した12の一覧（種は[2880, 0]〜[2880, 11]）を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, play_left, play_any, text, field_check, FIELD_EXPECTED,
                    BLOCK, LIMIT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO = 2880
SRC = "出典：作成者が置いた架空のデータ（記事2880）。言葉の一覧の乱数の種 2877"
N_LIST = 12


def ci(x):
    """作り直した一覧の値の平均と、その平均の95%の幅、1つの一覧の値の最小・最大"""
    x = np.asarray(x, float); m = float(x.mean()); h = float(1.96 * x.std(ddof=1) / len(x) ** 0.5)
    return {"mean": m, "lo": m - h, "hi": m + h, "min": float(x.min()), "max": float(x.max()), "n_lists": len(x)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def summ(c):
    return {"total": int(c.sum()), "mean": float(c.mean()), "longest": int(c.max()), **{f"over{t}": int((c > t).sum()) for t in (4, 5, 6)}}


def by_hand(CA, first, ans, any_word):
    """確かめ：答え1語ずつ、候補を絞りながら進める素朴な作り。1語ごとに残る数の2乗の合計を数えて次の語を選ぶ"""
    S = np.arange(CA.shape[1]); g = first; t = 1
    while CA[g, ans] != 242:
        S = S[CA[g, S] == CA[g, ans]]; t += 1; best = None
        for i in range(len(CA)) if any_word and len(S) > 2 else S:
            q = int((np.bincount(CA[i, S]) ** 2).sum())
            key = (q, 0 if i in S else 1, int(i)) if any_word else (q, int(i))
            if best is None or key < best:
                best = key
        g = best[-1]
    return t


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); W = F["words"]; A = W[:BLOCK]; fam = F["family"][:BLOCK] >= 0
    CA = clues(W, A); C = CA[:BLOCK]; b = int(mean_left(first_split(C)).argmin())
    x, y, z = play_left(C, b), play_any(CA, b), play_any(C, b)
    miss = x > LIMIT
    out["main"] = {
        "first_word": text(A[b]), "candidates_only": summ(x), "any_of_10000": summ(y), "any_of_2000": summ(z),
        "diff_over6": int(miss.sum() - (y > LIMIT).sum()), "diff_mean": float(x.mean() - y.mean()),
        "misses_in_families": int((miss & fam).sum()), "family_words": int(fam.sum()), "misses_outside": int((miss & ~fam).sum()),
        "missed_answers_with_any": {str(t): int((y[miss] == t).sum()) for t in range(1, int(y.max()) + 1)},
        "any_fewer": int((y < x).sum()), "same": int((y == x).sum()), "any_more": int((y > x).sum())}
    some = sorted(set(range(0, BLOCK, 100)) | set(np.flatnonzero(miss).tolist()))
    out["by_hand_check"] = {"answers": len(some), "same_candidates_only": sum(by_hand(C, b, i, False) == x[i] for i in some),
                            "same_any_of_10000": sum(by_hand(CA, b, i, True) == y[i] for i in some)}
    out["by_hand_check"] = {k: int(v) for k, v in out["by_hand_check"].items()}
    rows = []
    for k in range(N_LIST):
        X = make_field(seed=[NO, k])["words"]; ca = clues(X, X[:BLOCK]); cc = ca[:BLOCK]; i = int(mean_left(first_split(cc)).argmin())
        u, v = play_left(cc, i), play_any(ca, i); r = {"list": k}
        for n, c in (("cand", u), ("any", v)):
            r.update({f"{n}_mean": float(c.mean()), f"{n}_longest": int(c.max()), **{f"{n}_over{t}": int((c > t).sum()) for t in (4, 5, 6)}})
        r["diff_over6"] = r["cand_over6"] - r["any_over6"]; r["diff_mean"] = float((u.sum() - v.sum()) / BLOCK)
        rows.append(r)
    out["remade_lists"] = {k: ci([r[k] for r in rows]) for k in rows[0] if k != "list"}
    with open(RES / "a2880_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "remade_lists.csv", rows)
    K = int(x.max())
    dist = [{"guesses": t, "candidates_only": int((x == t).sum()), "any_of_10000": int((y == t).sum()), "any_of_2000": int((z == t).sum())}
            for t in range(1, K + 1)]
    wcsv(DATA / "guess_counts.csv", dist)

    M = out["main"]
    # 図1：回数の分布
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); t = np.arange(1, K + 1)
    for o, key, col, lab in ((-.2, "candidates_only", BLUE, "残った候補からしか試さない"), (.2, "any_of_10000", ORANGE, "答えになり得ない語も試してよい")):
        v = [r[key] for r in dist]; ax.bar(t + o, v, width=.38, color=col, label=lab)
        for a, h in zip(t + o, v):
            ax.text(a, h + 12, f"{h:,}", ha="center", fontsize=8)
    ax.vlines(6.5, 0, 950, color=INK, ls=":", lw=1.4); ax.text(6.6, 700, "ここから右は\n6回で当てられない", fontsize=9.5)
    ax.set_xticks(t); ax.set_ylim(0, max(max(r["candidates_only"], r["any_of_10000"]) for r in dist) * 1.13)
    ax.set_xlabel("当てるまでの回数（当てた1回も数える）"); ax.set_ylabel("答えの数（2,000語のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title(f"同じ {M['first_word']} から始めた、2つの決まりの回数")
    save(fig, "a2880_guess_counts.png", SRC)

    # 図2：上限を変える
    fig, ax = plt.subplots(figsize=(7.6, 4.2)); q = np.arange(3)
    for o, key, col, lab in ((-.2, "candidates_only", BLUE, "残った候補からしか試さない"), (.2, "any_of_10000", ORANGE, "答えになり得ない語も試してよい")):
        v = [M[key][f"over{s}"] for s in (6, 5, 4)]; ax.bar(q + o, v, width=.38, color=col, label=lab)
        for a, h in zip(q + o, v):
            ax.text(a, h + 4, f"{h}語", ha="center", fontsize=9.5)
    ax.set_xticks(q); ax.set_xticklabels(["上限6回", "上限5回", "上限4回"]); ax.set_ylim(0, 265)
    ax.set_ylabel("上限までに当てられない答え（語）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("この場の一覧では、答えになり得ない語も試せると、上限6回・5回で0語")
    save(fig, "a2880_by_limit.png", SRC)

    # 図3：作り直した12の一覧
    L = out["remade_lists"]["cand_over6"]
    fig, ax = plt.subplots(figsize=(8, 4)); o = np.argsort([r["cand_over6"] for r in rows], kind="stable"); n = np.arange(1, N_LIST + 1)
    ax.axhspan(L["lo"], L["hi"], color=GRAY, alpha=.3, lw=0, label="12の平均の95%の幅")
    ax.plot(n, [rows[i]["cand_over6"] for i in o], "o", color=BLUE, label="残った候補からしか試さない")
    ax.plot(n, [rows[i]["any_over6"] for i in o], "o", color=ORANGE, clip_on=False, zorder=4, label="答えになり得ない語も試してよい")
    ax.set_ylim(0, 42); ax.set_xticks(n); ax.set_xlabel("作り直した一覧（少ない順）"); ax.set_ylabel("6回で当てられない答え（語）")
    ax.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, .28)); ax.set_title("一覧を作り直しても、差は21語以上あった")
    save(fig, "a2880_remade_lists.png", SRC + "、作り直した一覧の種は 2880 と0〜11の組")


if __name__ == "__main__":
    main()
