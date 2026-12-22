"""2886 の重い探し：答え2,000語・残った候補から選ぶ決まりで、全部の答えの回数の合計がいちばん少なくなる試し方を、最初の語も含めて探す。

最初の語ごとに下限（手がかりごとの組について、1語試したあとの下限 3m−2−当たり以外の手がかりの種類 のいちばん小さい値を足した値）を出し、
下限の小さい語から順に、大きい組から本当の値に置きかえて調べる。途中の値がそれまでのいちばん少ない合計に届いたら、その語はそこでやめる。
次の語の下限が、それまでのいちばん少ない合計以上になったら、残りの語は下限だけで外す。

書き出すもの（どちらも時刻や秒を入れないので、流し直しても同じになる作り）
  data/a2886_opt_search_words.csv    最初の語2,000通りの下限・調べ方・値
  data/a2886_opt_search.json         いちばん少ない合計と最初の語、調べた語の数

使い方：python -B a2886_opt_search.py   （主な計算 a2886_greedy_vs_fewest.py とは別に、1回だけ流す）
"""
import json
import time
import numpy as np
from common import make_field, clues, n_clue, best_total, text, BLOCK, DATA

A = make_field()["words"][:BLOCK]
C = clues(A, A)
WIN = n_clue() - 1


def groups_lower(i):
    """最初の語 i の、手がかりごとの組の（下限, 組の答えの番号）"""
    c = C[i]; out = []
    for v in np.unique(c):
        if v == WIN:
            continue
        S = np.flatnonzero(c == v); m = len(S)
        if m <= 2:
            out.append((2 * m - 1, S)); continue
        M = np.sort(C[np.ix_(S, S)], axis=1)
        out.append((3 * m - 2 - int((M[:, 1:] != M[:, :-1]).sum(1).max()), S))
    return out


def main():
    t0, w0 = time.process_time(), time.time()
    lower = np.array([BLOCK + sum(g[0] for g in groups_lower(i)) for i in range(BLOCK)])
    how = ["下限だけで外れた"] * BLOCK
    value = lower.copy()
    order = np.zeros(BLOCK, dtype=int)
    best, first, tried, updates = 10 ** 9, -1, 0, []
    for i in np.argsort(lower, kind="stable"):
        if lower[i] >= best:
            break
        tried += 1; order[i] = tried; tot = int(lower[i])
        for low, S in sorted(groups_lower(i), key=lambda g: -len(g[1])):
            if len(S) > 2:
                tot += best_total(C[np.ix_(S, S)])[0] - low
                if tot >= best:
                    how[i] = "途中で届いてやめた"
                    break
        else:
            how[i] = "最後まで調べた"
            best, first = tot, int(i)
            updates.append({"order": tried, "word": text(A[i]), "no": int(i), "total": best})
            print(updates[-1], round(time.process_time() - t0, 1), flush=True)
        value[i] = tot
        if tried % 50 == 0:
            print("  ", tried, int(lower[i]), round(time.process_time() - t0, 1), flush=True)
    with open(DATA / "a2886_opt_search_words.csv", "w", encoding="utf-8") as f:
        f.write("no,lower,order,how,value\n")
        for i in range(BLOCK):
            f.write(f"{i},{lower[i]},{order[i]},{how[i]},{value[i]}\n")
    out = {"best_total": best, "first": text(A[first]), "first_no": first, "tried": tried, "dropped_by_lower": BLOCK - tried,
           "lower_min": int(lower.min()), "updates": updates}
    with open(DATA / "a2886_opt_search.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(out["best_total"], out["first"], "計算の秒", round(time.process_time() - t0, 1), "待ちを入れた秒", round(time.time() - w0, 1), flush=True)


if __name__ == "__main__":
    main()
