"""2886 毎回いちばん候補を減らす語を選ぶ決まりは、全部の答えで当てる回数の合計がいちばん少なくなる試し方より、何回多くかかるのか？（言葉当て）

「いちばん少ない」は、残った候補から選ぶ決まりの中での話。
最初の語も含めた全部の探しは別のコード a2886_opt_search.py で先に1回流しておき、その結果の表（data/a2886_opt_search_words.csv・
a2886_opt_search.json）をここで読む。ここでは、読んだ答えの合計と、2,000語の下限を計算し直して、表と合うことを確かめる。
確かめは、残りの平均が少ない順の20語を最初の語にした差と、種 [2886, k] の200語の一覧60。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, play_left, best_total, field_check, text, n_clue, FIELD_EXPECTED, BLOCK,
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

N_TOP, N_SMALL, SMALL = 20, 60, 200
SHOWN = ("HAFBG", "FAHCG", "FAGCH", "GBFAC")          # 語のまま見せる語。ほかの語は一覧の番号で示す
SRC = "出典：作成者が置いた架空のデータ（記事2886。共通の場の乱数の種 2877）"


def read_search():
    p = DATA / "a2886_opt_search.json"
    if not p.exists():
        raise SystemExit("先に a2886_opt_search.py を流して、data に探しの結果の表を作る")
    s = json.loads(p.read_text(encoding="utf-8")); rows = [r.split(",") for r in (DATA / "a2886_opt_search_words.csv").read_text(encoding="utf-8").split()[1:]]
    return s, {"lower": np.array([int(r[1]) for r in rows]), "how": np.array([r[3] for r in rows]), "value": np.array([int(r[4]) for r in rows])}


def lower_bound(C, i):
    """最初の語 i の下限：手がかりごとの組について、2語までは 2m−1、3語からは 3m−2−（1語試したときの当たり以外の手がかりの種類の最大）"""
    win = n_clue() - 1; c = C[i]; tot = C.shape[0]
    for v in np.unique(c):
        if v == win:
            continue
        S = np.flatnonzero(c == v); q = len(S)
        if q <= 2:
            tot += 2 * q - 1
        else:
            M = np.sort(C[np.ix_(S, S)], axis=1); tot += 3 * q - 2 - int((M[:, 1:] != M[:, :-1]).sum(1).max())
    return tot


def main():
    t0 = time.time(); out = start()
    A = make_field()["words"][:BLOCK]; C = clues(A, A); ml = mean_left(first_split(C)); B = int(ml.argmin())
    S, T = read_search(); F = S["first_no"]

    # ---- 主な値 ----
    g = play_left(C, B); greedy = int(g.sum()); same = best_total(C, B)[0]; best = best_total(C, F)[0]; gf = int(play_left(C, F).sum())
    out["main"] = {"greedy_first": text(A[B]), "greedy_total": greedy, "greedy_mean": greedy / BLOCK, "fewest_first": text(A[F]), "fewest_first_no": F, "fewest_total": best,
                   "fewest_mean": best / BLOCK, "extra": greedy - best, "extra_per_word": (greedy - best) / BLOCK, "extra_pct": 100 * (greedy - best) / best,
                   "fewest_total_same_first": same, "extra_same_first": greedy - same, "extra_by_first_word": same - best,
                   "greedy_total_from_fewest_first": gf, "left_after_fewest_first": float(ml[F]), "rank_left_of_fewest_first": int((ml < ml[F]).sum() + 1)}
    print("main", out["main"], round(time.time() - t0, 1), flush=True)

    # ---- 別に流した探しの表との照らし合わせ ----
    low = np.array([lower_bound(C, i) for i in range(BLOCK)]); done = np.flatnonzero(T["how"] == "最後まで調べた")
    again = {int(i): best_total(C, int(i))[0] for i in done}
    out["search"] = {**{k: S[k] for k in ("best_total", "first", "first_no", "tried", "dropped_by_lower", "lower_min")},
                     "recheck_best_total": best, "recheck_best_equal": best == S["best_total"], "recheck_lower_words": BLOCK, "recheck_lower_equal": bool((low == T["lower"]).all()),
                     "recheck_dropped_lower_ge_best": bool((low[T["how"] == "下限だけで外れた"] >= best).all()), "finished_words": len(done),
                     "recheck_finished_equal": all(v == T["value"][i] for i, v in again.items()), "stopped_words": int((T["how"] == "途中で届いてやめた").sum()),
                     "stopped_value_eq_best": int(((T["how"] == "途中で届いてやめた") & (T["value"] == best)).sum()), "dropped_lower_eq_best": int((low[T["how"] == "下限だけで外れた"] == best).sum())}
    print("search", out["search"], round(time.time() - t0, 1), flush=True)

    # ---- 残りの平均が少ない順の20語 ----
    top = []
    for r, i in enumerate(np.argsort(ml, kind="stable")[:N_TOP]):
        a, b = int(play_left(C, int(i)).sum()), best_total(C, int(i))[0]; top.append((r + 1, text(A[i]) if text(A[i]) in SHOWN else f"番号{i}", int(i), float(ml[i]), a, b, a - b))
    d = np.array([x[6] for x in top]); out["top20"] = {"extra_mean": float(d.mean()), "extra_min": int(d.min()), "extra_max": int(d.max()),
                                                       "greedy_min": min(x[4] for x in top), "fewest_min": min(x[5] for x in top)}
    wcsv(RES / "top20_first_words.csv", ["rank_left", "word", "no", "mean_left", "greedy_total", "fewest_total", "extra"], top)
    print("top20", out["top20"], round(time.time() - t0, 1), flush=True)

    # ---- 200語の小さい一覧（最初の語も含めた全部の試し方） ----
    rows = []
    for k in range(N_SMALL):
        X = make_field(seed=[2886, k], n_blocks=1, block=SMALL, n_family=2)["words"]; cc = clues(X, X); b = int(mean_left(first_split(cc)).argmin())
        rows.append((k, int(play_left(cc, b).sum()), best_total(cc, b)[0], best_total(cc)[0]))
    R = np.array(rows); out["small"] = {"answers": SMALL, "extra": band(R[:, 1] - R[:, 3]), "extra_same_first": band(R[:, 1] - R[:, 2]),
                                        "greedy_total_mean": float(R[:, 1].mean()), "fewest_total_mean": float(R[:, 3].mean()), "extra_per_word_mean": float((R[:, 1] - R[:, 3]).mean() / SMALL)}
    wcsv(RES / "small_lists.csv", ["list", "greedy_total", "fewest_total_same_first", "fewest_total"], rows)
    dump("a2886_main.json", out); print("small", round(time.time() - t0, 1), flush=True)

    # ---- 図1：149回の内わけ ----
    M = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    v = [greedy, same, best]; ax = axes[0]; ax.bar(range(3), v, color=[BLUE, ORANGE, ORANGE], width=.58)
    for i, z in enumerate(v):
        ax.text(i, z + 90, f"{z:,}回", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"基本の試し方\n（最初は{text(A[B])}）", f"いちばん少ない試し方\n（最初は{text(A[B])}のまま）", f"いちばん少ない試し方\n（最初は{text(A[F])}）"], fontsize=8.5)
    ax.set_ylim(0, 8200); ax.set_ylabel("答え2,000語の回数の合計（回）"); ax.set_title("合計で見ると、差は小さい", fontsize=12)
    ax = axes[1]; p, q = M["extra_same_first"], M["extra_by_first_word"]
    ax.bar([0], [p], color=ORANGE, width=.5); ax.bar([0], [q], bottom=[p], color="#f7c3aa", width=.5)
    ax.text(.32, p / 2, f"{p}回：最初の語は同じまま、\n2回目からの選び方で減る分", va="center", fontsize=9); ax.text(.32, p + q / 2, f"{q}回：最初の語を\n変えて減る分", va="center", fontsize=9)
    ax.text(0, p + q + 3, f"計{p + q}回", ha="center", fontsize=10.5); ax.set_xlim(-.4, 1.5); ax.set_xticks([]); ax.set_ylim(0, (p + q) * 1.15); ax.set_ylabel("基本の試し方が多くかかる回数（回）"); ax.set_title("多くかかる分の内わけ", fontsize=12)
    fig.tight_layout(); save(fig, "a2886_total_and_parts.png", SRC + "。「いちばん少ない」は、残った候補から選ぶ決まりの中での値")

    # ---- 図2：20語 ----
    fig, ax = plt.subplots(figsize=(8.8, 5.4)); y = np.arange(N_TOP)[::-1]
    ax.hlines(y, [x[5] for x in top], [x[4] for x in top], color=GRAY, lw=1.6, zorder=1)
    ax.scatter([x[4] for x in top], y, color=BLUE, s=40, zorder=3, label="基本の試し方"); ax.scatter([x[5] for x in top], y, color=ORANGE, s=40, zorder=3, label="最初の語は同じで、いちばん少ない試し方")
    ax.axvline(best, color=INK, ls=":", lw=1.4, label=f"最初の語も選んだいちばん少ない合計（{best:,}回）")
    ax.set_yticks(y); ax.set_yticklabels([x[1] for x in top], fontsize=9); ax.set_xlabel("答え2,000語の回数の合計（回。横の目盛りは途中から）"); ax.set_ylabel("最初の語（上ほど、最初の手がかりで多く減らす）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, columnspacing=1.2); ax.set_title("最初の語を変えても、基本の試し方の方が多くかかる")
    save(fig, "a2886_top20.png", SRC, y=-.1)

    # ---- 図3：小さい一覧 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4)); e, e2 = R[:, 1] - R[:, 3], R[:, 1] - R[:, 2]; bins = np.arange(0, e.max() + 2) - .5
    for ax, x, tt in ((axes[0], e, "最初の語も選び直したとき"), (axes[1], e2, "最初の語が同じとき")):
        ax.hist(x, bins=bins, color=ORANGE, rwidth=.85); ax.axvline(x.mean(), color=INK, ls=":", lw=1.5); hi = np.bincount(x).max()
        ax.text(x.mean() + .6, hi * .97, f"平均 {x.mean():.2f}回", fontsize=10, va="top"); ax.set_xlabel("基本の試し方が多くかかる回数（合計、回）"); ax.set_ylabel("一覧の数（60のうち）"); ax.set_title(tt, fontsize=12)
    fig.suptitle("答え200語の小さい一覧60"); fig.tight_layout()
    save(fig, "a2886_small_lists.png", "出典：作成者が置いた架空のデータ（記事2886。一覧を作った乱数の種 [2886, 0]〜[2886, 59]）")

    # ---- 図4：最初の語の下限 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); s = np.sort(low); n = S["tried"]
    ax.plot(np.arange(1, n + 1), s[:n], color=ORANGE, lw=2.4, label=f"本当の値に置きかえて調べた語\n（途中でやめた語も含む、{n:,}語）"); ax.plot(np.arange(n + 1, BLOCK + 1), s[n:], color=GRAY, lw=2.4, label=f"下限だけで外れた語（{BLOCK - n:,}語）")
    ax.axhline(best, color=INK, ls=":", lw=1.5); ax.text(60, best + 25, f"いちばん少ない合計 {best:,}回", fontsize=10); ax.set_xlim(0, BLOCK)
    ax.set_xlabel("最初の語（下限の小さい順）"); ax.set_ylabel("合計の下限（回。縦の目盛りは途中から）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("下限がいちばん少ない合計に届く語は、調べなくてよい")
    save(fig, "a2886_search_lower.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
