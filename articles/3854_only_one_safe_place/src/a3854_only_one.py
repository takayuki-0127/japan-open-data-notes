"""3854 遊びの途中の盤のうち、最善の結果を守れる手がただ1つしかない盤は、3手目・5手目・7手目のあとで何%ずつあるのか？（三つ並べの遊び）

まだ終わっていない盤を1つずつ同じ重みで数える。全部数え上げで、乱数は確かめ（種 [3854, 1]、200,000回）だけに使う。
"""
import csv, json
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の三つ並べの遊び（乱数の種 3849。図は全部数え上げた値）"
GAMES = 200_000
G = Game()


def symmetric(D):
    """回す・裏返すと重なる8つの盤のうち、いちばん小さい並び"""
    return min(tuple(np.rot90(D.reshape(3, 3)[::s], r).flatten()) for s in (1, -1) for r in range(4))


def timed_best():
    """早く勝つほど良く、遅く負けるほど良いとしたときの、盤ごとの良さ（先の人から見た値）"""
    V = np.zeros(3 ** 9, dtype=int)
    for t in range(9, -1, -1):
        c, e = G.codes[t], G.end[G.codes[t]]
        V[c[e == 1]], V[c[e == 2]] = 10 - t, t - 10
        if t < 9:
            g, sign = e == 0, 1 if t % 2 == 0 else -1
            V[c[g]] = sign * np.where(G.free(t)[g], sign * V[G.after(t)[g] % len(V)], -99).max(axis=1)
    return V


def other_build():
    """別の作り：1マスずつの組で、始めの盤から順にたどって数える"""
    lines = make_lines(3, 3, 3)

    @lru_cache(None)
    def best(b, p):
        """次に p が置く盤の結果（置く人から見て 1・0・-1）と、守れる手の数"""
        v = []
        for i in range(9):
            if b[i] == 0:
                c = b[:i] + (p,) + b[i + 1:]
                v.append(1 if any(all(c[j] == p for j in l) for l in lines) else 0 if 0 not in c else -best(c, 3 - p)[0])
        return max(v), v.count(max(v))
    best((0,) * 9, 1)
    seen, layer = {}, {(0,) * 9}
    for t in range(9):
        p = 1 + t % 2
        seen[t] = [sum(best(b, p)[1] == 1 for b in layer), len(layer)]
        nxt = set()
        for b in layer:
            for i in range(9):
                if b[i] == 0:
                    c = b[:i] + (p,) + b[i + 1:]
                    if 0 in c and not any(all(c[j] == p for j in l) for l in lines):
                        nxt.add(c)
        layer = nxt
    return seen


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P, Pb = G.flow()[0], G.flow("both", "both")[0]
    V, T = G.best(), timed_best()
    rows, spread = [], []
    for t in range(9):
        m = G.going(t); c = G.codes[t][m]; f = G.free(t)[m]; k = G.keep_best(t)[m].sum(axis=1); n = f.sum(axis=1)
        one, same = k == 1, k == n; mover = V[c] * (1 if t % 2 == 0 else -1)
        x = np.where(f, (1 if t % 2 == 0 else -1) * T[G.after(t)[m] % len(T)], -99)
        quick = (x == x.max(axis=1)[:, None]).sum(axis=1) == 1
        kinds = {symmetric(D): bool(o) for D, o in zip(G.cells[t][m], one)}
        w, wb = P[c], Pb[c]
        rows.append({"after_move": t, "empty": 9 - t, "boards": len(c), "only_one": int(one.sum()), "only_one_pct": 100 * one.mean(),
                     "same_anywhere": int(same.sum()), "same_anywhere_pct": 100 * same.mean(),
                     "without_same_pct": 100 * one.sum() / (~same).sum() if (~same).any() else None,
                     "ended_too_boards": len(G.codes[t]), "ended_too_pct": 100 * one.sum() / len(G.codes[t]),
                     "kinds": len(kinds), "kinds_only_one": sum(kinds.values()), "kinds_pct": 100 * float(np.mean(list(kinds.values()))),
                     "random_play_pct": 100 * float((w * one).sum() / w.sum()), "careful_play_pct": 100 * float((wb * one).sum() / wb.sum()),
                     "quickest_only_one_pct": 100 * quick.mean(),
                     "one_keeps_win": int((one & (mover == 1)).sum()), "one_keeps_draw": int((one & (mover == 0)).sum()),
                     "one_already_lost": int((one & (mover == -1)).sum())})
        spread += [{"after_move": t, "safe_places": j, "boards": int((k == j).sum()), "pct_of_boards": 100 * float((k == j).mean())} for j in range(1, 10 - t)]
    out["by_move"] = rows
    s = lambda key, a, b: sum(r[key] for r in rows[a:b])
    out["all"] = {"start_to_7": [s("only_one", 0, 8), s("boards", 0, 8), 100 * s("only_one", 0, 8) / s("boards", 0, 8)],
                  "start_to_8": [s("only_one", 0, 9), s("boards", 0, 9), 100 * s("only_one", 0, 9) / s("boards", 0, 9)],
                  "same_anywhere_0_to_7": 100 * s("same_anywhere", 0, 8) / s("boards", 0, 8)}
    o = other_build()
    out["other_build"] = {"got": [o[t] for t in range(9)], "equal": [o[t] for t in range(9)] == [[r["only_one"], r["boards"]] for r in rows]}

    # 回して確かめる：でたらめどうしで遊び、t 手のあとでまだ終わっていない回のうち、ただ1つの盤にいる割合
    _, length, path = G.run("random", "random", GAMES, np.random.default_rng([3854, 1]))
    sim = []
    for t in (3, 5, 7):
        live = length > t; code = (path[live, :t].astype(int)[:, :, None] == np.arange(9)) * np.array([1, 2] * 5)[:t][None, :, None]
        code = (code.sum(axis=1) * G.pow3).sum(axis=1)
        p = float((G.keep_best(t)[np.searchsorted(G.codes[t], code)].sum(axis=1) == 1).mean()); a, b = share_band(p, int(live.sum()))
        sim.append({"after_move": t, "games_still_going": int(live.sum()), "only_one_pct": 100 * p, "low": 100 * a, "high": 100 * b})
    out["played"] = sim

    # 図に見せる盤：ただ1つの盤のうち、盤の番号がいちばん小さいもの
    show = []
    for t in (3, 5, 7):
        m = np.nonzero(G.going(t) & (G.keep_best(t).sum(axis=1) == 1))[0][0]
        show.append({"after_move": t, "cells": [int(v) for v in G.cells[t][m]], "safe": int(np.nonzero(G.keep_best(t)[m])[0][0]),
                     "best_for_first": int(V[G.codes[t][m]]), "after_each": [int(V[G.after(t)[m][i]]) if G.free(t)[m][i] else None for i in range(9)]})
    out["shown_boards"] = show
    clean = lambda v: {k: clean(x) for k, x in v.items()} if isinstance(v, dict) else [clean(x) for x in v] if isinstance(v, list) else v if v is None else rounded(v)
    with open(RES / "a3854_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)
    for path_, r in ((RES / "by_move.csv", rows), (DATA / "safe_places_count.csv", spread)):
        with open(path_, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(r[0])); w.writeheader(); w.writerows(clean(r))

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    v = [r["only_one_pct"] for r in rows[1:8]]
    ax.bar(range(1, 8), v, .7, color=GREEN)
    for i, r in enumerate(rows[1:8], 1):
        ax.text(i, r["only_one_pct"] + 1.2, f"{round_half_up(r['only_one_pct'], 1)}%", ha="center", fontsize=10.5, weight="bold" if i in (3, 5, 7) else "normal")
    ax.set_xticks(range(1, 8), [f"{r['after_move']}手\n（{r['boards']:,}盤）" for r in rows[1:8]]); ax.set_ylim(0, 85)
    ax.set_xlabel("何手のあとか（かっこの中は、途中の盤の数）"); ax.set_ylabel("守れる手がただ1つの盤\n（途中の盤で割った%）", linespacing=1.5)
    ax.set_title("守れる手がただ1つの盤は、手数とともにまっすぐには増えない")
    save(fig, "a3854_by_move.png", SRC, y=-.08)

    # ---- 図2 ----
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.7))
    word = {1: "先の勝ち", 0: "引き分け", -1: "後の勝ち"}
    for ax, b in zip(axes, show):
        for i in range(4):
            ax.plot([0, 3], [i, i], color=INK, lw=1); ax.plot([i, i], [0, 3], color=INK, lw=1)
        for i, who in enumerate(b["cells"]):
            x, y = i % 3 + .5, 2.5 - i // 3
            if who == 1:
                ax.add_patch(plt.Circle((x, y), .3, fill=False, ec=BLUE, lw=4))
            elif who == 2:
                ax.add_patch(plt.Rectangle((x - .27, y - .27), .54, .54, fill=False, ec=ORANGE, lw=4))
            else:
                if i == b["safe"]:
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc=GREEN, alpha=.35, lw=0))
                ax.text(x, y, word[b["after_each"][i]], ha="center", va="center", fontsize=9.5, weight="bold" if i == b["safe"] else "normal")
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{b['after_move']}手のあと（次は{'後' if b['after_move'] % 2 else '先'}の人）", fontsize=12)
    fig.suptitle("守れる手がただ1つの盤の例（緑のマスだけが守れる）", y=.97, fontsize=13)
    save(fig, "a3854_examples.png", SRC + "\n丸＝先の人の印、四角＝後の人の印。字は、そこに置いたあと2人とも最後まで読んだときの結果。\n選び方：マスに番号と重みを付けて盤を番号にし、手数ごとに、ただ1つの盤のうちいちばん小さい番号のもの", y=.13)

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); ts = (3, 5, 7); low = np.zeros(3)
    one = np.array([rows[t]["only_one_pct"] for t in ts]); same = np.array([rows[t]["same_anywhere_pct"] for t in ts])
    for v, kw in ((one, dict(color=GREEN, label="守れる手がただ1つ")), (100 - one - same, dict(color=LIGHT, label="守れる手が2つ以上で、外す手もある")),
                  (same, dict(facecolor="white", edgecolor=INK, hatch="//", linewidth=1, label="どこに置いても結果が同じ"))):
        ax.bar(range(3), v, .55, bottom=low, **kw)
        for i in range(3):
            if v[i] > 1e-9:
                ax.text(i, low[i] + v[i] / 2, f"{round_half_up(v[i], 1)}%", ha="center", va="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1.5))
        low = low + v
    ax.set_xticks(range(3), [f"{t}手のあと\n（{rows[t]['boards']:,}盤）" for t in ts]); ax.set_ylim(0, 100); ax.set_xlim(-.5, 2.5)
    ax.set_ylabel("途中の盤で割った%"); ax.set_title("守れる手の数で分けた、途中の盤")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "a3854_split.png", SRC, y=-.02)


if __name__ == "__main__":
    main()
