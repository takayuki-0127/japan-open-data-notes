"""3856 盤を3×4・4×4に広げて3つ並べる、4×4で4つ並べる、5×5で4つ並べると変えると、でたらめどうしの引き分けは何%ずつになり、
勝てる手と止める手を見る2人ではどう変わるのか？（三つ並べの遊び）

でたらめどうしの引き分けは、埋まった盤の印の分かれ方を全部数える。見落とさない2人は、12マスまでは全部数え上げ、
16マスと25マスは200,000回回す（種 [3856, 1]。作り直しは2つ目の数を2〜5にする）。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の三つ並べの遊び（{}）"
BOARDS = ((3, 3, 3), (3, 4, 3), (4, 4, 3), (4, 4, 4), (5, 5, 4), (5, 5, 5))
HALF = 100_000
label = lambda b: f"{b[0]}×{b[1]}で{b[2]}つ"


def played(b, how, seed, halves):
    """100,000回ずつ、同じ乱数の続きで回す。返り値：100,000回までと、全部の回の（先・後・引き分けの回数、手数の合計）"""
    rng = np.random.default_rng([3856, seed]); count, moves, first = np.zeros(3, dtype=int), 0, None
    for _ in range(halves):
        c, m = play_big(*b, how, HALF, rng); count = count + c; moves += m
        first = first or (count.copy(), moves)
    return first, (count, moves)


def tidy(v):
    """入れ子の値を四捨五入で小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x) for x in v]
    return v if v is None or isinstance(v, str) else rounded(v)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(tidy(rows))


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, again = [], []
    for b in BOARDS:
        good, every = draw_share_random(*b); small = b[0] * b[1] <= 12
        base = {"board": label(b), "cells": b[0] * b[1], "lines": len(make_lines(*b))}
        if small:
            g = Game(*b)
        for how, name in (("random", "でたらめどうし"), ("both", "見落とさない2人")):
            _, (c, m) = played(b, how, 1, 2); n = int(c.sum()); p = c / n
            r = {**base, "players": name, "played_first": 100 * p[0], "played_second": 100 * p[1], "played_draw": 100 * p[2],
                 "played_draw_low": 100 * share_band(p[2], n)[0], "played_draw_high": 100 * share_band(p[2], n)[1], "played_mean_moves": m / n}
            if small:
                d = g.flow(how, how)[1]; s = d.sum(axis=0)
                r.update(how_counted="数え上げ", first=100 * s[0], second=100 * s[1], draw=100 * s[2], mean_moves=float((d.sum(axis=1) * np.arange(len(d))).sum()))
            else:
                r.update(how_counted="引き分けは数え上げ、勝ちは回した値" if how == "random" else "回した値", first=100 * p[0], second=100 * p[1],
                         draw=100 * good / every if how == "random" else 100 * p[2], mean_moves=m / n)
                for s_ in range(2, 6):
                    first, full = played(b, how, s_, 2 if b == (4, 4, 4) else 1)
                    for games, (q, mm) in {int(first[0].sum()): first, int(full[0].sum()): full}.items():
                        again.append({"board": label(b), "players": name, "seed": s_, "games": games, "first": 100 * q[0] / games,
                                      "second": 100 * q[1] / games, "draw": 100 * q[2] / games})
            if how == "random":
                r.update(draw_ways=good, all_ways=every, same_as_paths=None if not small else abs(good / every - s[2]) < 1e-12)
            rows.append(r)
        print(label(b), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)); rows = [{k: r.get(k) for k in keys} for r in rows]
    out["main"], out["again"] = rows, again
    D = {(r["board"], r["players"]): r["draw"] for r in rows}
    out["again_range"] = [{"board": label(b), "players": w, "games": n, "low": min(v), "high": max(v), "main_inside": min(v) <= D[label(b), w] <= max(v)}
                          for b in BOARDS[2:] for w in ("でたらめどうし", "見落とさない2人") for n in (HALF, 2 * HALF)
                          if (v := [a["draw"] for a in again if (a["board"], a["players"], a["games"]) == (label(b), w, n)])]
    out["steps"] = [{"from": label(a), "to": label(b), "what": what, "players": w, "from_draw": D[label(a), w], "to_draw": D[label(b), w],
                     "change_pt": D[label(b), w] - D[label(a), w], "times": D[label(b), w] / D[label(a), w]}
                    for a, b, what in (((3, 3, 3), (3, 4, 3), "1列広げる"), ((3, 4, 3), (4, 4, 3), "1列広げる"), ((4, 4, 3), (4, 4, 4), "並べる数を1つ増やす"),
                                       ((4, 4, 4), (5, 5, 4), "縦横に1列ずつ広げる"), ((5, 5, 4), (5, 5, 5), "並べる数を1つ増やす")) for w in ("でたらめどうし", "見落とさない2人")]
    out["careful_minus_random"] = [{"board": label(b), "gap_pt": D[label(b), "見落とさない2人"] - D[label(b), "でたらめどうし"],
                                    "times": D[label(b), "見落とさない2人"] / D[label(b), "でたらめどうし"]} for b in BOARDS]

    # でたらめどうしの引き分けを、間の大きさの盤でも数え上げる
    grid = []
    for k, sizes in ((3, ((3, 3), (3, 4), (3, 5), (4, 4))), (4, ((4, 4), (4, 5), (5, 5))), (5, ((5, 5),))):
        for h, w in sizes:
            a, e = draw_share_random(h, w, k); grid.append({"in_a_row": k, "board": f"{h}×{w}", "cells": h * w, "draw_ways": a, "all_ways": e, "draw": 100 * a / e})
    out["random_draw_by_size"] = grid

    # 3×4 で、片方だけ見る2人と、最後まで読む2人
    g = Game(3, 4, 3)
    out["board_3x4"] = {"best_result_for_first": int(g.best()[0]), **{n: [100 * float(x) for x in g.chances(h, h)[0]] for n, h in (("勝てる手だけ見る2人", "win"), ("止める手だけ見る2人", "block"))}}
    with open(RES / "a3856_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    write(RES / "boards.csv", rows); write(DATA / "again.csv", again); write(DATA / "random_draw_by_size.csv", grid)

    # ---- 図1 ----
    names = [label(b) for b in BOARDS]; fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, w, tt in zip(axes, ("でたらめどうし", "見落とさない2人"), ("でたらめどうし（全部、数え上げ）", "勝てる手と止める手を見る2人")):
        y = [D[n, w] for n in names]; ax.bar(range(6), y, .65, color=GRAY)
        for i, a in enumerate(y):
            ax.text(i, a + 2, f"{round_half_up(a, 1 if a >= 1 else 2)}%", ha="center", fontsize=10.5)
        if w != "でたらめどうし":
            ax.plot(range(2, 6), y[2:], "o", color=BROWN, ms=6, label="200,000回ずつ回した値（ほかは数え上げ）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        ax.set_xticks(range(6), [n.replace("で", "で\n") for n in names]); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("引き分けの割合（遊んだ回で割った%）"); fig.suptitle("盤の大きさと並べる数で変わる引き分け", y=1.02, fontsize=13)
    save(fig, "a3856_draws.png", SRC.format("乱数の種 3849。点は種 3856 で回した値"))

    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, w in zip(axes, ("でたらめどうし", "見落とさない2人")):
        r = [next(q for q in rows if (q["board"], q["players"]) == (n, w)) for n in names]; low = np.zeros(6)
        for key, col, lab in (("first", BLUE, "先の人の勝ち"), ("second", ORANGE, "後の人の勝ち"), ("draw", GRAY, "引き分け")):
            v = np.array([q[key] for q in r]); ax.bar(range(6), v, .65, bottom=low, color=col, label=lab)
            for i in range(6):
                if v[i] > 6:
                    ax.text(i, low[i] + v[i] / 2, f"{round_half_up(v[i], 1)}", ha="center", va="center", fontsize=9.5, color=INK if key == "draw" else "white")
            low = low + v
        ax.set_xticks(range(6), [n.replace("で", "で\n") for n in names]); ax.set_title(w if w == "でたらめどうし" else "勝てる手と止める手を見る2人", fontsize=12); ax.set_ylim(0, 101)
    axes[0].set_ylabel("遊んだ回で割った%"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("勝ち負けと引き分けの分かれ方", y=1.02, fontsize=13)
    save(fig, "a3856_results.png", SRC.format("乱数の種 3849。16マスと25マスの盤の勝ち負けは、種 3856 で200,000回ずつ回した値"))

    # ---- 図3 ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True, gridspec_kw={"width_ratios": [4, 3, 1.3]})
    for ax, k in zip(axes, (3, 4, 5)):
        r = [q for q in grid if q["in_a_row"] == k]; ax.bar(range(len(r)), [q["draw"] for q in r], .62, color=GRAY)
        for i, q in enumerate(r):
            ax.text(i, q["draw"] + 1.2, f"{round_half_up(q['draw'], 1 if q['draw'] >= 1 else 2)}%", ha="center", fontsize=10.5)
        ax.set_xticks(range(len(r)), [q["board"] for q in r]); ax.set_xlim(-.6, len(r) - .4); ax.set_title(f"{k}つ並べる", fontsize=12); ax.set_ylim(0, 70)
    axes[0].set_ylabel("引き分けの割合（遊んだ回で割った%）"); fig.suptitle("でたらめどうしの引き分け（数えた盤では、広げると減り、並べる数を増やすと増えた）", y=1.02, fontsize=13)
    save(fig, "a3856_random_by_size.png", SRC.format("乱数の種 3849。図は全部数え上げた値"))


if __name__ == "__main__":
    main()
