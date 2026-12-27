"""3891 一筆で描ける12点の図の描き方は、線が12本・13本・14本と増えると、片方の端からそれぞれ何通りになり、同じ本数でも図によって何通り違うのか？

奇数の点が2つの、一筆で描ける図を全部使い、片方の端から始めて全部の線をなぞり切る道の順を、図ごとに全部数える。乱数は使わない。
"""
import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の一筆書きの図（記事3891、図を全部並べた数え上げ）"
r4 = lambda x: round_half_up(x, 4)
B34, B44 = grid_board(3, 4), grid_board(4, 4)
BOARDS = [("12点12線", B34, 12), ("12点13線", B34, 13), ("12点14線", B34, 14), ("12点15線", B34, 15), ("9点10線", grid_board(3, 3), 10),
          ("縦2横6の12点13線", grid_board(2, 6), 13), ("16点18線", B44, 18), ("16点20線", B44, 20), ("斜めも引ける12点14線", grid_board(3, 4, "triangle"), 14)]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def one_by_one(board, fig, start):
    """別の数え方：1本ずつたどって数える（なぞり切った道の数、止まるまでの道の全部の数）"""
    lines = [tuple(map(int, e)) for i, e in enumerate(board.lines) if int(fig) >> i & 1]; used = [False] * len(lines)

    def go(at, left):
        done = stop = 0; moved = False
        for i, (a, b) in enumerate(lines):
            if not used[i] and at in (a, b):
                used[i] = moved = True; x, y = go(b if at == a else a, left - 1); used[i] = False; done += x; stop += y
        return (done, stop) if moved else (int(left == 0), 1)
    return go(int(start), len(lines))


def count(board, use):
    figs, first, last = two_ends(board, all_figures(board, use))
    a, b = trace_all(board, figs, first, count=True), trace_all(board, figs, last, count=True)
    finish = (trace_all(board, figs, first)[:, 0] + trace_all(board, figs, last)[:, 0]) / 2
    return figs, first, last, a[:, 0], b[:, 0], a.sum(axis=1), 100 * finish


def summary(board, use):
    figs, _, _, ways, back, stops, finish = count(board, use)
    kinds, many = np.unique(ways, return_counts=True)
    return {"figures": len(figs), "lines_minus_points": use - board.n, "ways_to_figures": {f"{int(k)}通り": int(m) for k, m in zip(kinds, many)},
            "min": int(ways.min()), "max": int(ways.max()), "mean": r4(ways.mean()), "same_from_other_end": bool((ways == back).all()),
            "mean_of_all_stops": r4(stops.mean()), "ways_share_of_stops_pct": r4(100 * ways.sum() / stops.sum()), "finish_pct": r4(finish.mean()),
            "finish_by_ways": {f"{int(k)}通り": r4(finish[ways == k].mean()) for k in kinds},
            "finish_min_by_ways": {f"{int(k)}通り": r4(finish[ways == k].min()) for k in kinds}, "finish_max_by_ways": {f"{int(k)}通り": r4(finish[ways == k].max()) for k in kinds}}


def draw(ax, board, fig, ends, title):
    for i, (a, b) in enumerate(board.lines):
        if fig >> i & 1:
            ax.plot(*zip(board.xy[a], board.xy[b]), color=INK, lw=2, zorder=1)
    for v, (x, y) in enumerate(board.xy):
        ax.scatter(x, y, s=230 if v in ends else 45, color=GREEN if v in ends else INK, zorder=2)
    ax.set_title(title, fontsize=12); ax.set_xlim(-.4, 3.4); ax.set_ylim(-2.4, .4); ax.set_aspect("equal"); ax.axis("off")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["boards"] = {n: summary(b, k) for n, b, k in BOARDS}
    out["main"] = {n: out["boards"][n] for n in ("12点12線", "12点13線", "12点14線")}
    out["all_joined"] = {}
    for n in (5, 7):
        b = full_board(n); f = [(1 << b.size) - 1]; w = trace_all(b, f, [0], count=True)[0]
        out["all_joined"][f"{n}点を全部結んだ図"] = {"lines": b.size, "ways_from_one_point": int(w[0]), "finish_pct": r4(100 * trace_all(b, f, [0])[0, 0])}
    rows, per, same = [], [], []
    for name, b, k in BOARDS[:4]:
        figs, first, last, ways, _, stops, finish = count(b, k)
        for f, s, t, w, z, p in zip(figs, first, last, ways, stops, finish):
            per.append({"board": name, "figure": int(f), "end_a": int(s), "end_b": int(t), "ways": int(w), "all_stops": int(z), "finish_pct": r4(p)})
            same.append(one_by_one(b, f, s) == (int(w), int(z)))
    out["one_by_one_check"] = {"figures": len(same), "all_equal": all(same)}
    for name, r in out["boards"].items():
        rows += [{"board": name, "ways": k, "figures": m, "finish_pct": r["finish_by_ways"][k]} for k, m in r["ways_to_figures"].items()]
    write_csv(RES / "ways.csv", rows); write_csv(DATA / "per_figure.csv", per)
    (RES / "a3891_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2)); shown = []
    for name, b, k in BOARDS[1:3]:
        figs, first, last, ways, *_ = count(b, k)
        for w in np.unique(ways):
            i = np.nonzero(ways == w)[0][0]; shown.append((figs[i], (first[i], last[i]), f"{name}：{int(w)}通り"))
    for a, (f, e, t) in zip(ax, shown):
        draw(a, B34, f, e, t)
    ax[1].scatter([], [], s=130, color=GREEN, label="端（始めと終わりになる、奇数の点）"); ax[1].legend(loc="upper center", bbox_to_anchor=(1.1, -.02), frameon=False, fontsize=10)
    fig.suptitle("線の数が同じでも、片方の端からの描き方の数は図によって違う", fontsize=13, y=1.04)
    save(fig, "a3891_examples.png", SRC + "。それぞれの通り数の図のうち、並べた順で始めの1枚", y=-.08)

    fig, ax = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for a, (name, r) in zip(ax, out["main"].items()):
        k = [int(q[:-2]) for q in r["ways_to_figures"]]; v = [100 * m / r["figures"] for m in r["ways_to_figures"].values()]
        a.bar(k, v, 1.3, color=BLUE, label="一筆で描ける図のうちの割合"); a.set_title(f"{name}（{r['figures']}枚）"); a.set_xlim(0, 18); a.set_xticks(range(0, 19, 2)); a.set_xlabel("片方の端からの描き方（通り）")
        for x, h, m in zip(k, v, r["ways_to_figures"].values()):
            a.text(x, h + 1.5, f"{m}枚", ha="center")
    ax[0].set_ylabel("図の割合（%）"); ax[0].set_ylim(0, 112); ax[2].legend(frameon=False, loc="upper left", fontsize=10); fig.tight_layout()
    save(fig, "a3891_ways.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(per):
        ax.scatter(r["ways"], r["finish_pct"], s=34, color=LIGHT, zorder=1, label="図1枚ずつ（重なる図は同じ点）" if i == 0 else None)
    near = {"12点12線": (-14, 18), "12点13線": (10, -4), "12点14線": (10, 6), "12点15線": (-62, 8)}
    for i, (name, d) in enumerate(near.items()):
        r = out["boards"][name]; ax.scatter(r["mean"], r["finish_pct"], s=90, color=BLUE, zorder=2, label="線の数ごとの平均" if i == 0 else None)
        ax.annotate(name, (r["mean"], r["finish_pct"]), xytext=d, textcoords="offset points", fontsize=10)
    ax.set_xlim(0, 38); ax.set_ylim(0, 105); ax.set_xlabel("片方の端からの描き方（通り）"); ax.set_ylabel("でたらめになぞって描き切る割合（%）")
    ax.set_title("線の数をまたぐと、描き方の多い図ほど描き切りやすいわけではない"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a3891_ways_vs_finish.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k not in ("field_check", "main")}, ensure_ascii=False)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
