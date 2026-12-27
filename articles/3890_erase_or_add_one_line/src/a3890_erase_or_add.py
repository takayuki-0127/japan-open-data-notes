"""3890 一筆では描けない12点14線の図のうち、線を1本消せば描けるのは何%で、空いた所に1本足せば描けるのは何%なのか？

縦3・横4の12点に14本の線を引いた、つながった図603枚のうち、一筆で描けない593枚を全部使う。
線を1本ずつ消し、空いた所へ1本ずつ足して、つながったまま一筆で描ける図になるかを全部ためす。乱数は使わない。
"""
import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の一筆書きの図（記事3890、図を全部並べた数え上げ）"
r4 = lambda x: round_half_up(x, 4)
B34, B44, B26 = grid_board(3, 4), grid_board(4, 4), grid_board(2, 6)
BOARDS = [("12点12線", B34, 12), ("12点13線", B34, 13), ("12点14線", B34, 14), ("12点15線", B34, 15), ("9点10線", grid_board(3, 3), 10),
          ("縦2横6の12点13線", B26, 13), ("16点18線", B44, 18), ("16点20線", B44, 20), ("斜めも引ける12点14線", grid_board(3, 4, "triangle"), 14)]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def try_one_line(board, use):
    """一筆で描けない図の、奇数の点の数と、うまくいく線の数（消す・つながりを問わず消す・となりに足す）と、どの2点でも足せるか"""
    figs = all_figures(board, use); odd = odd_points(board, figs).sum(axis=1)
    figs, odd = figs[odd > 2], odd[odd > 2]
    cut, loose, add = (np.zeros(len(figs), dtype=np.int64) for _ in range(3))
    for i in range(board.size):
        new = figs ^ (np.int64(1) << i); has = (figs >> i & 1) == 1
        good = odd_points(board, new).sum(axis=1) <= 2
        loose += has & good; add += ~has & good
        hit = np.nonzero(has & good)[0]
        cut[hit] += connected(board, new[hit])
    pair = {tuple(map(int, e)): i for i, e in enumerate(board.lines)}; spot = odd_points(board, figs); anywhere = np.zeros(len(figs), bool)
    for x in range(board.n):
        for y in range(x + 1, board.n):
            free = (figs >> pair[x, y] & 1) == 0 if (x, y) in pair else True
            anywhere |= (odd == 4) & spot[:, x] & spot[:, y] & free
    return figs, odd, cut, loose, add, anywhere


def summary(board, use):
    figs, odd, cut, loose, add, anywhere = try_one_line(board, use); pct = lambda m: r4(100 * np.mean(m)); four = odd == 4
    return {"figures_not_one_stroke": len(figs), "erase_ok": int((cut > 0).sum()), "erase_pct": pct(cut > 0), "add_ok": int((add > 0).sum()), "add_pct": pct(add > 0),
            "both": int(((cut > 0) & (add > 0)).sum()), "either_pct": pct((cut > 0) | (add > 0)),
            "odd4_figures": int(four.sum()), "odd4_pct": pct(four), "odd4_erase_pct": pct(cut[four] > 0), "odd4_add_pct": pct(add[four] > 0),
            "odd6up_ok": int(((cut + add)[~four] > 0).sum()), "erase_ignoring_connection_pct": pct(loose > 0), "add_any_two_points_pct": pct(anywhere),
            "random_erase_pct": r4(100 * cut.mean() / use), "random_add_pct": r4(100 * add.mean() / (board.size - use)) if board.size > use else None}


def from_other_side(board, use):
    """別の数え方：一筆で描ける図の側から、1本足す・1本消して戻れる、一筆で描けない図を集める"""
    def one(k):
        f = all_figures(board, k); return set(f[odd_points(board, f).sum(axis=1) <= 2].tolist())
    base = one(use); bits = [1 << i for i in range(board.size)]
    lots = set(all_figures(board, use).tolist())
    erase = {f | b for f in one(use - 1) for b in bits if not f & b} - base
    add = {f ^ b for f in one(use + 1) for b in bits if f & b and (f ^ b) in lots} - base
    return {"erase_ok": len(erase), "add_ok": len(add)}


def draw(ax, board, fig, extra, color, title):
    odd = odd_points(board, [fig])[0]
    for i, (a, b) in enumerate(board.lines):
        if i == extra:
            ax.plot(*zip(board.xy[a], board.xy[b]), color=color, lw=4, ls=(0, (1.2, .8)), zorder=1)
        elif fig >> i & 1:
            ax.plot(*zip(board.xy[a], board.xy[b]), color=INK, lw=2, zorder=1)
    for v, (x, y) in enumerate(board.xy):
        ax.scatter(x, y, s=230 if odd[v] else 45, color=INK, zorder=2)
    ax.set_title(title, fontsize=11.5); ax.set_xlim(-.4, 3.4); ax.set_ylim(-2.4, .4); ax.set_aspect("equal"); ax.axis("off")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows = [{"board": n, **summary(b, k)} for n, b, k in BOARDS]
    out["main"] = rows[2]; out["boards"] = rows; write_csv(RES / "boards.csv", rows)
    out["other_side_check"] = {n: from_other_side(b, k) for n, b, k in BOARDS[:4]}
    out["other_side_equal"] = all(out["other_side_check"][r["board"]] == {"erase_ok": r["erase_ok"], "add_ok": r["add_ok"]} for r in rows[:4])
    figs, odd, cut, loose, add, anywhere = try_one_line(B34, 14)
    out["erase_ways"] = {f"{k}本": int((cut == k).sum()) for k in np.unique(cut)}; out["add_ways"] = {f"{k}か所": int((add == k).sum()) for k in np.unique(add)}
    out["by_odd_points"] = [{"odd_points": int(o), "figures": int((odd == o).sum()), "erase_ok": int((cut[odd == o] > 0).sum()), "add_ok": int((add[odd == o] > 0).sum())} for o in np.unique(odd)]
    write_csv(DATA / "per_figure.csv", [{"figure": int(f), "odd_points": int(o), "erase_ways": int(c), "add_ways": int(a)} for f, o, c, a in zip(figs, odd, cut, add)])
    (RES / "a3890_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    def hit(i, take):
        for q in range(17):
            has = figs[i] >> q & 1; new = figs[i] ^ (np.int64(1) << q)
            if has == take and odd_points(B34, [new]).sum() <= 2 and connected(B34, [new])[0]:
                return q
    p = np.nonzero((cut > 0) & (add == 0))[0][0]; q = np.nonzero((add > 0) & (cut == 0))[0][0]; z = np.nonzero((odd == 4) & (add == 0) & (cut == 0))[0][0]
    draw(ax[0], B34, figs[p], hit(p, 1), ORANGE, "消せば描ける図"); draw(ax[1], B34, figs[q], hit(q, 0), PURPLE, "足せば描ける図"); draw(ax[2], B34, figs[z], -1, INK, "奇数の点が4つでも、どちらもできない図")
    for c, t in ((ORANGE, "消す線"), (PURPLE, "足す線")):
        ax[1].plot([], [], color=c, lw=4, ls=(0, (1.2, .8)), label=t)
    ax[1].scatter([], [], s=130, color=INK, label="奇数の点（直す前）"); ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False, fontsize=10)
    save(fig, "a3890_examples.png", SRC + "。12点14線。それぞれ条件に合う図のうち、並べた順で始めの1枚", y=-.06)

    fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(4); R = rows[:4]
    for d, k, c, t in ((-.2, "erase_pct", ORANGE, "1本消せば描ける"), (.2, "add_pct", PURPLE, "となりどうしの空いた所に1本足せば描ける")):
        v = [r[k] for r in R]; ax.bar(x + d, v, .38, color=c, label=t)
        for i, h in enumerate(v):
            ax.text(i + d, h + .3, f"{round_half_up(h, 1)}", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{r['board']}\n（{r['figures_not_one_stroke']:,}枚）" for r in R]); ax.set_ylabel("一筆で描けない図のうちの割合（%）"); ax.set_ylim(0, 20)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.0), fontsize=10); ax.set_title("縦3・横4の点では、12線だけ足すほうが多く、13〜15線は消すほうが多い")
    save(fig, "a3890_by_lines.png", SRC)

    m = rows[2]; fig, ax = plt.subplots(figsize=(8.5, 3.9))
    items = [("消す（つながったまま）", m["erase_pct"], ORANGE), ("消す（離れてもよい）", m["erase_ignoring_connection_pct"], GRAY),
             ("足す（となりどうしだけ）", m["add_pct"], PURPLE), ("足す（どの2点を結んでもよい）", m["add_any_two_points_pct"], GRAY)]
    for i, (t, v, c) in enumerate(items):
        ax.barh(i, v, .6, color=c); ax.text(v + .4, i, f"{round_half_up(v, 1)}%", va="center")
    ax.set_yticks(range(4), [t for t, _, _ in items]); ax.invert_yaxis(); ax.set_xlim(0, 30); ax.set_xlabel("一筆で描けない12点14線の図593枚のうちの割合（%）")
    for c, t in ((ORANGE, "主な決まり（消す）"), (PURPLE, "主な決まり（足す）"), (GRAY, "決まりを1つゆるめた値")):
        ax.barh([0], [0], color=c, label=t)
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.4, -.17), ncol=3); ax.set_title("足してよい所を広げると、足すほうが多くなる")
    save(fig, "a3890_rules.png", SRC, y=-.12)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
