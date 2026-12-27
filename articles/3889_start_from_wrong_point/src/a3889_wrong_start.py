"""3889 一筆で描ける図を、始めるべき2つの点からでなく、ほかの点から始めると、残る線は平均何本から何本に増えるのか？

縦3・横4の12点に14本の線を引いた図のうち、一筆で描ける10枚を全部使う。
2つの端（奇数の点）から始めた回と、残りの10点から始めた回とで、でたらめになぞったときの残る線を、起こりうる道を全部たどって出す。
乱数は、最後の20万回の確かめだけに使う（種 [3889, 1]）。
"""
import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の一筆書きの図（記事3889、図を全部並べた数え上げ）"
r4 = lambda x: round_half_up(x, 4)
B34, B44 = grid_board(3, 4), grid_board(4, 4)
BOARDS = [("9点10線", grid_board(3, 3), 10), ("12点12線", B34, 12), ("12点13線", B34, 13), ("12点14線", B34, 14),
          ("12点15線", B34, 15), ("縦2横6の12点13線", grid_board(2, 6), 13), ("16点18線", B44, 18), ("16点20線", B44, 20),
          ("斜めも引ける12点14線", grid_board(3, 4, "triangle"), 14)]
CHECK_RUNS = 200_000


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def starts(board, figs, first, last):
    """図の番号と始めの点の組。端でない点だけ"""
    fi = np.repeat(np.arange(len(figs)), board.n); st = np.tile(np.arange(board.n), len(figs))
    ok = (st != first[fi]) & (st != last[fi])
    return fi[ok], st[ok]


def both(board, use, rule):
    """2つの端から始めた表（図ごとに両端の平均）と、ほかの点から始めた表"""
    figs, first, last = two_ends(board, all_figures(board, use))
    ends = (trace_all(board, figs, first, rule) + trace_all(board, figs, last, rule)) / 2
    fi, st = starts(board, figs, first, last)
    return figs, first, last, ends, fi, st, trace_all(board, figs[fi], st, rule)


def summary(ends, other, fi):
    e, o = left_mean(ends), left_mean(other)
    least = np.array([np.nonzero(row > 0)[0][0] for row in other])
    return {"figures": len(ends), "other_starts": len(other), "left_mean_ends": r4(e.mean()), "left_mean_other": r4(o.mean()),
            "times": r4(o.mean() / e.mean()) if e.mean() > 0 else None,
            "ends_left_0_or_1_pct": r4(100 * ends[:, :2].sum(axis=1).mean()), "other_left_0_or_1_pct": r4(100 * other[:, :2].sum(axis=1).mean()),
            "ends_finish_pct": r4(100 * ends[:, 0].mean()), "other_finish_pct": r4(100 * other[:, 0].mean()),
            "other_start_min": r4(o.min()), "other_start_max": r4(o.max()),
            "best_tracing_left_min": int(least.min()), "best_tracing_left_max": int(least.max()),
            "other_starts_not_more_than_ends": int((o <= e[fi] + 1e-9).sum())}


def draw(ax, board, fig, ends, value):
    for i, (a, b) in enumerate(board.lines):
        if fig >> i & 1:
            ax.plot(*zip(board.xy[a], board.xy[b]), color=INK, lw=2, zorder=1)
    for v, (x, y) in enumerate(board.xy):
        end = v in ends
        ax.scatter(x, y, s=900 if end else 560, color=BLUE if end else PURPLE, zorder=2)
        ax.text(x, y, f"{round_half_up(value[v], 1):.1f}", color="white", ha="center", va="center", fontsize=10, zorder=3)
    ax.set_xlim(-.45, board.xy[-1][0] + .45); ax.set_ylim(board.xy[-1][1] - .45, .45); ax.set_aspect("equal"); ax.axis("off")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    figs, first, last, ends, fi, st, other = both(B34, 14, "random")
    out["main"] = summary(ends, other, fi)
    out["main"]["left_share_ends_pct"] = [r4(100 * v) for v in ends.mean(axis=0)]
    out["main"]["left_share_other_pct"] = [r4(100 * v) for v in other.mean(axis=0)]
    L = left_mean(other); deg = degrees(B34, figs)[fi, st]
    mid = np.isin(st, [5, 6]); corner = np.isin(st, [0, 3, 8, 11])
    group = lambda m: {"starts": int(m.sum()), "left_mean": r4(L[m].mean()), "min": r4(L[m].min()), "max": r4(L[m].max())} if m.any() else {"starts": 0}
    out["by_place"] = {"四隅": group(corner), "四隅を除くふち": group(~mid & ~corner), "ふち全部": group(~mid), "真ん中": group(mid)}
    out["by_lines_at_start"] = {f"{d}本": group(deg == d) for d in np.unique(deg)}
    shape = same_shape(3, 4, figs); e = left_mean(ends)
    out["by_shape"] = [{"figures": int((shape == z).sum()), "first_figure": int(figs[shape == z][0]), "left_mean_ends": r4(e[shape == z].mean()),
                        "left_mean_other": r4(L[shape[fi] == z].mean())} for z in range(shape.max() + 1)]
    out["shape_one_vote"] = {k: r4(np.mean([e[shape == z].mean() if k == "ends" else L[shape[fi] == z].mean() for z in range(shape.max() + 1)])) for k in ("ends", "other")}

    rows = []
    for name, b, k in BOARDS:
        for rule, word in (("random", "でたらめ"), ("later", "行き止まりを後回し")):
            t = both(b, k, rule)
            rows.append({"board": name, "tracing": word, **summary(t[3], t[6], t[4])})
    write_csv(RES / "boards.csv", rows); out["boards"] = rows
    write_csv(DATA / "per_start.csv", [{"figure": int(figs[f]), "start_point": int(v), "is_end": 0, "lines_at_start": int(d), "left_mean": r4(x)} for f, v, d, x in zip(fi, st, deg, L)]
              + [{"figure": int(figs[i]), "start_point": int(p), "is_end": 1, "lines_at_start": int(degrees(B34, figs)[i, p]), "left_mean": r4(e[i])} for i in range(len(figs)) for p in (first[i], last[i])])

    rng = np.random.default_rng([3889, 1]); pick = rng.integers(0, len(fi), CHECK_RUNS)
    rest = ones(trace_random(B34, figs[fi[pick]], st[pick], rng)); h = 1.96 * rest.std(ddof=1) / CHECK_RUNS ** .5
    out["random_check_other"] = {"runs": CHECK_RUNS, "left_mean": r4(rest.mean()), "low": r4(rest.mean() - h), "high": r4(rest.mean() + h), "finished_runs": int((rest == 0).sum())}
    (RES / "a3889_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
    for z, a in enumerate(ax):
        i = np.nonzero(shape == z)[0][0]; val = np.full(12, e[i]); val[st[fi == i]] = L[fi == i]
        draw(a, B34, figs[i], (first[i], last[i]), val); a.set_title(f"形{'ABC'[z]}（同じ形が{(shape == z).sum()}枚）", fontsize=12)
    ax[1].scatter([], [], s=110, color=BLUE, label="始めるべき2つの点（奇数の点）"); ax[1].scatter([], [], s=70, color=PURPLE, label="ほかの点")
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("その点からでたらめになぞり始めると、平均で何本残るか（12点14線、一筆で描ける図の3つの形）", fontsize=13)
    save(fig, "a3889_shapes.png", SRC + "。形ごとに番号のいちばん若い1枚", y=-.06)

    fig, ax = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True); x = np.arange(15)
    a, b = 100 * ends.mean(axis=0), 100 * other.mean(axis=0)
    ax[0].bar(x[1:], a[1:], color=BLUE, label="描き残した"); ax[0].bar(0, a[0], color=GREEN, label="描き切れた")
    ax[1].bar(x, b, color=PURPLE, label="ほかの点から始めた")
    ax[0].axvline(left_mean(ends).mean(), color=INK, ls=":", label="平均"); ax[1].axvline(L.mean(), color=INK, ls=":", label="平均")
    ax[0].set_title("始めるべき2つの点から"); ax[1].set_title("ほかの10点から")
    for q, v in zip(ax, (a, b)):
        q.set_ylabel("起きる割合（%）"); q.legend(frameon=False); q.set_ylim(0, v.max() * 1.18)
        for i, h in enumerate(v):
            if h > 0:
                q.text(i, h + v.max() * .02, f"{round_half_up(h, 1)}", ha="center", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xlabel("止まったときに残っている線（本）"); fig.tight_layout()
    save(fig, "a3889_left_lines.png", SRC + "。12点14線の一筆で描ける図10枚")

    R = [r for r in rows if r["tracing"] == "でたらめ"]; y = np.arange(len(R))
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh(y - .2, [r["left_mean_ends"] for r in R], .38, color=BLUE, label="始めるべき2つの点から")
    ax.barh(y + .2, [r["left_mean_other"] for r in R], .38, color=PURPLE, label="ほかの点から")
    for i, r in enumerate(R):
        for d, k in ((-.2, "left_mean_ends"), (.2, "left_mean_other")):
            ax.text(r[k] + .1, i + d, f"{round_half_up(r[k], 2)}", va="center", fontsize=9)
    ax.set_yticks(y, [f"{r['board']}（{r['figures']:,}枚）" for r in R]); ax.invert_yaxis(); ax.set_xlim(0, 10.5)
    ax.set_xlabel("残る線の平均（本）"); ax.set_title("ためした9つの図では、どれもほかの点から始めるほうが多く残った"); ax.legend(frameon=False, loc="upper right")
    save(fig, "a3889_boards.png", SRC + "。どれも一筆で描ける図を全部使った値")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
