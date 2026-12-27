"""3886 点を9個・12個・16個と増やし、引ける線の約8割を引くと、一筆で描ける図の割合は何分の1に減るのか（一筆書きの図）

縦3横3・縦3横4・縦4横4に並んだ点の図を、引ける線の約8割の本数で全部並べ、一筆で描ける図を数える。
引く割合（7割・9割、線1本ちがい）、点の並び、図の作り方を変えた値も並べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grid_board, all_figures, draw_figures, odd_points, strokes_needed, same_shape, field_check, rounded,
                    round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, GRAY, INK, GREEN)

SRC = "出典：作成者が置いた架空の点と線の図（記事3886）"
NO = 3886
r4 = lambda x: round_half_up(x, 4)
BOARDS = [(3, 3), (3, 4), (4, 4), (4, 5)]


def tree_count(b, figs, batch=50_000):
    """図ごとの、全部の点をつなぐ木の選び方の数。木を先に選んでから線を足すと、この数に比例して出やすくなる"""
    out = []
    for i0 in range(0, len(figs), batch):
        g = figs[i0:i0 + batch]; m = np.zeros((len(g), b.n, b.n))
        for i, (x, y) in enumerate(b.lines):
            on = (g >> i & 1).astype(float)
            m[:, x, x] += on; m[:, y, y] += on; m[:, x, y] -= on; m[:, y, x] -= on
        out.append(np.linalg.det(m[:, 1:, 1:]))
    return np.round(np.concatenate(out))


def expected_pct(n):
    """目安の式：奇数の点の数が偶数になる組み合わせが、どれも同じ割合で出るとしたときの、0か2つの割合"""
    return 100 * (1 + n * (n - 1) / 2) / 2 ** (n - 1)


def one_row(b, use, name, extra=False):
    f = all_figures(b, use); one = strokes_needed(b, f) == 1; c = int(one.sum())
    row = {"board": name, "points": b.n, "lines_possible": b.size, "lines_used": use, "used_pct": r4(100 * use / b.size),
           "figures": len(f), "one_stroke_figures": c, "one_stroke_pct": r4(100 * c / len(f)), "one_in": r4(len(f) / c) if c else "",
           "rule_of_thumb_pct": r4(expected_pct(b.n))}
    if extra:
        w = tree_count(b, f); row["tree_first_one_stroke_pct"] = r4(100 * w[one].sum() / w.sum()); row["_"] = (f, one)
    return row


def steps(rows):
    """となりの点の数へ増やしたとき、割合が何分の1になるか（丸める前の値で割る）"""
    p = [r["one_stroke_figures"] / r["figures"] for r in rows]
    return [r4(a / c) if c else None for a, c in zip(p, p[1:])]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def draw_board(ax, b, fig, title):
    """図を1枚描く。奇数の点は大きい丸"""
    xy = np.array(b.xy, dtype=float); odd = odd_points(b, [fig])[0]
    for i, (x, y) in enumerate(b.lines):
        if int(fig) >> i & 1:
            ax.plot(xy[[x, y], 0], xy[[x, y], 1], color=INK, lw=2, zorder=1)
    ax.scatter(xy[~odd, 0], xy[~odd, 1], s=22, color=INK, zorder=2)
    ax.scatter(xy[odd, 0], xy[odd, 1], s=130, facecolor="white", edgecolor=INK, lw=1.8, zorder=3)
    ax.set_title(title, fontsize=11); ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.12)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    boards = {h * w: (grid_board(h, w), f"縦{h}横{w}") for h, w in BOARDS}
    main_rows, keep = [], {}
    for n, (b, nm) in boards.items():
        r = one_row(b, int(0.8 * b.size + 0.5), nm, extra=True); f, one = r.pop("_"); keep[n] = f[one]
        if n < 20:
            h = 3 if n < 16 else 4; sh = same_shape(h, n // h, f); r["shapes"], r["one_stroke_shapes"] = int(sh.max()) + 1, len(np.unique(sh[one]))
        else:
            r["shapes"] = r["one_stroke_shapes"] = ""
        main_rows.append(r)
    out["main"] = main_rows; out["main_one_nth"] = steps(main_rows)
    p = [r["tree_first_one_stroke_pct"] for r in main_rows]; out["tree_first_one_nth"] = [r4(a / c) for a, c in zip(p, p[1:])]
    p = [expected_pct(n) for n in boards]; out["rule_of_thumb_one_nth"] = [r4(a / c) for a, c in zip(p, p[1:])]

    share = []
    for s in (0.7, 0.75, 0.8, 0.9):
        rows = [one_row(b, int(s * b.size + 0.5), nm) for n, (b, nm) in boards.items() if n < 20]
        for r in rows:
            share.append({"share": s, **r})
        out[f"share_{round(100 * s)}pct_one_nth"] = steps(rows)
    out["by_share"] = share

    every = [one_row(b, u, nm) for n, (b, nm) in boards.items() if n < 20 for u in range(n - 1, b.size + 1)]
    out["by_every_line_count"] = every

    flat = [one_row(grid_board(2, n // 2), max(n - 1, int(0.8 * grid_board(2, n // 2).size + 0.5)), f"縦2横{n // 2}") for n in (10, 12, 16, 20)]
    slant = [one_row(grid_board(h, w, "triangle"), int(0.8 * grid_board(h, w, "triangle").size + 0.5), f"縦{h}横{w}・右下への斜めも引ける") for h, w in BOARDS[:2]]
    out["flat_boards"], out["with_slanted"] = flat, slant
    out["flat_one_nth"], out["with_slanted_one_nth"] = steps(flat), steps(slant)

    draws = []
    for q in range(6):
        row = {"seed": f"{NO if q == 0 else NO * 100 + q}と点の数", "draws_each": 20_000}
        for n in (9, 12, 16):
            b = boards[n][0]; g = draw_figures(b, int(0.8 * b.size + 0.5), 20_000, np.random.default_rng([NO if q == 0 else NO * 100 + q, n]))
            row[f"points{n}_one_stroke_pct"] = r4(100 * (strokes_needed(b, g) == 1).mean())
        draws.append(row)
    out["random_draws"] = draws
    with open(RES / "a3886_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "main_boards.csv", main_rows); write_csv(RES / "by_share.csv", share); write_csv(RES / "other_boards.csv", flat + slant)
    write_csv(DATA / "by_every_line_count.csv", every)

    # 図1：一筆で描ける図の見本
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6)); fig.subplots_adjust(left=0.01, right=0.99)
    for a, n in zip(ax, (9, 12, 16)):
        r = next(r for r in main_rows if r["points"] == n)
        draw_board(a, boards[n][0], keep[n][0], f"{n}点・線{r['lines_used']}本\n一筆の図は{r['figures']:,}枚のうち{r['one_stroke_figures']}枚")
    fig.suptitle("一筆で描ける図の見本（白い大きい丸＝集まる線が奇数の点）", y=1.06, fontsize=13)
    save(fig, "a3886_examples.png", SRC + "。どれも、並べ上げた順で始めの1枚")

    # 図2：主な値と、目安の式
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); x = np.arange(4); v = [r["one_stroke_pct"] for r in main_rows]
    ax.bar(x, v, color=GREEN, width=0.55, label="数え上げた割合"); ax.hlines([r["rule_of_thumb_pct"] for r in main_rows], x - 0.36, x + 0.36, color=INK, ls=":", lw=2, label="目安の式（どの組み合わせも同じ割合のとき）")
    for i, (a, r) in enumerate(zip(v, main_rows)):
        ax.text(i, (a if a > 1 else r["rule_of_thumb_pct"]) + 0.25, f"{a:.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['points']}点\n（{r['lines_possible']}本中{r['lines_used']}本）" for r in main_rows]); ax.set_ylabel("一筆で描ける図の割合（%）"); ax.set_ylim(0, 16)
    ax.set_title("点を増やすと、約8割の線では一筆の図が急に減る"); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3886_share_by_points.png", SRC)

    # 図3：線を引く割合をどう決めるかで変わる
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, n in zip(ax, (9, 12, 16)):
        rows = [r for r in every if r["points"] == n]; mainu = int(0.8 * boards[n][0].size + 0.5)
        for r in rows:
            m = r["lines_used"] == mainu
            a.bar(r["lines_used"], r["one_stroke_pct"], color=GREEN if m else GRAY, width=0.7)
            a.text(r["lines_used"], r["one_stroke_pct"] + 0.4, f"{r['one_stroke_pct']:.1f}" if r["one_stroke_pct"] >= 1 or r["one_stroke_figures"] == 0 else f"{r['one_stroke_pct']:.2f}", ha="center", fontsize=8 if n < 16 else 6.5)
        a.set_title(f"{n}点（引ける線{boards[n][0].size}本）", fontsize=11.5); a.set_ylim(0, 20); a.set_xticks([r["lines_used"] for r in rows]); a.tick_params(axis="x", labelsize=8.5); a.set_xlabel("使う線の数（本）")
    ax[0].set_ylabel("一筆で描ける図の割合（%）")
    ax[0].bar(0, 0, color=GREEN, label="約8割（主な値）"); ax[0].bar(0, 0, color=GRAY, label="ほかの本数"); ax[0].set_xlim(7.3, 12.7); ax[0].legend(frameon=False, fontsize=9)
    fig.suptitle("約8割から線の数を変えると、一筆の図の割合も大きく変わる", y=1.02); fig.tight_layout()
    save(fig, "a3886_by_line_count.png", SRC)


if __name__ == "__main__":
    main()
