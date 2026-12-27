"""3885 12個の点を14本の線ででたらめにつないだ図は、何画で描ける図がいちばん多く、一筆で描けるのは何%なのか（一筆書きの図）

縦3・横4に並んだ12個の点の図を、線の数ごとに全部並べ、描くのに要る最少の画数を数える。
斜めの線も引ける点の並び、縦2・横6の並び、図の作り方を変えた値も並べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grid_board, all_figures, draw_figures, odd_points, strokes_needed, same_shape, field_check, rounded,
                    round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, GRAY, INK, GREEN)

SRC = "出典：作成者が置いた架空の点と線の図（記事3885）"
NO = 3885
r4 = lambda x: round_half_up(x, 4)


def tree_count(b, figs, batch=50_000):
    """図ごとの、全部の点をつなぐ木の選び方の数。木を先に選んでから線を足すと、この数に比例して出やすくなる"""
    out = []
    for i0 in range(0, len(figs), batch):
        g = figs[i0:i0 + batch]; m = np.zeros((len(g), b.n, b.n))
        for i, (x, y) in enumerate(b.lines):
            on = (g >> i & 1).astype(float)
            m[:, x, x] += on; m[:, y, y] += on; m[:, x, y] -= on; m[:, y, x] -= on
        out.append(np.round(np.linalg.det(m[:, 1:, 1:])))
    return np.concatenate(out)


def one_row(name, b, use, tree=True):
    f = all_figures(b, use); need = strokes_needed(b, f); c = np.bincount(need, minlength=8)[1:8]
    row = {"board": name, "points": b.n, "lines_possible": b.size, "lines_used": use, "figures": len(f),
           "one_stroke_figures": int(c[0]), "one_stroke_pct": r4(100 * c[0] / len(f))}
    row.update({f"strokes_{k}_pct": r4(100 * c[k - 1] / len(f)) for k in range(2, 8)})
    row["most_common_strokes"] = int(c.argmax()) + 1
    row["mean_strokes"] = r4(need.mean())
    if tree:
        w = tree_count(b, f); row["tree_first_one_stroke_pct"] = r4(100 * w[need == 1].sum() / w.sum())
        row["tree_first_three_strokes_pct"] = r4(100 * w[need == 3].sum() / w.sum())
    return row, f, need


def band(hit, n):
    p = 100 * hit / n; h = 1.96 * (p * (100 - p) / n) ** 0.5
    return {"pct": r4(p), "low95": r4(p - h), "high95": r4(p + h)}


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
    b = grid_board(3, 4); rows = []; keep = {}
    for use in range(11, 18):
        row, f, need = one_row("縦3横4", b, use); sh = same_shape(3, 4, f)
        shapes = int(sh.max()) + 1; one = len(np.unique(sh[need == 1]))
        row.update({"shapes": shapes, "one_stroke_shapes": one, "one_stroke_pct_by_shape": r4(100 * one / shapes)})
        rows.append(row); keep[use] = (f, need)
    out["by_lines"] = rows; out["main"] = next(r for r in rows if r["lines_used"] == 14)

    flat = [one_row("縦2横6", grid_board(2, 6), use)[0] for use in range(11, 17)]
    slant = [one_row("縦3横4・右下への斜めも引ける", grid_board(3, 4, "triangle"), use, tree=use in (13, 14, 15))[0] for use in range(11, 24)]
    out["flat_2x6"], out["with_slanted"] = flat, slant

    f, need = keep[14]; draws = []
    for q in range(6):
        seed = [NO, 1] if q == 0 else [NO * 100 + q, 1]
        g = draw_figures(b, 14, 8_000, np.random.default_rng(seed)); n = strokes_needed(b, g)
        draws.append({"seed": f"{seed[0]}と{seed[1]}", "draws": len(g), "one_stroke": band(int((n == 1).sum()), len(g)),
                      "three_strokes": band(int((n == 3).sum()), len(g)), "different_figures": len(np.unique(g))})
    out["random_draws"] = draws
    with open(RES / "a3885_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_lines.csv", rows); write_csv(RES / "other_boards.csv", flat + [{k: r.get(k, "") for k in flat[0]} for r in slant])
    write_csv(DATA / "figures_14_lines.csv", [{"figure": i + 1, "strokes": int(k), "lines": " ".join(f"{x + 1}-{y + 1}" for j, (x, y) in enumerate(b.lines) if int(v) >> j & 1)} for i, (v, k) in enumerate(zip(f, need))])

    # 図1：画数ごとの見本（並べ上げた順で始めの1枚）
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.6)); fig.subplots_adjust(left=0.01, right=0.99)
    for k in range(1, 6):
        c = int((need == k).sum()); draw_board(ax[k - 1], b, f[need == k][0], f"{k}画（{c}枚）")
    fig.suptitle("14本の線でつないだ図の見本（白い大きい丸＝集まる線が奇数の点）", y=1.06, fontsize=13)
    save(fig, "a3885_examples.png", SRC + "。画数ごとに、並べ上げた順で始めの1枚")

    # 図2：線の数ごとの画数の分かれ方
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.7), sharey=True)
    for a, use in zip(ax, (12, 13, 14, 15)):
        r = rows[use - 11]; v = [r["one_stroke_pct"]] + [r[f"strokes_{k}_pct"] for k in range(2, 6)]
        for k, x in enumerate(v, 1):
            a.bar(k, x, color=GREEN if k == 1 else BLUE, width=0.72, label="一筆で描ける図" if k == 1 else ("2画以上の図" if k == 2 else None))
            a.text(k, x + 1, f"{x:.1f}", ha="center", fontsize=9)
        a.set_title(f"線{use}本（{r['figures']:,}枚）", fontsize=11.5); a.set_xticks(range(1, 6)); a.set_xlabel("描くのに要る画数"); a.set_ylim(0, 74)
    ax[0].set_ylabel("図の割合（%）"); ax[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("12〜15本のどれでも3画がいちばん多い（縦横の線だけの12点）", y=1.03)
    fig.tight_layout(); save(fig, "a3885_strokes_share.png", SRC + "。12本の6画（1枚）は棒を省いた")

    # 図3：一筆の割合は、斜めの線を引けるかで逆に動く
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1, 1.6]})
    use = [12, 13, 14, 15]; v = [rows[u - 11]["one_stroke_pct"] for u in use]; t = [rows[u - 11]["tree_first_one_stroke_pct"] for u in use]
    for off, w, c, lab in ((-0.2, v, GREEN, "どの図も1票"), (0.2, t, GRAY, "木を先に選んで線を足す作り方")):
        ax[0].bar(np.array(use) + off, w, color=c, width=0.38, label=lab)
        for u, x in zip(use, w):
            ax[0].text(u + off, x + 0.12, f"{x:.2f}", ha="center", fontsize=9)
    ax[0].set_title("縦と横の線だけ（全部で17本）", fontsize=12); ax[0].legend(fontsize=8.5, frameon=False)
    few = [r for r in slant if r["lines_used"] <= 20]; u2 = [r["lines_used"] for r in few]; v2 = [r["one_stroke_pct"] for r in few]
    ax[1].bar(u2, v2, color=GREEN, width=0.62, label="どの図も1票")
    for u, x in zip(u2, v2):
        ax[1].text(u, x + 0.12, f"{x:.2f}", ha="center", fontsize=9)
    ax[1].set_title("右下への斜めも引ける（全部で23本）", fontsize=12); ax[1].legend(fontsize=8.5, frameon=False, loc="upper left")
    for a in ax:
        a.set_xlabel("使う線の数（本）"); a.set_ylabel("一筆で描ける図の割合（%）")
    ax[0].set_xticks(use); ax[1].set_xticks(u2); ax[0].set_ylim(0, 9); ax[1].set_ylim(0, 9)
    fig.suptitle("線を増やすと一筆の割合が減るか増えるかは、斜めの線も引けるかで逆になる", y=1.02)
    fig.tight_layout(); save(fig, "a3885_one_stroke_by_lines.png", SRC + "。右の図は20本までを描いた")


if __name__ == "__main__":
    main()
