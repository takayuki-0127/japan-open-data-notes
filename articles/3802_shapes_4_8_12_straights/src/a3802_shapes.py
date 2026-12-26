"""3802 曲線8本に足す直線を4本・8本・12本と増やすと、作れる輪の形は何種類ずつになるのか？（模型の線路）

輪になる並べ順を全部出し、回す・裏返す・逆にたどる・始めの部品を変えると重なるものを1種類にまとめて数える。
"""
import csv
import json
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from common import (orders, is_loop, walk, outline, shapes, crosses, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    CURVE_DEG, STRAIGHT, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

NO = 3802
SRC = f"出典：作成者が置いた架空の模型の線路（記事{NO}）。並べ方を全部数えた値"


def text(one):
    """並べ方を、左・右・直の字にする"""
    return "".join("左右直半"[k] for k in one)


def dec(x, n=4):
    """図の字：四捨五入"""
    v = round_half_up(x, n)
    return str(int(v)) if v == int(v) else f"{v:.{n}f}".rstrip("0")


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def track(ax, one, lw=5, tick=.13, deg=CURVE_DEG, marks=False):
    """線路の絵：左の曲線は青、右の曲線は紫、直線はだいだい。つなぎ目に短い線を入れる"""
    q, who = outline(one, deg); p, h = walk(one, deg); p, h = p[0], np.radians(deg) * h[0]
    for i, k in enumerate(one):
        j = np.nonzero(who == i)[0]; e = q[j[0]:j[-1] + 2]
        ax.plot(e[:, 0], e[:, 1], color=(BLUE, PURPLE, ORANGE)[k], lw=lw, solid_capstyle="butt", zorder=2)
    for (x, y), a in zip(p, h):
        ax.plot([x - tick * np.sin(a), x + tick * np.sin(a)], [y + tick * np.cos(a), y - tick * np.cos(a)], color=INK, lw=.9, zorder=3)
    if marks:
        ax.plot(*p[0], "o", color=INK, ms=8, zorder=4); ax.plot(*p[-1], "s", color="white", mec=INK, mew=1.6, ms=8, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")


def same_scale(fig, axs, top=.86):
    """どの絵も同じ縮め方にそろえ、枠の真ん中に置く"""
    axs = [a for a in np.ravel(axs) if a.lines]; half = 1.08 * max(max(a.dataLim.width, a.dataLim.height) for a in axs) / 2
    for a in axs:
        x, y = (a.dataLim.x0 + a.dataLim.x1) / 2, (a.dataLim.y0 + a.dataLim.y1) / 2; a.set_xlim(x - half, x + half); a.set_ylim(y - half, y + half)
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=top, wspace=.05, hspace=.2)


def key(fig, y, right=False, marks=False):
    """線路の絵の凡例"""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, lw=5, label="曲線（左へ）")] + ([Line2D([], [], color=PURPLE, lw=5, label="曲線（右へ）")] if right else []) + [Line2D([], [], color=ORANGE, lw=5, label="直線")]
    if marks:
        hs += [Line2D([], [], ls="", marker="o", color=INK, ms=8, label="最初の端"), Line2D([], [], ls="", marker="s", color="white", mec=INK, mew=1.6, ms=8, label="最後の端")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=10, bbox_to_anchor=(.5, y))


def box(counts, deg=CURVE_DEG, straight=STRAIGHT):
    """箱の並べる順の全部と、輪になるか"""
    o = orders(counts); return o, is_loop(o, deg, straight)


def ring_count(k, mirror=True):
    """式の側：4つの向きに直線の組を k 組置き、回す（と裏返す）で同じものをまとめた数"""
    seen = set()
    for t in product(range(k + 1), repeat=4):
        if sum(t) == k:
            ways = [t[i:] + t[:i] for i in range(4)]
            seen.add(min(ways + [w[::-1] for w in ways] if mirror else ways))
    return len(seen)


def row(counts, deg=CURVE_DEG, straight=STRAIGHT):
    o, l = box(counts, deg, straight); r, c = shapes(o[l])
    return {"curve_deg": deg, "curves": counts[0], "straights": counts[2], "straight_length": float(straight), "orders": len(o), "loops": int(l.sum()), "loop_pct": 100 * float(l.mean()),
            "shapes": len(r), "shapes_mirror_apart": len(shapes(o[l], mirror=False)[0]), "crossing_shapes": sum(crosses(x, deg, straight)[0] for x in r),
            "orders_per_shape_min": int(c.min()), "orders_per_shape_max": int(c.max())}, r, c


def groups(one):
    """4つの向きに入った直線の組の数（向き合う2つの向きで1組ずつ）"""
    h = np.cumsum(one == 0) % 4
    return "・".join(str(v // 2) for v in np.bincount(h[one == 2], minlength=4))


def main():
    got = {n: row((8, 0, n, 0)) for n in (4, 6, 8, 10, 12)}; rows = [v[0] for v in got.values()]
    for r in rows:
        r["formula_shapes"] = ring_count(r["straights"] // 2); r["formula_mirror_apart"] = ring_count(r["straights"] // 2, False)
    m = {r["straights"]: r for r in rows}
    per = [{"straights": n, "shape": i + 1, "order": text(x), "pairs_in_4_directions": groups(x), "orders": int(c), "pct_of_loops": 100 * int(c) / int(got[n][2].sum())} for n in (4, 8, 12) for i, (x, c) in enumerate(zip(got[n][1], got[n][2]))]
    kinds = {n: {str(k): int((got[n][2] == k).sum()) for k in np.unique(got[n][2])} for n in got}
    other = [row((6, 0, n, 0), 60)[0] for n in (4, 8, 12)] + [row((12, 0, n, 0), 30)[0] for n in (4, 8)] + [row((8, 0, n, 0), 45, s)[0] for s in (.7, 1.2) for n in (4, 8, 12)]
    dump({"main": rows, "times_4_to_12_shapes": m[12]["shapes"] / m[4]["shapes"], "times_4_to_12_mirror_apart": m[12]["shapes_mirror_apart"] / m[4]["shapes_mirror_apart"],
          "loop_pct_4_over_12": m[4]["loop_pct"] / m[12]["loop_pct"], "formula_14_16": [ring_count(7), ring_count(8)], "shapes_by_orders": kinds, "other_rules": other})
    wcsv(RES / "by_straights.csv", rows); wcsv(RES / "orders_per_shape.csv", per); wcsv(RES / "other_rules.csv", other)
    wcsv(DATA / "loops_12_straights.csv", [{"no": i + 1, "order": text(x)} for i, x in enumerate((lambda o, l: o[l])(*box((8, 0, 12, 0))))])

    # ---- 図1：直線4本と8本 ----
    fig, axs = plt.subplots(2, 6, figsize=(13, 5.4)); axs = axs.ravel()
    for ax in axs:
        ax.axis("off")
    cells = [(axs[i], 4, i) for i in range(3)] + [(axs[3 + i], 8, i) for i in range(8)]
    for ax, n, i in cells:
        track(ax, got[n][1][i], lw=4); ax.set_title(f"直線{n}本の{i + 1}（{got[n][2][i]}通り）", fontsize=10.5)
    fig.suptitle("直線4本なら3種類、8本なら8種類（かっこは、その形になる並べ順の数）", y=1.0); same_scale(fig, axs, .9); key(fig, -.05); save(fig, f"a{NO}_shapes_4_and_8.png", SRC, y=-.06)

    # ---- 図2：直線12本 ----
    fig, axs = plt.subplots(2, 8, figsize=(14, 5.2))
    for i, ax in enumerate(axs.ravel()):
        track(ax, got[12][1][i], lw=3.4, tick=.24); ax.set_title(f"{i + 1}（{got[12][2][i]}通り）", fontsize=10.5)
    fig.suptitle("直線12本なら16種類（かっこは、その形になる並べ順の数）", y=1.0); same_scale(fig, axs, .9); key(fig, -.05); save(fig, f"a{NO}_shapes_12.png", SRC, y=-.06)

    # ---- 図3：形の数と、出会いやすさ ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3)); x = np.arange(5); col = [BLUE if r["straights"] in (4, 8, 12) else GRAY for r in rows]; lab = [f"{r['straights']}本" for r in rows]
    ax.bar(x, [r["shapes"] for r in rows], color=col, width=.62); bx.bar(x, [r["loop_pct"] for r in rows], color=col, width=.62)
    for i, r in enumerate(rows):
        ax.text(i, r["shapes"] + .25, f"{r['shapes']}種類", ha="center", fontsize=10); bx.text(i, r["loop_pct"] + .05, f"{dec(r['loop_pct'])}%", ha="center", fontsize=10)
    ax.set_ylim(0, 18); bx.set_ylim(0, 3.5); ax.set_ylabel("作れる輪の形（種類）"); bx.set_ylabel("でたらめな順で輪になる割合（%）"); ax.set_title("作れる形は増える", fontsize=12); bx.set_title("でたらめな順で出会う割合は下がる", fontsize=12)
    for a in (ax, bx):
        a.set_xticks(x, lab); a.set_xlabel("曲線8本といっしょに使う直線の本数")
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="直線4本・8本・12本"), plt.Rectangle((0, 0), 1, 1, color=GRAY, label="間の本数")], frameon=False)
    fig.tight_layout(); save(fig, f"a{NO}_count_and_rate.png", SRC)


if __name__ == "__main__":
    main()
