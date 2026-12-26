"""3803 直線の長さが曲線の半径と同じとき、曲線8本＋直線4本の箱に、左と右の曲線を2本ずつ足すと、でたらめな順で輪になる割合は何分の1になり、作れる形は何倍に増えるのか？（模型の線路）

2つの箱の並べる順を全部数える。足す本数と、直線の長さを変えた値も数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (orders, is_loop, walk, outline, shapes, crosses, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    BASIC, BOTH, CURVE_DEG, STRAIGHT, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

NO = 3803
SRC = f"出典：作成者が置いた架空の模型の線路（記事{NO}）。並べ方を全部数えた値"
LENGTHS = (.5, .7, .9, 1., 1.1, 1.2, 2 ** .5, 2.)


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


def far_near(one, straight=STRAIGHT):
    """4つ以上離れた部品どうしの、いちばん近い所の長さ"""
    q, who = outline(one, CURVE_DEG, straight); q = q[:-1]; m = len(one); g = np.abs(who[:, None] - who[None]); g = np.minimum(g, m - g)
    return float(np.hypot(*np.moveaxis(q[:, None] - q[None], -1, 0))[g >= 4].min())


def loop_by_integers(o, part=50_000):
    """確かめ：場所を「整数＋整数×（2の平方根÷2）」のまま足して、輪になるかを見る（直線の長さ1、曲線45度）"""
    sn = np.array([(0, 0), (0, 1), (1, 0), (0, 1), (0, 0), (0, -1), (-1, 0), (0, -1)]); cs = sn[(np.arange(8) + 2) % 8]; out = []
    for i in range(0, len(o), part):
        q = o[i:i + part]; h1 = np.cumsum(np.where(q == 0, 1, np.where(q == 1, -1, 0)), axis=1) % 8; h0 = np.c_[np.zeros(len(q), int), h1[:, :-1]]
        st, lf = (q == 2)[..., None], (q == 0)[..., None]
        dx = np.where(st, cs[h0], np.where(lf, sn[h1] - sn[h0], sn[h0] - sn[h1])); dy = np.where(st, sn[h0], np.where(lf, cs[h0] - cs[h1], cs[h1] - cs[h0]))
        out.append((dx.sum(1) == 0).all(1) & (dy.sum(1) == 0).all(1) & (h1[:, -1] == 0))
    return np.concatenate(out)


def row(name, o, straight=STRAIGHT):
    l = is_loop(o, CURVE_DEG, straight); r, c = shapes(o[l]) if l.any() else ([], []); n = np.bincount(o[0], minlength=4)
    return {"box": name, "left": int(n[0]), "right": int(n[1]), "straights": int(n[2]), "straight_length": float(straight), "orders": len(o), "loops": int(l.sum()), "loop_pct": 100 * float(l.mean()),
            "shapes": len(r), "shapes_mirror_apart": len(shapes(o[l], mirror=False)[0]) if l.any() else 0, "crossing_shapes": sum(crosses(x, CURVE_DEG, straight)[0] for x in r)}, l, r, c


def main():
    o0, o2 = orders(BASIC), orders(BOTH)
    a, _, _, _ = row("もとの箱", o0); b, l2, rep, cnt = row("左右を2本ずつ足す", o2)
    boxes = [a, row("左右を1本ずつ足す", orders((9, 1, 4, 0)))[0], b, row("左右を3本ずつ足す", orders((11, 3, 4, 0)))[0], row("直線を4本足す", orders((8, 0, 8, 0)))[0]]
    for r in boxes:
        r["one_over"] = a["loop_pct"] / r["loop_pct"] if r["loops"] else ""
    two = [row(f"左右2本ずつ＋直線{n}本", orders((10, 2, n, 0)))[0] | {"base_loop_pct": (w := row("", orders((8, 0, n, 0)))[0])["loop_pct"], "base_shapes": w["shapes"]} for n in (0, 2, 6)]
    two.insert(2, b | {"base_loop_pct": a["loop_pct"], "base_shapes": a["shapes"]})
    for r in two:
        r["box"] = f"左右2本ずつ＋直線{r['straights']}本"; r["one_over"] = r["base_loop_pct"] / r["loop_pct"]; r["times_shapes"] = r["shapes"] / r["base_shapes"]
    lens, keep = [], {}
    for s in LENGTHS:
        r, l, q, _ = row("左右を2本ずつ足す", o2, s); r["base_loops"] = int(is_loop(o0, CURVE_DEG, s).sum()); r["one_over"] = a["loop_pct"] / r["loop_pct"]; r["times_shapes"] = r["shapes"] / a["shapes"]; lens.append(r); keep[s] = l
    small = [row(n, orders(c), s)[0] for n, c in (("左右を1本ずつ足す", (9, 1, 4, 0)), ("左右を3本ずつ足す", (11, 3, 4, 0))) for s in (.7, 1.2)]
    gone = l2 & ~keep[.7]; gr, gc = shapes(o2[gone])
    dump({"main": {"base": a, "added": b, "one_over": a["loop_pct"] / b["loop_pct"], "times_shapes": b["shapes"] / a["shapes"], "times_mirror_apart": b["shapes_mirror_apart"] / a["shapes_mirror_apart"],
                   "nearest_4_apart": min(far_near(x) for x in rep), "orders_per_shape_min": int(cnt.min()), "orders_per_shape_max": int(cnt.max())},
          "boxes": boxes, "two_each_by_straights": two, "by_straight_length": lens, "one_or_three_each_other_length": small,
          "integer_check": [{"left": c[0], "right": c[1], "straights": c[2], "orders": len(q := orders(c)), "same": int((loop_by_integers(q) == is_loop(q)).sum())} for c in (BASIC, (9, 1, 4, 0), BOTH, (11, 3, 4, 0))],
          "only_when_straight_is_radius": {"orders": int(gone.sum()), "shapes": [{"order": text(x), "orders": int(c)} for x, c in zip(gr, gc)], "loops_only_at_0.7": int((keep[.7] & ~l2).sum())}})
    wcsv(RES / "boxes.csv", [{k: v for k, v in r.items()} for r in boxes]); wcsv(RES / "by_straight_length.csv", lens); wcsv(RES / "two_each_by_straights.csv", two)
    wcsv(DATA / "shapes_23.csv", [{"shape": i + 1, "order": text(x), "orders": int(c), "only_when_straight_is_radius": int(any((x == g).all() for g in gr))} for i, (x, c) in enumerate(zip(rep, cnt))])

    # ---- 図1：23種類 ----
    fig, axs = plt.subplots(3, 8, figsize=(14, 6.4)); axs = axs.ravel()
    for ax in axs:
        ax.axis("off")
    for i, x in enumerate(rep):
        track(axs[i], x, lw=3.4, tick=.17); axs[i].set_title(f"{i + 1}（{cnt[i]}通り）" + ("＊" if any((x == g).all() for g in gr) else ""), fontsize=10.5)
    fig.suptitle("左右の曲線を2本ずつ足した箱で作れる23種類（かっこは並べ順の数。＊は直線が半径と同じ長さだからできる形）", y=1.0, fontsize=12.5); same_scale(fig, axs, .91); key(fig, -.05, right=True); save(fig, f"a{NO}_23_shapes.png", SRC, y=-.06)

    # ---- 図2：足し方 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.5)); x = np.arange(5)
    lab = ["もとの箱", "左右1本ずつ\n足す", "左右2本ずつ\n足す", "左右3本ずつ\n足す", "直線4本を\n足す"]
    st = [dict(color=BLUE, ec=BLUE), dict(color=GRAY, ec=GRAY), dict(color="white", ec=BLUE), dict(color=GRAY, ec=GRAY), dict(color=GRAY, ec=GRAY)]
    for i, r in enumerate(boxes):
        ax.bar(i, r["loop_pct"], width=.62, lw=2, **st[i]); bx.bar(i, r["shapes"], width=.62, lw=2, **st[i])
        ax.text(i, r["loop_pct"] + .06, f"{dec(r['loop_pct'])}%", ha="center", fontsize=9.5); bx.text(i, r["shapes"] + .5, f"{r['shapes']}種類", ha="center", fontsize=9.5)
    ax.set_ylim(0, 3.5); bx.set_ylim(0, 26); ax.set_ylabel("でたらめな順で輪になる割合（%）"); bx.set_ylabel("作れる輪の形（種類）")
    for q in (ax, bx):
        q.set_xticks(x, lab, fontsize=9)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec=BLUE, label="もとの箱"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE, lw=2, label="左右2本ずつ足した箱"), plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec=GRAY, label="ほかの足し方")], frameon=False)
    ax.set_title("割合は、この4つの足し方ではどれも下がる", fontsize=12); bx.set_title("形は、1本ずつ足すと1種類に減る", fontsize=12); fig.tight_layout(); save(fig, f"a{NO}_ways_to_add.png", SRC)

    # ---- 図3：直線の長さ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); x = np.arange(len(lens))
    ax.bar(x, [r["shapes"] for r in lens], color=["white" if r["straight_length"] == 1 else GRAY for r in lens], edgecolor=[BLUE if r["straight_length"] == 1 else GRAY for r in lens], lw=2, width=.62)
    for i, r in enumerate(lens):
        ax.text(i, r["shapes"] + .7, f"{r['shapes']}種類\n{dec(r['loop_pct'])}%", ha="center", fontsize=9)
    ax.set_xticks(x, [dec(r["straight_length"]) for r in lens]); ax.set_ylim(0, 47); ax.set_xlabel("直線の長さ（曲線の半径を1とする）"); ax.set_ylabel("作れる輪の形（種類）"); ax.set_title("左右2本ずつ足した箱の形の数は、直線の長さで動く（下の%は輪になる割合）", fontsize=12)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE, lw=2, label="主な場（直線の長さ＝半径）"), plt.Rectangle((0, 0), 1, 1, color=GRAY, label="長さを変えた値")], frameon=False, loc="upper left"); save(fig, f"a{NO}_straight_length.png", SRC)


if __name__ == "__main__":
    main()
