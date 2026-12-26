"""3811 1本で30度曲がる曲線12本と直線4本の箱は、45度の曲線8本と直線4本の箱より、でたらめな順で輪になる割合が何分の1で、作れる形は何種類多いのか？（模型の線路）

2つの箱の並べる順を全部数え、輪になる割合と形の数を比べる。直線の本数・曲線の角度・直線の長さも変える。
"""
import math
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *
from common import L, R, S, H, EPS

NO = 3811
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の模型の線路。並べる順を全部数えた値"


def nd(x, n=2):
    """図の字：四捨五入（いらない0は付けない）"""
    s = f"{round_half_up(x, n):.{n}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def text(one):
    return "".join("LRSH"[k] for k in one)


COLOR = {L: BLUE, R: PURPLE, S: ORANGE}


def draw_track(ax, one, deg=CURVE_DEG, lw=4.5):
    """並べ方1つの線路の絵。つなぎ目に短い線を入れる。始めの端は白い丸、最後の端は黒い丸（輪なら白い丸だけ）"""
    q, who = outline(one, deg); p, h = walk(one, deg); p, h = p[0], h[0] * np.radians(deg)
    for i, k in enumerate(one):
        e = q[np.r_[np.nonzero(who == i)[0], np.nonzero(who == i)[0][-1] + 1]]
        ax.plot(e[:, 0], e[:, 1], color=COLOR[int(k)], lw=lw, solid_capstyle="butt", zorder=2)
    n = np.c_[-np.sin(h), np.cos(h)] * .16
    for a, b in zip(p - n, p + n):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1, zorder=3)
    if np.hypot(*p[-1]) > EPS:
        ax.plot(*p[-1], "o", color=INK, ms=7, zorder=4)
    ax.plot(*p[0], "o", color="white", mec=INK, mew=1.5, ms=7, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")


def box(deg, n, straight=STRAIGHT):
    """1本で deg 度曲がる左の曲線（ちょうど1周分）と直線 n 本の箱"""
    c = 360 // deg; o = orders((c, 0, n, 0)); lp = o[is_loop(o, deg, straight)]; rep, cnt = shapes(lp)
    return {"deg": deg, "curves": c, "straights": n, "straight_length": straight, "orders": len(o), "loops": len(lp), "loops_pct": 100 * len(lp) / len(o), "shapes": len(rep), "shapes_mirror_apart": len(shapes(lp, False)[0]),
            "formula_opposite_pairs": math.comb(n // 2 + c // 2, c // 2), "shapes_touching": int(sum(crosses(x, deg)[0] for x in rep)), "orders_per_shape": cnt.tolist(), "rep": [text(x) for x in rep]}


def per_way(o, deg):
    """向きごとの直線の本数（並べ方, 向きの数）"""
    m = 360 // deg; h = np.cumsum(o == L, 1) % m
    return np.stack([((o == S) & (h == k)).sum(1) for k in range(m)], 1)


def loops_by_ways(o, deg):
    """端の場所を出さない確かめ：向きごとの直線の本数だけで、直線を足した矢印が0になるかを整数で見る（30度と45度）"""
    c = per_way(o, deg)
    if deg == 45:                                  # cos は（整数）＋（整数）×√2の半分
        one, root = np.array([1, 0, 0, 0, -1, 0, 0, 0]), np.array([0, 1, 0, -1, 0, -1, 0, 1]); q = 2
    else:                                          # cos の2倍は（整数）＋（整数）×√3
        one, root = np.array([2, 0, 1, 0, -1, 0, -2, 0, -1, 0, 1, 0]), np.array([0, 1, 0, 0, 0, -1, 0, -1, 0, 0, 0, 1]); q = 3
    return np.all([c @ np.roll(v, r) == 0 for v in (one, root) for r in (0, q)], axis=0)


def main():
    out = {"field_check": checked()}; a, b = box(45, 4), box(30, 4)
    out["main"] = {"box45": a, "box30": b, "one_over": a["loops_pct"] / b["loops_pct"], "more_shapes": b["shapes"] - a["shapes"]}
    rows = []
    for n in (2, 4, 6, 8):
        x, y = box(45, n), box(30, n); rows.append({"straights": n, "orders_45": x["orders"], "loops_45": x["loops"], "loops_pct_45": x["loops_pct"], "shapes_45": x["shapes"], "formula_45": x["formula_opposite_pairs"], "orders_30": y["orders"], "loops_30": y["loops"], "loops_pct_30": y["loops_pct"],
                                                    "shapes_30": y["shapes"], "formula_30": y["formula_opposite_pairs"], "one_over": x["loops_pct"] / y["loops_pct"], "shapes_mirror_apart_45": x["shapes_mirror_apart"], "shapes_mirror_apart_30": y["shapes_mirror_apart"], "shapes_touching": x["shapes_touching"] + y["shapes_touching"]})
    out["by_straights"] = rows
    keep = ("deg", "curves", "straights", "orders", "loops", "loops_pct", "shapes", "shapes_mirror_apart", "formula_opposite_pairs")
    out["by_degree"] = [{k: r[k] for k in keep} for d in (90, 60, 45, 36, 30) for n in (4, 6) for r in [box(d, n)]]
    out["by_length"] = [{"deg": d, **{k: r[k] for k in ("straight_length", "loops", "loops_pct", "shapes")}} for d in (45, 30) for st in (.7, 1., 1.2) for r in [box(d, 4, st)]]

    # ---- 直線6本：向き合う組だけでない輪 ----
    o = orders((12, 0, 6, 0)); lp = o[is_loop(o, 30)]; c = per_way(lp, 30); pair = (c[:, :6] == c[:, 6:]).all(1); rep, cnt = shapes(lp[~pair]); third = (c[~pair][:, :4] == c[~pair][:, 4:8]).all(1) & (c[~pair][:, 4:8] == c[~pair][:, 8:]).all(1)
    out["six_straights_30"] = {"loops": len(lp), "opposite_pairs": int(pair.sum()), "others": int((~pair).sum()), "others_three_ways_120": int(third.sum()), "others_shapes": len(rep), "others_rep": [text(x) for x in rep]}
    out["other_way"] = [{"deg": d, "straights": n, "same": int((loops_by_ways(q, d) == is_loop(q, d)).sum()), "orders": len(q)} for d, k in ((45, 8), (30, 12)) for n in (2, 4, 6, 8) for q in [orders((k, 0, n, 0))]]
    dump(out); wcsv(RES / "by_straights.csv", rows); wcsv(RES / "by_degree.csv", out["by_degree"])
    wcsv(DATA / "shapes.csv", [{"deg": r["deg"], "straights": 4, "shape": t, "orders": n} for r in (a, b) for t, n in zip(r["rep"], r["orders_per_shape"])])

    # ---- 図1：形の絵 ----
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.6))
    for row, r in zip(axes, (a, b)):
        for ax in row:
            ax.axis("off")
        for ax, t, n in zip(row, r["rep"], r["orders_per_shape"]):
            draw_track(ax, turned(one_order(t), r["deg"]), r["deg"]); ax.set_title(f"{n}通り", fontsize=11)
    lim = [max(ax.dataLim.width for ax in axes.ravel() if ax.has_data()), max(ax.dataLim.height for ax in axes.ravel() if ax.has_data())]
    for ax in axes.ravel():
        if ax.has_data():
            x0, y0 = (ax.dataLim.x0 + ax.dataLim.x1) / 2, (ax.dataLim.y0 + ax.dataLim.y1) / 2; ax.set_xlim(x0 - lim[0] * .53, x0 + lim[0] * .53); ax.set_ylim(y0 - lim[1] * .53, y0 + lim[1] * .53)
    fig.text(.01, .93, f"45度の曲線8本＋直線4本：{a['shapes']}種類", fontsize=13); fig.text(.01, .475, f"30度の曲線12本＋直線4本：{b['shapes']}種類", fontsize=13); fig.subplots_adjust(top=.86, hspace=.38, left=.01, right=.99, bottom=.05)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線"), Line2D([], [], color=INK, lw=1, label="つなぎ目"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="つなぎ始め")], loc="lower center", bbox_to_anchor=(.5, -.05), ncol=4, frameon=False)
    save(fig, f"a{NO}_shapes.png", SRC + "。「通り」は、その形になる並べる順の数", y=-.06)

    # ---- 図2：割合と形の数 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); x = np.arange(4)
    for q, key, t, top in ((ax[0], "loops_pct", "でたらめな順で輪になる割合", 12.6), (ax[1], "shapes", "作れる輪の形", 25)):
        for d, off, kw in ((45, -.2, dict(color=BLUE)), (30, .2, dict(color="white", edgecolor=BLUE, lw=1.6))):
            v = [r[f"{key}_{d}"] for r in rows]; q.bar(x + off, v, .36, label=f"{d}度の曲線{360 // d}本の箱", **kw)
            for i, y in enumerate(v):
                q.text(i + off, y + top * .015, nd(y, 2) if key == "loops_pct" else str(y), ha="center", fontsize=10)
        q.set_xticks(x); q.set_xticklabels([f"{r['straights']}本" for r in rows]); q.set_ylim(0, max(top, 1.12 * max(max(r[f"{key}_30"], r[f"{key}_45"]) for r in rows))); q.set_xlabel("直線の本数"); q.set_title(t, fontsize=12)
    ax[0].set_ylabel("並べる順の全部のうち（%）"); ax[1].set_ylabel("形（種類）"); ax[0].legend(frameon=False); ax[1].legend(frameon=False, loc="upper left"); fig.tight_layout(); save(fig, f"a{NO}_by_straights.png", SRC)

    # ---- 図3：向き合う組でない輪（直線6本） ----
    n = len(rep); fig, axes = plt.subplots(1, n, figsize=(4 * n + 1, 4.2), squeeze=False)
    for ax, t, m in zip(axes[0], rep, cnt):
        draw_track(ax, t, 30); ax.set_title(f"{m}通り", fontsize=11)
    fig.suptitle("30度の曲線12本＋直線6本：直線が120度おきの3つの向きに入る輪", y=1.02, fontsize=13)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線")], loc="lower center", bbox_to_anchor=(.5, -.04), ncol=2, frameon=False); save(fig, f"a{NO}_three_ways.png", SRC, y=-.05)


def turned(one, deg):
    """絵で細長い向きがそろうように、始めの部品だけを変える（形は同じ）。横に長くなる始め方のうち、いちばん早いもの"""
    best = None
    for k in range(len(one)):
        q = outline(np.roll(one, -k), deg)[0]; w = np.ptp(q[:, 0]) - np.ptp(q[:, 1])
        if best is None or w > best[0] + 1e-9:
            best = (w, k)
    return np.roll(one, -best[1])


if __name__ == "__main__":
    main()
