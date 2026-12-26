"""3801 曲線8本（全部左へ）と直線4本を、でたらめな順につなぐと、端がぴったり戻って輪になるのは何%なのか？（模型の線路）

並べる順の全部を数え、式の値と照らす。直線の本数・曲線の角度・直線の長さを変えた値と、でたらめに並べた確かめも出す。
"""
import csv
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (orders, is_loop, ends, walk, outline, shapes, crosses, shuffled, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    BASIC, CURVE_DEG, STRAIGHT, SHUFFLES, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

NO = 3801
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
        ax.plot(*p[-1], "o", color=INK, ms=8, zorder=4); ax.plot(*p[0], "o", color="white", mec=INK, mew=1.6, ms=8, zorder=5)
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
        hs += [Line2D([], [], ls="", marker="o", color="white", mec=INK, mew=1.6, ms=8, label="最初の端"), Line2D([], [], ls="", marker="o", color=INK, ms=8, label="最後の端")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=10, bbox_to_anchor=(.5, y))


def box(counts, deg=CURVE_DEG, straight=STRAIGHT):
    """箱の並べる順の全部と、輪になるか"""
    o = orders(counts); return o, is_loop(o, deg, straight)


def formula(curves, straights):
    """直線が偶数本のとき、向き合う2つの向きに同じ数ずつ入る並べ方の数（奇数本なら0）"""
    k = straights // 2
    return 0 if straights % 2 else comb(k + curves // 2, k)


def row(counts, deg=CURVE_DEG, straight=STRAIGHT):
    o, l = box(counts, deg, straight)
    return {"curve_deg": deg, "curves": counts[0], "straights": counts[2], "straight_length": float(straight), "orders": len(o), "loops": int(l.sum()),
            "loop_pct": 100 * float(l.mean()), "one_in": len(o) / int(l.sum()) if l.any() else "", "formula_loops": formula(counts[0], counts[2])}


def slots(one):
    """直線が向いている向き（0〜7。1つは45度）ごとの本数"""
    h = np.r_[0, np.cumsum(one == 0)][:-1] % 8
    return np.bincount(h[one == 2], minlength=8)


def main():
    o, l = box(BASIC); rep, cnt = shapes(o[l]); names = ("細長い輪", "中間の輪", "四角ふうの輪")
    even = np.array([(slots(x)[:4] == slots(x)[4:]).all() for x in o])
    run8 = np.array(["左" * 8 in text(x) for x in o])
    out = {"main": row(BASIC), "shapes": [{"name": n, "order": text(r), "orders": int(c), "crosses_itself": crosses(r)[0]} for n, r, c in zip(names, rep, cnt)],
           "even_rule_same_orders": int((even == l).sum()), "eight_curves_in_a_row": int(run8.sum()), "eight_curves_in_a_row_loops": int((run8 & l).sum()),
           "same_heading_orders": int(ends(o)[1].sum())}
    by_n = [row((8, 0, n, 0)) for n in range(1, 13)]; by_deg = [row((c, 0, 4, 0), d) for d, c in ((90, 4), (60, 6), (45, 8), (36, 10), (30, 12))]
    by_len = [row(BASIC, straight=s) for s in (.5, .7, 1., 1.2, 2.)]
    draw = [{"seed": f"{FIELD_SEED}" if i == 0 else f"{FIELD_SEED * 100 + i}", "shuffles": SHUFFLES,
             "loops": int(is_loop(shuffled(BASIC, SHUFFLES, np.random.default_rng([FIELD_SEED if i == 0 else FIELD_SEED * 100 + i, 0]))).sum())} for i in range(6)]
    for r in draw:
        r["loop_pct"] = 100 * r["loops"] / SHUFFLES
    p = float(l.mean()); sd = 100 * (p * (1 - p) / SHUFFLES) ** .5
    out |= {"by_straights": by_n, "by_curve_deg": by_deg, "by_straight_length": by_len, "shuffle_check": draw, "shuffle_sd_points": sd,
            "shuffle_far_in_sd": max(abs(r["loop_pct"] - 100 * p) / sd for r in draw), "drop_4_to_6": by_n[3]["loop_pct"] / by_n[5]["loop_pct"], "drop_4_to_12": by_n[3]["loop_pct"] / by_n[11]["loop_pct"]}
    dump(out)
    wcsv(RES / "by_straights.csv", by_n); wcsv(RES / "by_curve_deg.csv", by_deg); wcsv(RES / "shuffle_check.csv", draw)
    g = ends(o)[0]
    wcsv(DATA / "all_495_orders.csv", [{"no": i + 1, "order": text(x), "gap_in_radius": float(abs(round(g[i], 9))), "loop": int(l[i])} for i, x in enumerate(o)])

    # ---- 図1：輪になる3つの形と、ならない並べ方 ----
    bad = o[run8][0]; first = shuffled(BASIC, SHUFFLES, np.random.default_rng([FIELD_SEED, 0]))[0]
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.6))
    for ax, r, n, c in zip(axs, rep, names, cnt):
        track(ax, r); ax.set_title(f"輪になる：{n}\n（495通りのうち{c}通り）", fontsize=10.5)
    track(axs[3], bad, marks=True); axs[3].set_title("ならない：曲線8本を続け、\nそのあとに直線4本", fontsize=10.5)
    track(axs[4], first, marks=True); axs[4].set_title("ならない：でたらめに\n並べた1回目", fontsize=10.5)
    same_scale(fig, axs); key(fig, -.08, marks=True); save(fig, f"a{NO}_loops.png", SRC + "（でたらめな1回目は乱数の種 3801）", y=-.1)

    # ---- 図2：直線の本数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); v = by_n[1::2]; x = np.arange(len(v))
    ax.bar(x, [r["loop_pct"] for r in v], color=[BLUE if r["straights"] == 4 else GRAY for r in v], width=.62)
    for i, r in enumerate(v):
        ax.text(i, r["loop_pct"] + .2, f"{dec(r['loop_pct'])}%\n{r['loops']}÷{r['orders']:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{r['straights']}本" for r in v]); ax.set_xlabel("曲線8本といっしょに使う直線の本数（奇数本はどれも0%）"); ax.set_ylabel("輪になる割合（%）"); ax.set_ylim(0, 13)
    ax.set_title("直線を足すと、でたらめな順で輪になる割合は急に下がる")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="主な場（直線4本）"), plt.Rectangle((0, 0), 1, 1, color=GRAY, label="本数を変えた値")], frameon=False)
    save(fig, f"a{NO}_by_straights.png", SRC)

    # ---- 図3：曲線の角度 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); x = np.arange(len(by_deg))
    ax.bar(x, [r["loop_pct"] for r in by_deg], color=[BLUE if r["curve_deg"] == 45 else GRAY for r in by_deg], width=.62)
    for i, r in enumerate(by_deg):
        ax.text(i, r["loop_pct"] + .15, f"{dec(r['loop_pct'])}%\n{r['loops']}÷{r['orders']:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{r['curve_deg']}度\n（曲線{r['curves']}本）" for r in by_deg]); ax.set_xlabel("曲線1本で曲がる角度（1周分の本数を入れ、直線は4本のまま）"); ax.set_ylabel("輪になる割合（%）"); ax.set_ylim(0, 10.4)
    ax.set_title("1本で曲がる角度が小さいほど、輪になる割合は低い")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="主な場（45度）"), plt.Rectangle((0, 0), 1, 1, color=GRAY, label="角度を変えた値")], frameon=False)
    save(fig, f"a{NO}_by_curve_deg.png", SRC, y=-.07)


if __name__ == "__main__":
    main()
