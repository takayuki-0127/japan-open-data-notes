"""3807 同じ曲線8本と直線12本で作る輪のうち、囲む広さがいちばん広い形は、いちばん狭い形の何倍なのか？（模型の線路）

左へ曲げた曲線8本と直線12本を並べる順125,970通りの全部から輪になる形を拾い、線路の真ん中の線が囲む広さを出す。乱数は使わない。
"""
import csv
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (orders, is_loop, shapes, area, crosses, outline, q_inv, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, L, R, S, H, RES, DATA, save, BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3807）。並べる順の全部を数え上げた値"


def pct(a, b):
    return 100 * float(a) / float(b)


def text(one):
    return "".join("LRSH"[k] for k in one)


def show(v, nd=4):
    """表と図に書く値：小数4桁に四捨五入し、余分な0を取る"""
    if isinstance(v, (float, np.floating)):
        s = f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".")
        return "0" if s == "-0" else s
    return str(v)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); keys = list(rows[0])
        w.writerow(keys)
        for r in rows:
            w.writerow([show(r[k]) for k in keys])


def draw_track(ax, one, points, ticks, lw=4.0, cut=16):
    """線路の絵：部品ごとに色を変え、つなぎ目に短い線を入れる。points は部品ごとに cut 点＋最後の端"""
    tone = {L: BLUE, R: PURPLE, S: ORANGE, H: GREEN}
    for i, k in enumerate(one):
        q = points[i * cut:(i + 1) * cut + 1]
        ax.plot(q[:, 0], q[:, 1], color=tone[int(k)], lw=lw, solid_capstyle="butt", zorder=2)
    for i in ticks:
        a, b = points[max(i * cut - 1, 0)], points[min(i * cut + 1, len(points) - 1)]
        d = (b - a) / np.hypot(*(b - a)); n = np.array([-d[1], d[0]]) * 0.14
        p = points[i * cut]
        ax.plot([p[0] - n[0], p[0] + n[0]], [p[1] - n[1], p[1] + n[1]], color=INK, lw=1.0, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")

def sides(one):
    """8つの向きに置いた直線の本数"""
    head = np.r_[0, np.cumsum(one == L)][:-1] % 8
    return [int(((one == S) & (head == d)).sum()) for d in range(8)]


def area_formula(t, straight=1.0):
    """向き合う組の数 t（4つの向き）から出す広さ：直線だけの多角形＋直線の長さの合計＋円周率"""
    s = np.sin(np.radians(45))
    poly = t[0] * t[2] + t[1] * t[3] + s * (t[0] * t[1] + t[1] * t[2] + t[2] * t[3] + t[3] * t[0])
    return poly * straight ** 2 + 2 * sum(t) * straight + np.pi


def splits(m):
    """4つの向きに m 組を置く置き方。回す・裏返すで重なるものは1つにまとめる"""
    seen = set()
    for t in itertools.product(range(m + 1), repeat=4):
        if sum(t) == m:
            seen.add(min(min(t[i:] + t[:i], t[::-1][i:] + t[::-1][:i]) for i in range(4)))
    return sorted(seen)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, keep = [], {}
    for st in (1.0, 0.7, 1.2):
        for n in (4, 6, 8, 10, 12):
            o = orders((8, 0, n, 0)); lp = o[is_loop(o, straight=st)]
            rep, cnt = shapes(lp); a = area(rep, straight=st); al = area(lp, straight=st)
            keep[st, n] = (rep, cnt, a)
            rows.append({"straight_length": st, "straights": n, "orders": len(o), "loop_orders": len(lp), "shapes": len(rep),
                         "narrowest": float(a.min()), "widest": float(a.max()), "times": float(a.max() / a.min()),
                         "narrowest_formula": n * st + np.pi, "median_of_shapes": q_inv(a, .5), "mean_of_loop_orders": float(al.mean())})
    out["by_straights"] = rows
    write_csv(RES / "by_straights.csv", rows)

    rep, cnt, a = keep[1.0, 12]; i = np.argsort(np.round(a, 9), kind="stable"); rep, cnt, a = rep[i], cnt[i], a[i]
    around = 12 + 2 * np.pi; circle = around ** 2 / (4 * np.pi)
    each, diff = [], []
    for no, (x, c, v) in enumerate(zip(rep, cnt, a), 1):
        s = sides(x); t = s[:4]; diff.append(abs(area_formula(t) - v))
        each.append({"shape_no": no, "parts": text(x), "pairs_by_direction": "・".join(map(str, t)), "opposite_sides_equal": s[:4] == s[4:],
                     "area": float(v), "times_of_narrowest": float(v / a[0]), "orders": int(c), "crosses": crosses(x)[0]})
    write_csv(DATA / "shapes_12.csv", each)
    out["main"] = {"narrowest": float(a[0]), "widest": float(a[-1]), "times": float(a[-1] / a[0]), "shapes": len(a),
                   "median_of_shapes": q_inv(a, .5), "second_and_third": [float(a[1]), float(a[2])], "from_third": len(a) - 2,
                   "times_from_third": float(a[-1] / a[2]), "times_from_second": float(a[-1] / a[1]), "around": around, "circle_same_around": circle,
                   "widest_pct_of_circle": 100 * float(a[-1]) / circle, "narrowest_pct_of_circle": 100 * float(a[0]) / circle,
                   "largest_gap_from_formula": float(max(diff)), "shapes_that_cross": sum(r["crosses"] for r in each)}
    out["shapes_12"] = each

    # ---- 式だけで、本数を増やす ----
    more = []
    for m in range(1, 11):
        v = [area_formula(t) for t in splits(m)]; w = splits(m)[int(np.argmax(np.round(v, 9)))]
        more.append({"straights": 2 * m, "shapes": len(v), "narrowest": float(min(v)), "widest": float(max(v)), "times": float(max(v) / min(v)),
                     "widest_pairs": "・".join(map(str, w))})
    out["formula_by_straights"] = more
    write_csv(RES / "formula_by_straights.csv", more)

    # ---- 曲線を折れ線で近づけて確かめる ----
    fine = []
    for st in (1.0, 1.2):
        r2, _, a2 = keep[st, 12]
        for cut in (16, 32, 64, 128):
            b = []
            for x in r2:
                q, _ = outline(x, straight=st, cut=cut)
                b.append(0.5 * abs(float((q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]).sum())))
            b = np.array(b)
            fine.append({"straight_length": st, "cut": cut, "times": float(b.max() / b.min()), "largest_gap": float(np.abs(b - a2).max())})
    out["polyline"] = fine

    # ---- 図1：いちばん狭い形・真ん中・いちばん広い形 ----
    mid = int(np.argmin(np.abs(a - q_inv(a, .5)))); pick = [0, mid, len(a) - 1]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    for ax, j, name in zip(axes, pick, ("いちばん狭い", "真ん中の値の形", "いちばん広い")):
        p, _ = outline(rep[j]); d = np.diff(p[::16], axis=0); k = int(np.argmax(rep[j] == S))
        ang = -np.arctan2(d[k, 1], d[k, 0]); c, s = np.cos(ang), np.sin(ang); p = (p - p.mean(axis=0)) @ np.array([[c, s], [-s, c]])
        ax.fill(p[:, 0], p[:, 1], color=LIGHT, alpha=0.45, lw=0, zorder=1)
        draw_track(ax, rep[j], p, range(20))
        ax.set_xlim(-4.4, 4.4); ax.set_ylim(-3.6, 3.6)
        ax.set_title(f"{name}\n広さ{show(float(a[j]))}", fontsize=11)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線"),
                        Line2D([], [], color=INK, lw=1, label="つなぎ目"), Line2D([], [], color=LIGHT, lw=8, label="囲む広さ")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(f"曲線8本と直線12本の輪：いちばん広い形は、いちばん狭い形の{show(float(a[-1] / a[0]))}倍", y=1.02)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.1)
    save(fig, "a3807_three_shapes.png", SRC + "。広さは曲線の半径を1とした値", y=-0.03)

    # ---- 図2：16種類の広さ ----
    fig, ax = plt.subplots(figsize=(8.4, 5.2)); y = np.arange(len(a))
    ax.barh(y, a, color=BLUE, height=0.7)
    for j, v in zip(y, a):
        ax.text(v - 0.2, j, show(float(v)), va="center", ha="right", fontsize=8.5, color="white")
    ax.axvline(circle, color=INK, ls=":", lw=1.3); ax.text(circle + 0.15, -1.15, f"同じ周りの長さの円\n{show(circle)}", fontsize=8.5, va="center")
    ax.set_yticks(y); ax.set_yticklabels([r["pairs_by_direction"] for r in each], fontsize=9); ax.set_xlim(0, 31); ax.set_ylim(-1.7, 15.7)
    ax.set_ylabel("向き合う直線の組の置き方（4つの向きに何組ずつか）"); ax.set_xlabel("囲む広さ（曲線の半径を1とした値）")
    ax.set_title("16種類の輪の広さ（狭い順に下から）")
    save(fig, "a3807_areas.png", SRC)

    # ---- 図3：直線の本数と倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for st, c, mk, name in ((0.7, GRAY, "v", "直線の長さ0.7"), (1.2, GRAY, "^", "直線の長さ1.2"), (1.0, BLUE, "o", "主な場（直線の長さ1）")):
        v = [r for r in rows if r["straight_length"] == st]
        ax.plot([r["straights"] for r in v], [r["times"] for r in v], color=c, marker=mk, lw=0, ms=9 if c == BLUE else 7, label=name)
    for r in rows:
        if r["straight_length"] == 1.0:
            ax.text(r["straights"] + 0.18, r["times"] - 0.05, show(r["times"]), fontsize=9)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(3, 13.4); ax.set_ylim(0, 2.1); ax.set_xticks([4, 6, 8, 10, 12])
    ax.text(3.1, 0.90, "1倍（どの形も同じ広さ）", fontsize=8.5)
    ax.set_xlabel("直線の本数（曲線はどれも8本）"); ax.set_ylabel("いちばん広い形÷いちばん狭い形（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("直線が多いほど、形の違いが広さに出る")
    save(fig, "a3807_by_straights.png", SRC)
    with open(RES / "a3807_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
