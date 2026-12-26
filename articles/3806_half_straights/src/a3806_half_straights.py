"""3806 直線4本のうち1本・2本を、それぞれ半分の長さの直線2本に替えると、全部の部品を使って作れる輪の形は、3種類から何種類ずつになるのか？（模型の線路）

左へ曲げた曲線8本と、直線4本ぶんの長さ（直線と半分の直線）を並べる順の全部を数え上げ、輪になる形を数える。乱数は使わない。
線の形で数える：直線1本を半分の直線2本に書きかえてから、同じ形をまとめる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (orders, is_loop, shapes, shape_keys, same_outline_rows, outline, crosses, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, L, R, S, H, RES, DATA, save, BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3806）。並べる順の全部を数え上げた値"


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

def pair_split(one):
    """向き合う2つの向きごとの長さ（半分の直線を1とした、片側の長さ）。輪なら4つの数の合計は4"""
    head, out = 0, [0] * 8
    for k in one:
        if k == L:
            head = (head + 1) % 8
        else:
            out[head] += 2 if k == S else 1
    return out


def count(k, straight=1.0):
    """直線 k 本を半分の直線 2k 本に替えた箱"""
    o = orders((8, 0, 4 - k, 2 * k)); lp = o[is_loop(o, straight=straight)]
    q = same_outline_rows(lp)
    return o, lp, q


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, kept = [], {}
    for st in (1.0, 0.7, 1.2):
        for k in range(5):
            o, lp, q = count(k, st)
            line, _ = shapes(q); part, pc = shapes(lp)
            rows.append({"straight_length": st, "replaced": k, "parts": o.shape[1], "orders": len(o), "loop_orders": len(lp), "loop_pct": pct(len(lp), len(o)),
                         "line_shapes": len(line), "part_layouts": len(part), "line_shapes_mirror_apart": len(shapes(q, False)[0]),
                         "part_layouts_mirror_apart": len(shapes(lp, False)[0]), "layouts_that_cross": sum(crosses(x, straight=st)[0] for x in part)})
            if st == 1.0:
                kept[k] = (set(shape_keys(line).tolist()), line, part, pc, shape_keys(same_outline_rows(part)))
    out["table"] = rows
    write_csv(RES / "replaced.csv", rows)
    r = {x["replaced"]: x for x in rows if x["straight_length"] == 1.0}
    out["main"] = {"line_shapes_0": r[0]["line_shapes"], "line_shapes_1": r[1]["line_shapes"], "line_shapes_2": r[2]["line_shapes"],
                   "part_layouts_1": r[1]["part_layouts"], "part_layouts_2": r[2]["part_layouts"]}
    out["kept"] = {"first_3_are_in_all": all(kept[0][0] <= kept[k][0] for k in range(5)), "same_7_for_2_and_3": kept[2][0] == kept[3][0],
                   "7_are_in_8": kept[2][0] <= kept[4][0]}

    # ---- 線の形ごとの、部品の並びの数 ----
    keys = sorted(kept[4][0], key=lambda v: (v not in kept[0][0], v not in kept[2][0], v))
    names = {}
    detail = []
    line4 = {int(a): x for a, x in zip(shape_keys(kept[4][1]), kept[4][1])}
    for no, v in enumerate(keys, 1):
        names[v] = no
        sp = pair_split(line4[v])
        d = {"shape_no": no, "sides_half_units": "・".join(map(str, sp[:4])), "opposite_sides_equal": sp[:4] == sp[4:]}
        for k in range(5):
            d[f"layouts_replaced_{k}"] = int((kept[k][4] == v).sum())
        for k in range(5):
            d[f"orders_replaced_{k}"] = int(kept[k][3][kept[k][4] == v].sum())
        detail.append(d)
    out["by_line_shape"] = detail
    write_csv(DATA / "by_line_shape.csv", detail)
    # 直線1本を替えたときの半分の2本：続いているか、向き合う向きにあるか
    pair = []
    for x in kept[1][2]:
        head = np.r_[0, np.cumsum(x == L)][:-1] % 8; at = np.nonzero(x == H)[0]
        pair.append({"parts": text(x), "turn_between_halves": int((head[at[1]] - head[at[0]]) % 8)})
    out["one_replaced_layouts"] = pair

    # ---- 図1：2本替えたときの線の形7種類と、作れない8つ目 ----
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.4))
    for ax, v in zip(axes.ravel(), keys):
        no = names[v]
        if v in kept[2][0]:
            i = int(np.nonzero(kept[2][4] == v)[0][0]); one = kept[2][2][i]; note = f"部品の並びは{int((kept[2][4] == v).sum())}通り"
        else:
            one = line4[v]; note = "4本とも替えたときだけ"
        p, _ = outline(one)
        draw_track(ax, one, p, range(len(one)))
        tag = "（もとの形）" if v in kept[0][0] else ""
        ax.set_title(f"形{no}{tag}\n{note}", fontsize=10.5)
        ax.set_xlim(p[:, 0].mean() - 2.6, p[:, 0].mean() + 2.6); ax.set_ylim(p[:, 1].mean() - 2.4, p[:, 1].mean() + 2.4)
    fig.legend(handles=[Line2D([], [], color=c, lw=4, label=t) for c, t in ((BLUE, "曲線"), (ORANGE, "直線"), (GREEN, "半分の直線"))] +
               [Line2D([], [], color=INK, lw=1, label="つなぎ目")], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("直線2本を半分4本に替えると作れる線の形は、形1〜7の7種類", y=0.99)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, hspace=0.25)
    save(fig, "a3806_shapes.png", SRC + "。形1〜7は、部品の並びのうち1つを描いた", y=-0.03)

    # ---- 図2：線の形と部品の並びの数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(5); a = [r[k]["line_shapes"] for k in x]; b = [r[k]["part_layouts"] for k in x]
    ax.bar(x - 0.2, a, 0.38, color=BLUE, label="線の形（部品の切れ目は見ない）")
    ax.bar(x + 0.2, b, 0.38, color=GRAY, label="部品の並び（切れ目が違えば別）")
    for i in x:
        ax.text(i - 0.2, a[i] + 0.25, str(a[i]), ha="center"); ax.text(i + 0.2, b[i] + 0.25, str(b[i]), ha="center")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}本" for k in x]); ax.set_ylim(0, 20); ax.set_yticks(range(0, 21, 5))
    ax.set_xlabel("半分の直線2本ずつに替えた直線の本数"); ax.set_ylabel("種類の数"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("替えた本数と、作れる輪の種類の数")
    save(fig, "a3806_counts.png", SRC)

    # ---- 図3：同じ線の形になる部品の並び ----
    v = max(keys, key=lambda q: (kept[2][4] == q).sum()); same = kept[2][2][kept[2][4] == v]
    m = len(same); fig, axes = plt.subplots(1, m, figsize=(2.6 * m, 2.6), squeeze=False)
    for ax, one in zip(axes[0], same):
        p, _ = outline(one); draw_track(ax, one, p, range(len(one)))
    fig.legend(handles=[Line2D([], [], color=c, lw=4, label=t) for c, t in ((BLUE, "曲線"), (ORANGE, "直線"), (GREEN, "半分の直線"))] +
               [Line2D([], [], color=INK, lw=1, label="つなぎ目")], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(f"線の形は同じ（形{names[v]}）でも、部品の並びで数えると{m}通りになる", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.16)
    save(fig, "a3806_same_line.png", SRC + "。直線2本を半分の直線4本に替えた箱", y=-0.04)
    out["most_layouts_shape"] = {"shape_no": names[v], "layouts": [text(o) for o in same]}
    with open(RES / "a3806_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
