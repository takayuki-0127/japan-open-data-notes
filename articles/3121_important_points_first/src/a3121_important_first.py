"""3121 混んだ所に大事な点が40個あるとき、大事な順に入れると、40個と全体の入る割合はどう変わるか（地図の文字）

同じ点・同じでたらめな順のまま、大事な40個だけを先に入れて比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SIZE, W, H, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, PURPLE)

NO = 3121
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
PICK = 40                                   # 大事な点の数
NEAR = 10.0                                 # まわりの点を数える距離
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def signed(v, nd=1):
    """図の数字（符号つき）"""
    return ("+" if v > 0 else "−" if v < 0 else "") + show(abs(v), nd)


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1枚ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3117）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順。kind は even（でたらめに散らばる）か cluster（かたまる）。n 個の図は用意した300個の初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def draw_boxes(ax, bx, by, w, color, **kw):
    """名前の四角を、薄い塗りと濃い縁で描く"""
    for a, b, c in zip(bx, by, np.broadcast_to(w, bx.shape)):
        if not np.isnan(a):
            ax.add_patch(Rectangle((a, b), c, H, facecolor=color + "55", edgecolor=color, lw=.9, **kw))


def map_axes(ax, size=SIZE):
    """図の例の枠"""
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)


def near(x, y, r=NEAR):
    """距離 r より近くにある、ほかの点の数"""
    return ((x[:, :, None] - x[:, None]) ** 2 + (y[:, :, None] - y[:, None]) ** 2 < r * r).sum(2) - 1


def first(v, m=PICK):
    """図ごとに v の小さい順の m 個（同じなら番号の小さい順）"""
    return np.argsort(np.argsort(v, 1, kind="stable"), 1) < m


def compare(x, y, k, I, w=W):
    """でたらめな順と、大事な点 I を先にした順（中の順はそのまま）を同じ図で比べる"""
    a, c = place(x, y, k, w=w), place(x, y, k - 2 * I, w=w); d = share_in(c) - share_in(a); g = {}
    for nm, who in (("picked", I), ("others", ~I), ("all", np.ones_like(I))):
        p, q = share_in(a, who), share_in(c, who); g[nm] = {"random": band(p), "first": band(q), "diff": band(q - p), "diff_swing": swing(q - p)}
    g["maps_up_same_down"] = [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())]
    g["names_all"] = band(((c >= 0).sum(1) - (a >= 0).sum(1)).astype(float))
    return g, a, c


def main():
    out = {"field_check": check_field()}
    x, y, k = field("cluster", 200); q = near(x, y); I = first(-q); S = first(q)
    J = first(np.random.default_rng([NO, 4]).random(x.shape))
    out["main"], a, c = compare(x, y, k, I)
    out["near_points"] = {nm: {"picked": float(q[m].mean()), "others": float(q[~m].mean())} for nm, m in (("crowded", I), ("sparse", S), ("random", J))}
    out["pick_random"] = compare(x, y, k, J)[0]; out["pick_sparse"] = compare(x, y, k, S)[0]
    out["long_names"] = {str(int(L)): compare(x, y, k, I, np.where(I, L, W))[0] for L in (10., 12., 14.)}
    ex, ey, ek = field("even", 200); out["even_crowded"] = compare(ex, ey, ek, first(-near(ex, ey)))[0]
    out["remake"] = []
    for s in REMAKE:
        u, v, r = field("cluster", 200, s); n = near(u, v); m = first(-n); e = {"seed": s}
        for nm, g in (("crowded", compare(u, v, r, m)[0]), ("sparse", compare(u, v, r, first(n))[0]), ("long12", compare(u, v, r, m, np.where(m, 12., W))[0])):
            e[nm + "_picked"] = g["picked"]["diff"][0]; e[nm + "_all"] = g["all"]["diff"][0]
        out["remake"].append(e)
    out["remake_range"] = {t: span([e[t] for e in out["remake"]]) for t in out["remake"][0] if t != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("cluster_crowded", out["main"]), ("cluster_random", out["pick_random"]), ("cluster_sparse", out["pick_sparse"])] + [(f"cluster_crowded_width{t}", v) for t, v in out["long_names"].items()] + [("even_crowded", out["even_crowded"])]
    write_csv(RES / "cases.csv", [{"case": nm, "picked_random": v["picked"]["random"][0], "picked_first": v["picked"]["first"][0], **flat("picked_diff", v["picked"]["diff"]), **flat("others_diff", v["others"]["diff"]),
                                   "all_random": v["all"]["random"][0], "all_first": v["all"]["first"][0], **flat("all_diff", v["all"]["diff"]), "maps_up": v["maps_up_same_down"][0], "maps_same": v["maps_up_same_down"][1], "maps_down": v["maps_up_same_down"][2]} for nm, v in cases])
    pa, pc = share_in(a, I), share_in(c, I); ta, tc = share_in(a), share_in(c)
    write_csv(DATA / "maps.csv", [{"map": i + 1, "picked_random": float(pa[i]), "picked_first": float(pc[i]), "all_random": float(ta[i]), "all_first": float(tc[i])} for i in range(RUNS)])

    # ---- 図1：40個・ほか・全体の、2つの順 ----
    M = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.9)); tick = []
    for i, (g, col, nm) in enumerate((("picked", PURPLE, "混んだ所の大事な40個"), ("others", LIGHT, "ほかの160個"), ("all", ORANGE, "全体200個"))):
        for d, o, t in ((-.21, "random", "でたらめ\nな順"), (.21, "first", "大事な\n順")):
            b = M[g][o]; ax.bar(i + d, b[0], width=.38, color=col, edgecolor=INK if col == LIGHT else col, lw=.7, label=nm if d < 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4)
            ax.text(i + d, b[2] + 1, show(b[0]) + "%", ha="center", fontsize=11); tick.append((i + d, t))
        ax.text(i, max(M[g]["random"][2], M[g]["first"][2]) + 6, signed(M[g]["diff"][0]) + "ポイント", ha="center", fontsize=11.5, fontweight="bold")
    ax.set_xticks([t[0] for t in tick]); ax.set_xticklabels([t[1] for t in tick], fontsize=10); ax.set_ylabel("名前が入る割合（%）"); ax.set_ylim(0, 85); ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper center")
    ax.set_title("混んだ所の40個を先に入れると、この場では40個が約20ポイント上がる", fontsize=12.5)
    save(fig, f"a{NO}_two_orders.png", SRC + "かたまって散らばる200個、500枚の平均。細い縦線は95%の幅", y=-.03)

    # ---- 図2：大事な点の場所・名前の幅を変える ----
    rows = [("混んだ所（主）", out["main"], ORANGE), ("でたらめに選ぶ", out["pick_random"], ORANGE), ("すいた所", out["pick_sparse"], ORANGE)] + [(f"混んだ所、40個だけ幅{t}", v, ORANGE) for t, v in out["long_names"].items()] + [("混んだ所（点はでたらめに散らばる）", out["even_crowded"], BLUE)]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    for i, (nm, v, col) in enumerate(rows):
        for ax, g, cc, nd in ((axs[0], "picked", PURPLE, 1), (axs[1], "all", col, 2)):
            b = v[g]["diff"]; ax.barh(i, b[0], height=.6, color=cc); ax.plot(b[1:], [i, i], color=INK, lw=1.4)
            e = b[2] if b[0] > 0 else b[1]; ax.text(e + (.5 if g == "picked" else .04 if b[0] > 0 else -.04), i, signed(b[0], nd), va="center", ha="left" if b[0] > 0 else "right", fontsize=10.5)
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[0] for r in rows], fontsize=10.5); axs[0].invert_yaxis(); axs[0].set_xlim(0, 46); axs[1].set_xlim(-1.6, 1.1)
    axs[1].axvline(0, color=INK, ls=":", lw=1.4); axs[0].set_xlabel("大事な40個の入る割合の変わり方（ポイント）"); axs[1].set_xlabel("全体の入る割合の変わり方（ポイント）")
    fig.legend(handles=[Patch(color=PURPLE, label="大事な40個"), Patch(color=ORANGE, label="全体（かたまる200個）"), Patch(color=BLUE, label="全体（でたらめに散らばる200個）")], frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.55, .97))
    fig.suptitle("全体が上がるか下がるかは、大事な点の場所と名前の幅で変わる", fontsize=13, y=1.02); fig.subplots_adjust(top=.87, wspace=.06)
    save(fig, f"a{NO}_where_and_width.png", SRC + "500枚の平均。大事な順−でたらめな順。細い横線は95%の幅。左右で横軸の目盛りが違う", y=-.05)

    # ---- 図3：1枚目の図 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 6)); t = I[0]
    for ax, p, nm in ((axs[0], a, "でたらめな順"), (axs[1], c, "大事な順（40個を先に）")):
        bx, by = boxes(x, y, p); m = p[0] >= 0; map_axes(ax)
        draw_boxes(ax, bx[0][~t], by[0][~t], W, LIGHT); draw_boxes(ax, bx[0][t], by[0][t], W, PURPLE)
        ax.plot(x[0][m], y[0][m], "o", ms=2.6, color=INK); ax.plot(x[0][~m], y[0][~m], "o", ms=2.6, color=GRAY)
        ax.set_title(f"{nm}\n大事な40個のうち{int((m & t).sum())}本、全体で{int(m.sum())}本が入る", fontsize=11.5)
    fig.legend(handles=[Patch(facecolor=PURPLE + "55", edgecolor=PURPLE, label="大事な点の名前"), Patch(facecolor=LIGHT + "55", edgecolor=LIGHT, label="ほかの点の名前"), Line2D([], [], marker="o", ls="", ms=4, color=INK, label="名前が入った点"), Line2D([], [], marker="o", ls="", ms=4, color=GRAY, label="名前が抜けた点")],
               frameon=False, fontsize=10, ncol=4, loc="lower center", bbox_to_anchor=(.5, .0))
    fig.subplots_adjust(wspace=.05, bottom=.08)
    save(fig, f"a{NO}_map1.png", SRC + "500枚のうちの1枚目。四角が名前の置かれた所", y=-.01)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
