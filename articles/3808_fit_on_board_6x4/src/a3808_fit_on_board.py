"""3808 曲線8本と直線を8本・10本使う輪のうち、半径の6倍×4倍の板に収まる形は、何種類のうち何種類なのか？（模型の線路）

並べる順の全部から輪になる形を拾い、板の上で0.1度おきに向きを変えて、線路の幅まで板に収まる向きがあるかを見る。乱数は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from common import (orders, is_loop, shapes, board_need, outline, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, L, R, S, H, RES, DATA, save, BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3808）。並べる順の全部を数え上げた値"
BOARD = (6, 4)
WIDTH = 0.2                     # 線路の幅（線の両側に半分ずつ）
WIDTHS = (0.0, 0.2, 0.3)
NS = (4, 6, 8, 10, 12)
TINY = 1e-9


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

def best_turn(one, board, step=0.1, cut=16):
    """余白がいちばん大きくなる向き（度）"""
    q, _ = outline(one, cut=cut); ang = np.radians(np.arange(0, 180, step))
    e = q @ np.stack([np.cos(ang), np.sin(ang)]); w = e.max(axis=0) - e.min(axis=0); v = np.roll(w, -(len(ang) // 2))
    return float(np.degrees(ang[int(np.argmax(np.round(np.minimum(board[0] - w, board[1] - v), 9)))]))


def fits(room, width):
    return room >= width / 2 - TINY


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    kinds = {}
    for n in NS:
        o = orders((8, 0, n, 0)); kinds[n] = shapes(o[is_loop(o)])
    rooms = lambda n, board, st=1.0, step=0.1, cut=16: np.array([board_need(x, board, straight=st, step=step, cut=cut) for x in kinds[n][0]])

    # ---- 主な値 ----
    room = {n: rooms(n, BOARD) for n in NS}
    main_rows = []
    for n in NS:
        ok = fits(room[n][:, 0], WIDTH); c = kinds[n][1]
        main_rows.append({"straights": n, "shapes": len(ok), "fit": int(ok.sum()), "fit_only_45deg_steps": int(fits(room[n][:, 1], WIDTH).sum()),
                          "loop_orders": int(c.sum()), "loop_orders_that_fit": int(c[ok].sum()), "loop_orders_that_fit_pct": pct(c[ok].sum(), c.sum())})
    out["main"] = main_rows
    write_csv(RES / "by_straights.csv", main_rows)
    each = []
    for n in NS:
        i = np.argsort(-np.round(room[n][:, 0], 9), kind="stable")
        for no, j in enumerate(i, 1):
            each.append({"straights": n, "shape_no": no, "parts": text(kinds[n][0][j]), "room_any_angle": float(room[n][j, 0]),
                         "room_45deg_steps": float(room[n][j, 1]), "best_angle_deg": best_turn(kinds[n][0][j], BOARD),
                         "fits_width_0_2": bool(fits(room[n][j, 0], WIDTH)), "orders": int(kinds[n][1][j])})
    out["rooms"] = each
    write_csv(DATA / "rooms.csv", each)

    # ---- 板の大きさ・線路の幅・直線の長さ ----
    var = []
    for st in (1.0, 0.7, 0.8, 0.9, 1.1, 1.2):
        for bd in ((5, 4), (6, 4), (7, 4), (6, 5)) if st in (1.0, 0.7, 1.2) else (BOARD,):
            for n in NS:
                r = rooms(n, bd, st)[:, 0] if (st, bd) != (1.0, BOARD) else room[n][:, 0]
                var.append({"straight_length": st, "board": f"{bd[0]}×{bd[1]}", "straights": n, "shapes": len(r)} |
                           {f"fit_width_{w}": int(fits(r, w).sum()) for w in WIDTHS})
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 刻み ----
    fine = []
    for step, cut in ((0.5, 16), (0.1, 16), (0.05, 16), (0.1, 32), (0.1, 64)):
        v = {n: rooms(n, BOARD, step=step, cut=cut)[:, 0] for n in (8, 10)}
        fine.append({"angle_step_deg": step, "curve_cut": cut, "fit_8": int(fits(v[8], WIDTH).sum()), "fit_10": int(fits(v[10], WIDTH).sum()),
                     "largest_change_of_room": float(max(np.abs(v[n] - room[n][:, 0]).max() for n in v))})
    out["steps"] = fine
    write_csv(RES / "steps.csv", fine)

    # ---- 図1・2：板に置いた絵 ----
    def on_board(ax, r):
        one = np.array(["LRSH".index(c) for c in r["parts"]]); p, _ = outline(one); a = np.radians(r["best_angle_deg"])
        p = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); p = p - (p.max(axis=0) + p.min(axis=0)) / 2
        ax.add_patch(Rectangle((-3, -2), 6, 4, fill=False, ec=BROWN, lw=2.2, zorder=1))
        draw_track(ax, one, p, range(len(one)), lw=WIDTH * 72 * ax.get_window_extent().width / fig.dpi / 7.0)
        ax.set_xlim(-3.5, 3.5); ax.set_ylim(-2.7, 2.7)
        ax.set_title(f"形{r['shape_no']}：{'収まる' if r['fits_width_0_2'] else '収まらない'}（余白{show(r['room_any_angle']).replace('-', '−')}）", fontsize=10)
    tags = [Line2D([], [], color=BLUE, lw=5, label="曲線"), Line2D([], [], color=ORANGE, lw=5, label="直線"), Line2D([], [], color=BROWN, lw=2, label="板（6×4）")]
    for n, cols, size, name in ((8, 4, (12, 5.6), "a3808_board_8.png"), (10, 5, (14, 5.4), "a3808_board_10.png")):
        fig, axes = plt.subplots(2, cols, figsize=size); mine = [r for r in each if r["straights"] == n]
        fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08, wspace=0.05, hspace=0.15)
        for ax, r in zip(axes.ravel(), mine):
            ax.set_xlim(-3.5, 3.5); ax.set_ylim(-2.7, 2.7); ax.set_aspect("equal"); fig.canvas.draw(); on_board(ax, r)
        fig.legend(handles=tags, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9.5)
        fig.suptitle(f"直線{n}本：{len(mine)}種類のうち、6×4の板に収まるのは{sum(r['fits_width_0_2'] for r in mine)}種類", y=1.0)
        save(fig, name, SRC + "。余白がいちばん大きい向きに置いた。余白は線路の真ん中の線から板の端までで、0.1以上なら収まる（線路の幅0.2）", y=-0.03)

    # ---- 図3：直線の本数ごとの種類 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(len(NS))
    t = [r["shapes"] for r in main_rows]; f = [r["fit"] for r in main_rows]
    ax.bar(x - 0.2, t, 0.38, color=LIGHT, label="作れる形の全部"); ax.bar(x + 0.2, f, 0.38, color=BLUE, label="6×4の板に収まる形")
    for i in x:
        ax.text(i - 0.2, t[i] + 0.2, str(t[i]), ha="center"); ax.text(i + 0.2, f[i] + 0.2, str(f[i]), ha="center")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}本" for n in NS]); ax.set_ylim(0, 18); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xlabel("直線の本数（曲線はどれも8本）"); ax.set_ylabel("形の種類"); ax.set_title("作れる形は増え続けるが、この板に収まる形は8本の6種類が最多")
    save(fig, "a3808_by_straights.png", SRC + "。線路の幅は0.2")
    with open(RES / "a3808_main.json", "w", encoding="utf-8") as f2:
        json.dump(out, f2, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
