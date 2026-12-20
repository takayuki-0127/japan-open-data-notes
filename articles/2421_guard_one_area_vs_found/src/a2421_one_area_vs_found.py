"""2421 見える角度90度・距離10の見張り1人が止まっているとき、見える広さは床の何%で、通る人が見つかる割合もその%になるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、G1 だけを止まった向き（0度＝右）、90度・距離10 で当てる。
見える広さ＝visible_area_one（柱 P3 の陰を除く）÷床の広さ1,600。見つかる割合＝一瞬の決まり。
比べに、通る人の全部の点のうち見える所にあった点の割合（時刻と場所で見た「見える所にいた割合」）も数える。
確かめ：G1〜G6 のそれぞれ（最初の向き、止まり）、距離5・15、通る人を作り直す（make_walkers(seed=242101〜242105)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, round_half_up

NO = 2421
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の見張りのゲーム、共通の場（通る人10,000人、乱数 seed 2421）"


def view_polygon(g, n=721):
    """見える所の外形（光の筋の先をつないだ多角形）"""
    gx, gy, face = (float(v[0]) for v in c.guard_state(g, np.array([0.0])))
    # 角度がちょうど0・90・180・270度の光の筋は common.ray_dist で誤って柱に当たる扱いになるので、わずかにずらす
    th = np.linspace(face - g["angle"] / 2, face + g["angle"] / 2, n) + 1e-7
    r = c.ray_dist(gx, gy, th, g["range"])
    xs = gx + r * np.cos(np.radians(th)); ys = gy + r * np.sin(np.radians(th))
    return np.column_stack([np.r_[gx, xs], np.r_[gy, ys]])


def draw_floor(ax):
    ax.add_patch(Rectangle((0, 0), 40, 40, fill=False, ec=INK, lw=1.0))
    for (x0, x1, y0, y1), nm in zip(c.RECTS, c.RECT_NAMES):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=GRAY))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, nm, ha="center", va="center", fontsize=6.5, color="white")
    ax.set_xlim(-1, 41); ax.set_ylim(-1, 41); ax.set_aspect("equal")
    ax.set_xticks(range(0, 41, 10)); ax.set_yticks(range(0, 41, 10))


def measure(pts, g):
    f = c.seen_points(pts, g)
    found = c.any_by_walker(f, pts)
    return f, found


def main():
    t_start = time.time()
    r = round_half_up
    got, raw = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

    wk = c.make_walkers()
    pts = c.walker_points(wk)
    N = pts["N"]; NP = len(pts["x"])

    # ---- 主な比べ：G1 止まり（0度）、90度・距離10 ----
    g1 = c.guard("G1", turn=None, rng_=10.0)
    area = c.visible_area_one(g1)
    sector = c.sector_area(90, 10)
    f1, found1 = measure(pts, g1)
    tin = np.add.reduceat(f1.astype(np.int64), pts["start"]) * c.DT
    main = {
        "guard": "G1", "face_deg": 0.0, "angle_deg": 90.0, "range": 10.0,
        "floor_area": c.FLOOR_AREA,
        "sector_formula": sector, "sector_formula_pct": 100 * sector / c.FLOOR_AREA,
        "visible_area": area, "visible_area_pct": 100 * area / c.FLOOR_AREA,
        "found_n": int(found1.sum()), "found_pct": 100 * found1.mean(),
        "found_pct_over_area_pct": float(found1.mean() / (area / c.FLOOR_AREA)),
        "found_minus_area_pt": 100 * found1.mean() - 100 * area / c.FLOOR_AREA,
        "points_total": int(NP), "points_in_view": int(f1.sum()), "points_in_view_pct": 100 * f1.mean(),
        "time_in_view_mean_all": float(tin.mean()), "time_in_view_mean_found": float(tin[found1].mean()),
        "time_in_view_found_q10": float(c.q_inv(tin[found1], 0.1)), "time_in_view_found_q50": float(c.q_inv(tin[found1], 0.5)),
        "time_in_view_found_q90": float(c.q_inv(tin[found1], 0.9)),
        "walk_time_mean": float((c.route_length(wk["ys"])[0] / wk["speed"]).mean()),
    }
    main["time_share_of_found_pct"] = 100 * float(tin[found1].mean() / (c.route_length(wk["ys"])[0][found1] / wk["speed"][found1]).mean())
    out["main"] = main

    # ---- 確かめ1：G1〜G6 のそれぞれ（最初の向き、止まり、90度・距離10） ----
    by_guard = []
    for nm in c.GUARDS:
        g = c.guard(nm, turn=None, rng_=10.0)
        a = c.visible_area_one(g)
        f, fd = measure(pts, g)
        by_guard.append({"guard": nm, "face_deg": c.GUARDS[nm][2], "visible_area": a,
                         "visible_area_pct": 100 * a / c.FLOOR_AREA,
                         "clipped_sector": c.visible_area_one(g, use_rects=False),
                         "found_pct": 100 * fd.mean(), "points_in_view_pct": 100 * f.mean(),
                         "found_over_area": float(fd.mean() / (a / c.FLOOR_AREA))})
    out["by_guard"] = by_guard

    # ---- 確かめ2：距離5・10・15（G1 止まり） ----
    by_range = []
    for rg in (5.0, 10.0, 15.0):
        g = c.guard("G1", turn=None, rng_=rg)
        a = c.visible_area_one(g)
        f, fd = measure(pts, g)
        by_range.append({"range": rg, "sector_formula": c.sector_area(90, rg), "visible_area": a,
                         "visible_area_pct": 100 * a / c.FLOOR_AREA, "found_pct": 100 * fd.mean(),
                         "points_in_view_pct": 100 * f.mean(), "found_over_area": float(fd.mean() / (a / c.FLOOR_AREA))})
    out["by_range"] = by_range

    # ---- 確かめ3：通る人を作り直す（1組ずつ作って捨てる） ----
    by_seed = []
    for k in range(1, 6):
        sd = NO * 100 + k
        wk2 = c.make_walkers(seed=sd)
        p2 = c.walker_points(wk2)
        f, fd = measure(p2, g1)
        by_seed.append({"seed": sd, "found_pct": 100 * fd.mean(), "points_in_view_pct": 100 * f.mean(),
                        "found_over_area": float(fd.mean() / (area / c.FLOOR_AREA))})
        del wk2, p2, f, fd
    out["by_seed"] = by_seed

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_guard.csv", by_guard)
    wcsv(RES / "by_range_and_seed.csv",
         [{"variant": f"距離{int(x['range'])}", "found_pct": x["found_pct"], "visible_area_pct": x["visible_area_pct"],
           "points_in_view_pct": x["points_in_view_pct"], "found_over_area": x["found_over_area"]} for x in by_range]
         + [{"variant": f"通る人の種{x['seed']}", "found_pct": x["found_pct"], "visible_area_pct": main["visible_area_pct"],
             "points_in_view_pct": x["points_in_view_pct"], "found_over_area": x["found_over_area"]} for x in by_seed])
    # 図1のもと：はじめの200人の道と見つかったか
    m = 200
    with open(DATA / "first200_paths.csv", "w", encoding="utf-8") as fo:
        fo.write("walker,y_x0,y_x10,y_x20,y_x30,y_x40,found_g1\n")
        for i in range(m):
            fo.write(f"{i + 1}," + ",".join(f"{v:.6f}" for v in wk["ys"][i]) + f",{int(found1[i])}\n")
    # 図3のもと：見つかった人の見える所にいた時間の分布
    hb = np.arange(0, 8.01, 0.2)
    hc, _ = np.histogram(np.minimum(tin[found1], 7.99), bins=hb)
    with open(DATA / "time_in_view_found_hist.csv", "w", encoding="utf-8") as fo:
        fo.write("sec_from,sec_to,walkers\n")
        for a_, b_, n_ in zip(hb[:-1], hb[1:], hc):
            fo.write(f"{a_:.1f},{b_:.1f},{int(n_)}\n")

    # ---- 図1：床と G1 の見える所、はじめの200人の道 ----
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    draw_floor(ax)
    for i in range(m):
        ax.plot(c.WAY_X, wk["ys"][i], color=ORANGE if found1[i] else LIGHT, lw=0.7, alpha=0.75, zorder=1)
    ax.add_patch(Polygon(view_polygon(g1), closed=True, color=BLUE, alpha=0.45, zorder=2))
    ax.plot(12, 20, "o", color=INK, ms=5, zorder=3); ax.text(12, 21.0, "G1", ha="center", fontsize=9, zorder=3)
    ax.plot([], [], color=ORANGE, label="見つかった人の道"); ax.plot([], [], color=LIGHT, label="見つからなかった人の道")
    ax.add_patch(Rectangle((0, 0), 0, 0, color=BLUE, alpha=0.45, label="G1 の見える所"))
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    ax.set_title(f"見える所は床の{r(main['visible_area_pct'], 2):.2f}%、\nはじめの200人のうち見つかったのは{int(found1[:m].sum())}人", fontsize=12)
    save(fig, f"a{NO}_floor_view_paths.png", SRC + "。G1 止まり（右向き）90度・距離10、はじめの200人", y=-0.005)

    # ---- 図2：G1〜G6 の見える広さの% と見つかる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(6); w = 0.27
    va = [b["visible_area_pct"] for b in by_guard]; pv = [b["points_in_view_pct"] for b in by_guard]
    fp = [b["found_pct"] for b in by_guard]
    ax.bar(x - w, va, w, color=LIGHT, label="見える広さ（床の%）")
    ax.bar(x, pv, w, color=GRAY, label="通る人の点のうち見える所の点（%）")
    ax.bar(x + w, fp, w, color=BLUE, label="見つかる割合（%）")
    for xi, v in zip(x - w, va):
        ax.text(xi, v + 1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip(x, pv):
        ax.text(xi, v + 1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip(x + w, fp):
        ax.text(xi, v + 1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{b['guard']}\n{int(b['face_deg'])}度" for b in by_guard])
    ax.set_ylim(0, 100); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("どの見張りでも、見つかる割合は見える広さの%を大きく上回る")
    save(fig, f"a{NO}_by_guard.png", SRC + "。どれも止まった最初の向き、90度・距離10")

    # ---- 図3：見つかった人が見える所にいた時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(hb[:-1], hc, width=0.2, align="edge", color=BLUE, edgecolor="white", lw=0.4)
    ax.axvline(main["time_in_view_mean_found"], color=ORANGE, lw=1.2)
    ax.text(main["time_in_view_mean_found"] + 0.1, hc.max() * 0.92,
            f"平均{r(main['time_in_view_mean_found'], 3):.3f}秒\n（入口から出口まで平均{r(main['walk_time_mean'], 3):.3f}秒）",
            fontsize=9, color=ORANGE, va="top")
    ax.set_xlim(0, 8); ax.set_xlabel("見える所にいた時間（秒、0.1秒刻みの点の数×0.1。8秒以上は右端にまとめた）")
    ax.set_ylabel("人数")
    ax.set_title(f"見つかった{main['found_n']:,}人が見える所にいた時間は、50%点で{r(main['time_in_view_found_q50'], 1):.1f}秒")
    save(fig, f"a{NO}_time_in_view.png", SRC + "。G1 止まり（右向き）90度・距離10")

    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
