"""1631 図の上にマス目を重ねて数える面積は、マスの細かさと数え方でどれだけずれるのか（広さの測り方）

企画70の共通の場：床B（架空の店の L 字の床。12m×9m から 4m×3m を欠いた 96㎡）と、
床C（片側の壁が円弧の架空の店の床。奥行き10m、幅は両端6m・真ん中8m。本当の面積は式で出す）。
マス目を図の上に重ね、マスの大きさ（1m・50cm・10cm）と数え方
（①全部入るマスだけ ②少しでもかかるマス ③半分以上かかるマス）で面積を数える。
マス目の置き場所（ずれ）と向きは乱数で決め、200回置き直す。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shapely
from shapely.geometry import Polygon
from shapely import affinity

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1631
N_PLACE = 200
CELLS = [1.0, 0.5, 0.25, 0.1]
RULES = [("inner", "①全部入るマスだけ"), ("any", "②少しでもかかるマス"), ("half", "③半分以上かかるマス")]
SRC = "出典：架空の店の床（作成者が置いた形と、マス目の置き場所の乱数、seed 1631）"

# 床C の円弧：(6,0)・(8,5)・(6,10) を通る円。中心 (0.75, 5)、半径 7.25
ARC_CX, ARC_R = 0.75, 7.25


def floor_b():
    return Polygon([(0, 0), (12, 0), (12, 6), (8, 6), (8, 9), (0, 9)])


def floor_c(n_arc=500):
    ys = np.linspace(0, 10, n_arc + 1)
    xs = ARC_CX + np.sqrt(ARC_R ** 2 - (ys - 5) ** 2)
    pts = [(0, 0)] + list(zip(xs, ys)) + [(0, 10)]
    return Polygon(pts)


def floor_c_area_formula():
    h = 2.0  # 弦（10m）からのふくらみ
    seg = ARC_R ** 2 * np.arccos((ARC_R - h) / ARC_R) - (ARC_R - h) * np.sqrt(2 * ARC_R * h - h * h)
    return 6 * 10 + seg


def floor_a1():
    """区画群A の中のいちばん小さい区画（3m×3m）。確かめ用"""
    return Polygon([(0, 0), (3, 0), (3, 3), (0, 3)])


def count(poly, cell, ox, oy, ang, cx, cy):
    """マス目（大きさ cell、ずれ ox,oy、向き ang 度）を重ねて数える。
    マス目を回す代わりに床を逆に回す（面積は同じ）"""
    p = affinity.rotate(poly, -ang, origin=(cx, cy))
    minx, miny, maxx, maxy = p.bounds
    i0 = int(np.floor((minx - ox) / cell)) - 1; i1 = int(np.ceil((maxx - ox) / cell)) + 1
    j0 = int(np.floor((miny - oy) / cell)) - 1; j1 = int(np.ceil((maxy - oy) / cell)) + 1
    ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
    x0 = ox + ii.ravel() * cell; y0 = oy + jj.ravel() * cell
    boxes = shapely.box(x0, y0, x0 + cell, y0 + cell)
    shapely.prepare(p)
    hit = shapely.intersects(p, boxes)
    boxes = boxes[hit]
    inside = shapely.contains_properly(p, boxes) | shapely.contains(p, boxes)
    edge = boxes[~inside]
    frac = shapely.area(shapely.intersection(edge, p)) / (cell * cell)
    n_in = int(inside.sum())
    a = cell * cell
    return {"inner": n_in * a,
            "any": (n_in + int((frac > 1e-12).sum())) * a,
            "half": (n_in + int((frac >= 0.5).sum())) * a}


def r(x, k=4):
    return float(round(float(x), k))


def main():
    t0 = time.time()
    shapes = {
        "B": ("床B（L字、96㎡）", floor_b(), 96.0, 42.0),
        "C": ("床C（円弧の壁）", floor_c(), floor_c_area_formula(), None),
        "A1": ("区画A（3m×3m、確かめ）", floor_a1(), 9.0, 12.0),
    }
    # 床C の周りの長さ：まっすぐな3辺（6+10+6）＋円弧
    arc_len = ARC_R * 2 * np.arcsin(5 / ARC_R)
    per_c = 6 + 10 + 6 + arc_len
    shapes["C"] = (shapes["C"][0], shapes["C"][1], shapes["C"][2], per_c)

    rows = []
    rng = np.random.default_rng(SEED)
    for orient in ("aligned", "tilted"):
        for key, (label, poly, true_a, per) in shapes.items():
            cx, cy = poly.centroid.x, poly.centroid.y
            for cell in CELLS:
                vals = {k: [] for k, _ in RULES}
                for _ in range(N_PLACE):
                    ox, oy = rng.uniform(0, cell, 2)
                    ang = 0.0 if orient == "aligned" else rng.uniform(0, 90)
                    res = count(poly, cell, ox, oy, ang, cx, cy)
                    for k in vals:
                        vals[k].append(res[k])
                for k, lab in RULES:
                    v = np.array(vals[k])
                    d = (v - true_a) / true_a * 100
                    rows.append({"orientation": orient, "shape": key, "shape_label": label, "cell_m": cell,
                                 "rule": k, "rule_label": lab, "true_area_m2": r(true_a),
                                 "perimeter_m": r(per), "mean_area_m2": r(v.mean()),
                                 "mean_diff_pct": r(d.mean(), 2), "p05_diff_pct": r(np.percentile(d, 5), 2),
                                 "p95_diff_pct": r(np.percentile(d, 95), 2),
                                 "min_diff_pct": r(d.min(), 2), "max_diff_pct": r(d.max(), 2),
                                 "sd_area_m2": r(v.std()),
                                 "exact_share_pct": r(np.mean(np.abs(v - true_a) < 1e-9) * 100, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_cell_rule.csv", index=False)

    # ②−① の幅（境にかかるマスの面積）を、周りの長さ×マスの大きさで割る
    w = df.pivot_table(index=["orientation", "shape", "cell_m"], columns="rule", values="mean_area_m2").reset_index()
    w = w.merge(df[["orientation", "shape", "cell_m", "perimeter_m"]].drop_duplicates(), on=["orientation", "shape", "cell_m"])
    w["edge_band_m2"] = (w["any"] - w["inner"]).round(4)
    w["band_over_perimeter_x_cell"] = (w["edge_band_m2"] / (w["perimeter_m"] * w["cell_m"])).round(3)
    w.to_csv(RES / "edge_band.csv", index=False)

    # 1回分の数え方の例（床C、マス1m、向きそろえ・ずれ0.3m,0.6m）
    ex_poly = shapes["C"][1]
    ex = count(ex_poly, 1.0, 0.3, 0.6, 0.0, ex_poly.centroid.x, ex_poly.centroid.y)
    pd.DataFrame([{"shape": "C", "cell_m": 1.0, "offset_x_m": 0.3, "offset_y_m": 0.6, "angle_deg": 0.0,
                   **{k: r(v) for k, v in ex.items()}}]).to_csv(DATA / "example_count.csv", index=False)
    pd.DataFrame({"x_m": np.round(np.array(ex_poly.exterior.coords)[:, 0], 5),
                  "y_m": np.round(np.array(ex_poly.exterior.coords)[:, 1], 5)}).to_csv(DATA / "floor_c_outline.csv", index=False)
    pd.DataFrame({"x_m": np.array(shapes["B"][1].exterior.coords)[:, 0],
                  "y_m": np.array(shapes["B"][1].exterior.coords)[:, 1]}).to_csv(DATA / "floor_b_outline.csv", index=False)

    def g(o, s, c, k, col="mean_diff_pct"):
        return float(df[(df.orientation == o) & (df["shape"] == s) & (df.cell_m == c) & (df.rule == k)][col].iloc[0])

    main_res = {
        "n_place": N_PLACE,
        "floor_c_true_area_formula_m2": r(shapes["C"][2]),
        "floor_c_polygon_area_m2": r(shapes["C"][1].area),
        "floor_c_perimeter_m": r(per_c),
        "floor_b_perimeter_m": 42.0,
        "summary": {},
    }
    for o in ("aligned", "tilted"):
        for s in ("B", "C", "A1"):
            for c in CELLS:
                main_res["summary"][f"{o}_{s}_{c:g}m"] = {
                    k: {"mean_diff_pct": g(o, s, c, k), "p05": g(o, s, c, k, "p05_diff_pct"),
                        "p95": g(o, s, c, k, "p95_diff_pct")} for k, _ in RULES}
    # ③の角の分の式（向きそろえ）：外に出た直角の角のマスは、横と縦のかかり方 fx・fy（0〜1の一様）で
    # fx×fy≥0.5 のときだけ数える。数える見込み 0.5−0.5·ln2、本当の見込み 0.25。内に入った角は逆向き
    k_corner = (0.5 - 0.5 * np.log(2)) - 0.25
    corner = {"B": (5, 1), "A1": (4, 0)}
    main_res["half_corner_per_convex_corner_cells"] = r(k_corner)
    # ②−① の帯：まっすぐな辺の向きが一様に乱数なら、帯の幅はマス×(|cos|+|sin|) の平均＝マス×4/π
    main_res["band_formula_tilted_straight"] = r(4 / np.pi, 3)
    main_res["half_corner_formula_aligned_pct"] = {
        f"{s}_{c:g}m": r((corner[s][0] - corner[s][1]) * k_corner * c * c / shapes[s][2] * 100, 2)
        for s in corner for c in CELLS}
    (RES / "a1631_main.json").write_text(json.dumps(main_res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：数え方の例（床C、マス1m） ----
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    p = ex_poly
    ox, oy = 0.3, 0.6
    for i in range(-2, 11):
        for j in range(-2, 12):
            x0, y0 = ox + i, oy + j
            b = shapely.box(x0, y0, x0 + 1, y0 + 1)
            if not p.intersects(b):
                continue
            fr = p.intersection(b).area
            if fr <= 1e-12:
                continue
            if p.contains(b):
                col = BLUE
            elif fr >= 0.5:
                col = LIGHT
            else:
                col = "#f4c7b5"
            ax.add_patch(plt.Rectangle((x0, y0), 1, 1, facecolor=col, edgecolor="white", lw=0.8))
    xy = np.array(p.exterior.coords)
    ax.plot(xy[:, 0], xy[:, 1], color=INK, lw=1.6)
    ax.set_aspect("equal"); ax.set_xlim(-1, 10); ax.set_ylim(-0.6, 11.2)
    ax.set_xlabel("横（m）"); ax.set_ylabel("奥行き（m）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label=f"全部入る（①に数える）"),
                       Patch(color=LIGHT, label="半分以上かかる（②③に足す）"),
                       Patch(color="#f4c7b5", label="半分未満かかる（②だけに足す）")],
              frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(f"床C にマス1mを重ねた例：①{ex['inner']:g}㎡・②{ex['any']:g}㎡・③{ex['half']:g}㎡\n（本当は{shapes['C'][2]:.2f}㎡）", fontsize=11)
    save(fig, "a1631_example.png", SRC)

    # ---- 図2：マスの大きさと数え方（向きは乱数、床B・床C） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    cols = {"inner": BLUE, "any": ORANGE, "half": GREEN}
    for ax, s in zip(axes, ("B", "C")):
        for k, lab in RULES:
            sub = df[(df.orientation == "tilted") & (df["shape"] == s) & (df.rule == k)].sort_values("cell_m", ascending=False)
            x = np.arange(len(sub))
            ax.plot(x, sub.mean_diff_pct, "o-", color=cols[k], label=lab)
            ax.fill_between(x, sub.p05_diff_pct, sub.p95_diff_pct, color=cols[k], alpha=0.15, lw=0)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(CELLS))); ax.set_xticklabels(["1m", "50cm", "25cm", "10cm"])
        ax.set_xlabel("マスの大きさ")
        ax.set_title(shapes[s][0])
    axes[0].set_ylabel("本当の面積からのずれ（%）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("マス目の向きとずれを乱数で200回：線は平均、帯は5〜95%", fontsize=12, y=1.02)
    save(fig, "a1631_by_cell.png", SRC)

    # ---- 図3：③の5〜95%の幅（向きそろえ・乱数、床B・床C・区画A） ----
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    labs, wd, cs, sp_rows = [], [], [], []
    for s in ("B", "C", "A1"):
        for o in ("aligned", "tilted"):
            for c in (1.0, 0.1):
                sp_rows.append({"shape": s, "orientation": o, "cell_m": c,
                                "half_p05_diff_pct": g(o, s, c, "half", "p05_diff_pct"),
                                "half_p95_diff_pct": g(o, s, c, "half", "p95_diff_pct"),
                                "half_width_pctpt": round(g(o, s, c, "half", "p95_diff_pct") - g(o, s, c, "half", "p05_diff_pct"), 2)})
                labs.append(f"{ {'B': '床B', 'C': '床C', 'A1': '区画A'}[s]}\n{'向きそろえ' if o == 'aligned' else '向き乱数'}\n{'1m' if c == 1 else '10cm'}")
                wd.append(g(o, s, c, "half", "p95_diff_pct") - g(o, s, c, "half", "p05_diff_pct"))
                cs.append(BLUE if c == 1.0 else ORANGE)
    wd = [round(v, 2) for v in wd]
    pd.DataFrame(sp_rows).to_csv(RES / "half_spread.csv", index=False)
    ax.bar(range(len(wd)), wd, color=cs)
    for i, v in enumerate(wd):
        ax.text(i, v + 0.2, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(wd))); ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylabel("③の5〜95%の幅（ポイント）")
    ax.set_ylim(0, max(wd) * 1.15)
    ax.set_title("③半分以上かかるマス：1回の数えの振れ（青＝マス1m、橙＝10cm）", fontsize=11)
    save(fig, "a1631_half_spread.png", SRC)

    print(json.dumps({k: v for k, v in main_res.items() if k != "summary"}, ensure_ascii=False))
    print(df[["orientation", "shape", "cell_m", "rule", "mean_diff_pct", "p05_diff_pct", "p95_diff_pct", "exact_share_pct"]].to_string())
    print(w.to_string())
    print(f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
