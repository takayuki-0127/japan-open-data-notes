"""2423 柱の陰を考えずに扇の面積で見込むと、柱のある床で見える広さを何%多く見るのか？（見張りの視界）

企画136の共通の場（場の種2421）。G1 止まり（0度＝右）、90度・距離10。
扇の式（90÷360×π×10²）と、柱 P3 を入れた見える広さ（visible_area_one、光の筋36,000本）を比べ、
扇の式÷見える広さ−1 を数える。差を「柱そのものの広さ（扇の中にある柱の中）」と「柱の陰」に分ける。
確かめ：G1〜G6 × 4つの向き（24通り、止まり、90度・距離10）で、扇の式÷見える広さ−1 と、
床の外周で切った扇÷見える広さ−1。光の筋の本数（3,600・360,000）で値が動かないこと。
この記事は見える広さだけを数える（通る人は共通の場の確かめにだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, round_half_up

NO = 2423
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の見張りのゲーム、共通の場（柱5本・内の壁2枚、乱数 seed 2421）"
NO_RECT = np.zeros((0, 4))


def body_in_view(g, cell=0.005):
    """扇（床の外周で切る、柱・壁の陰は考えない）の中にある、柱・壁そのものの広さ。柱・壁ごとに返す"""
    out = []
    for x0, x1, y0, y1 in c.RECTS:
        xs = np.arange(x0 + cell / 2, x1, cell); ys = np.arange(y0 + cell / 2, y1, cell)
        X, Y = np.meshgrid(xs, ys)
        f = c.in_view(X.ravel(), Y.ravel(), g["x"], g["y"], g["face0"], g["angle"], g["range"], NO_RECT)
        out.append(float(f.sum() * cell * cell))
    return out


def split(g):
    sec = c.sector_area(g["angle"], g["range"])
    clip = c.visible_area_one(g, use_rects=False)
    vis = c.visible_area_one(g)
    body = body_in_view(g)
    bsum = sum(body)
    return {"sector_formula": sec, "clipped_sector": clip, "visible_area": vis,
            "over_formula_pct": 100 * (sec / vis - 1), "over_clipped_pct": 100 * (clip / vis - 1),
            "lost_by_floor_edge": sec - clip, "rect_body": bsum, "shadow": clip - bsum - vis,
            "rect_body_by_name": {nm: b for nm, b in zip(c.RECT_NAMES, body) if b > 0}}


def main():
    t_start = time.time()
    r = round_half_up
    got, raw = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

    # ---- 主な比べ：G1 止まり（0度）、90度・距離10 ----
    g1 = c.guard("G1", turn=None, rng_=10.0)
    m = split(g1)
    m.update({"guard": "G1", "face_deg": 0.0, "angle_deg": 90.0, "range": 10.0,
              "diff_formula_minus_visible": m["sector_formula"] - m["visible_area"],
              "shadow_share_of_diff_pct": 100 * m["shadow"] / (m["sector_formula"] - m["visible_area"]),
              "body_share_of_diff_pct": 100 * m["rect_body"] / (m["sector_formula"] - m["visible_area"]),
              "under_visible_vs_formula_pct": 100 * (1 - m["visible_area"] / m["sector_formula"])})
    out["main"] = m

    # ---- 確かめ1：光の筋の本数 ----
    out["by_rays"] = [{"n_ray": n, "visible_area": c.visible_area_one(g1, n_ray=n),
                       "over_formula_pct": 100 * (m["sector_formula"] / c.visible_area_one(g1, n_ray=n) - 1)}
                      for n in (3600, 36000, 360000)]

    # ---- 確かめ2：G1〜G6 × 4つの向き（24通り） ----
    rows = []
    for nm in c.GUARDS:
        for k in range(4):
            face = (c.GUARDS[nm][2] + 90 * k) % 360
            g = c.guard(nm, turn=None, rng_=10.0, face=face)
            s = split(g)
            rows.append({"guard": nm, "face_deg": face, "sector_formula": s["sector_formula"], "clipped_sector": s["clipped_sector"],
                         "visible_area": s["visible_area"], "over_formula_pct": s["over_formula_pct"],
                         "over_clipped_pct": s["over_clipped_pct"], "rect_body": s["rect_body"], "shadow": s["shadow"],
                         "lost_by_floor_edge": s["lost_by_floor_edge"],
                         "rects_in_view": "・".join(s["rect_body_by_name"].keys()) if s["rect_body_by_name"] else
                         ("（陰だけ）" if s["clipped_sector"] - s["visible_area"] > 1e-6 else "なし")})
    with_rect = [x for x in rows if x["clipped_sector"] - x["visible_area"] > 1e-6]
    mx = max(rows, key=lambda x: x["over_clipped_pct"])
    out["all24"] = {
        "mean_over_formula_pct": float(np.mean([x["over_formula_pct"] for x in rows])),
        "mean_over_clipped_pct": float(np.mean([x["over_clipped_pct"] for x in rows])),
        "n_with_rect": len(with_rect),
        "mean_over_clipped_pct_with_rect": float(np.mean([x["over_clipped_pct"] for x in with_rect])),
        "n_floor_edge_cut": int(sum(x["lost_by_floor_edge"] > 1e-6 for x in rows)),
        "max_over_clipped": {"guard": mx["guard"], "face_deg": mx["face_deg"], "over_clipped_pct": mx["over_clipped_pct"],
                             "visible_area": mx["visible_area"], "clipped_sector": mx["clipped_sector"]},
        "median_over_clipped_pct": float(c.q_inv([x["over_clipped_pct"] for x in rows], 0.5)),
    }
    out["rows24"] = rows

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rws[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rws:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "all24.csv", rows)
    wcsv(RES / "by_rays.csv", out["by_rays"])

    # ---- 図1：G1 の扇を、見える所・柱そのもの・柱の陰に塗り分ける ----
    cell = 0.02
    xs = np.arange(10 + cell / 2, 24, cell); ys = np.arange(8 + cell / 2, 32, cell)
    X, Y = np.meshgrid(xs, ys)
    px, py = X.ravel(), Y.ravel()
    in_fan = c.in_view(px, py, 12.0, 20.0, 0.0, 90.0, 10.0, NO_RECT)
    vis = c.in_view(px, py, 12.0, 20.0, 0.0, 90.0, 10.0)
    inside = np.zeros(len(px), dtype=bool)
    for x0, x1, y0, y1 in c.RECTS:
        inside |= (px > x0) & (px < x1) & (py > y0) & (py < y1)
    lab = np.zeros(len(px), dtype=np.int8)
    lab[in_fan & vis] = 1
    lab[in_fan & inside] = 2
    lab[in_fan & ~vis & ~inside] = 3
    with open(DATA / "g1_fan_class_counts.csv", "w", encoding="utf-8") as fo:
        fo.write("class,cells_0.02,area_grid\n")
        for k, nm in ((1, "見える所"), (2, "柱の中"), (3, "柱の陰")):
            fo.write(f"{nm},{int((lab == k).sum())},{(lab == k).sum() * cell * cell:.6f}\n")
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    cmap = ListedColormap(["#ffffff", LIGHT, GRAY, ORANGE])
    ax.imshow(lab.reshape(X.shape), origin="lower", extent=(10, 24, 8, 32), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    for (x0, x1, y0, y1), nm in zip(c.RECTS, c.RECT_NAMES):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.8))
    ax.plot(12, 20, "o", color=INK, ms=5); ax.text(12, 20.7, "G1", ha="center", fontsize=9)
    th = np.radians(np.linspace(-45, 45, 200))
    ax.plot(12 + 10 * np.cos(th), 20 + 10 * np.sin(th), color=INK, lw=0.6, ls="--")
    ax.plot([12, 12 + 10 * np.cos(th[0])], [20, 20 + 10 * np.sin(th[0])], color=INK, lw=0.6, ls="--")
    ax.plot([12, 12 + 10 * np.cos(th[-1])], [20, 20 + 10 * np.sin(th[-1])], color=INK, lw=0.6, ls="--")
    ax.set_xlim(10, 24); ax.set_ylim(8, 32); ax.set_aspect("equal")
    for col, nm in ((LIGHT, f"見える所 {r(m['visible_area'], 3):.3f}"), (GRAY, f"柱 P3 そのもの {r(m['rect_body'], 3):.3f}"),
                    (ORANGE, f"柱の陰 {r(m['shadow'], 3):.3f}")):
        ax.add_patch(Rectangle((0, 0), 0, 0, color=col, label=nm))
    ax.plot([], [], color=INK, lw=0.6, ls="--", label=f"扇の式の外形 {r(m['sector_formula'], 3):.3f}")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    ax.set_title("G1（右向き・90度・距離10）の扇の中", fontsize=12)
    save(fig, f"a{NO}_g1_fan_split.png", SRC + "。塗り分けは0.02刻みの格子、広さの数字は光の筋36,000本",
         y=-0.005)

    # ---- 図2：扇の式＝見える広さ＋柱そのもの＋陰 ----
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.barh(1, m["sector_formula"], color=GRAY, alpha=0.5)
    ax.text(m["sector_formula"] / 2, 1, f"扇の式 {r(m['sector_formula'], 3):.3f}", ha="center", va="center", fontsize=9.5)
    left = 0
    for v, col, nm, dy in ((m["visible_area"], LIGHT, "見える広さ", 0), (m["rect_body"], GRAY, "柱 P3 そのもの", -0.62),
                           (m["shadow"], ORANGE, "柱の陰", -0.62)):
        ax.barh(0, v, left=left, color=col)
        if dy == 0:
            ax.text(left + v / 2, 0, f"{nm} {r(v, 3):.3f}", ha="center", va="center", fontsize=9)
        else:
            ha = "right" if nm.startswith("柱 P3") else "left"
            xx_ = left + v / 2
            ax.annotate(f"{nm} {r(v, 3):.3f}", xy=(xx_, -0.4), xytext=(xx_ + (-2 if ha == "right" else 2), dy),
                        ha=ha, va="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
        left += v
    ax.set_yticks([1, 0]); ax.set_yticklabels(["見込み", "柱のある床"])
    ax.set_ylim(-0.85, 1.5)
    ax.set_xlim(0, 85); ax.set_xlabel("広さ（マス²）")
    ax.set_title(f"扇の式は見える広さを{r(m['over_formula_pct'], 2):.2f}%多く見る（差{r(m['diff_formula_minus_visible'], 3):.3f}）", fontsize=12)
    save(fig, f"a{NO}_formula_vs_visible.png", SRC + "。G1 止まり（右向き）90度・距離10", y=-0.06)

    # ---- 図3：24通りの「床の外周で切った扇÷見える広さ−1」 ----
    srt = sorted(rows, key=lambda x: -x["over_clipped_pct"])
    wcsv(DATA / "all24_sorted.csv", [{"guard": x["guard"], "face_deg": x["face_deg"], "over_clipped_pct": x["over_clipped_pct"],
                                      "over_formula_pct": x["over_formula_pct"]} for x in srt])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    xx = np.arange(len(srt))
    ax.bar(xx - 0.2, [x["over_clipped_pct"] for x in srt], 0.4, color=ORANGE, label="床の外周で切った扇÷見える広さ−1（柱・壁の分）")
    ax.bar(xx + 0.2, [x["over_formula_pct"] for x in srt], 0.4, color=LIGHT, label="扇の式÷見える広さ−1（外周の切れも入る）")
    for xi, x in zip(xx, srt):
        if x["over_formula_pct"] > 165:
            ax.text(xi + 0.2, 163, f"{x['over_formula_pct']:.1f}", ha="right", va="top", fontsize=6.5, rotation=90)
        if x["over_clipped_pct"] > 1e-6:
            ax.text(xi - 0.2, x["over_clipped_pct"] + 1, f"{x['over_clipped_pct']:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(xx); ax.set_xticklabels([f"{x['guard']} {int(x['face_deg'])}度" for x in srt], rotation=70, fontsize=7.5)
    ax.set_ylabel("多く見る割合（%）"); ax.set_ylim(0, 165)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    ax.set_title(f"24通りのうち{len(with_rect)}通りで柱・壁が見える所にかかる（平均{r(out['all24']['mean_over_clipped_pct'], 2):.2f}%）")
    save(fig, f"a{NO}_all24.png", SRC + "。G1〜G6 × 右・上・左・下向き、止まり、90度・距離10。165%を超える2本は上を切った")

    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
