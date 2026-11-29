"""A1640 斜め上から撮った写真の上で長さを測ると、手前と奥でどれだけずれ、写真の上で数えた面積はどう狂うのか。
企画70の共通の場（写真F：床B（12m×9m から 4m×3m を欠いた L 字、96㎡）を斜め上から撮った写真）。seed 1640"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1640
rng = np.random.default_rng(SEED)
SRC = "出典：架空の店の L 字の床を斜め上から撮った写真（作成者が置いた形・カメラと乱数、seed 1640）"

# 床B：x は手前の辺に沿う向き（12m）、y は奥へ向かう向き（9m）。欠きは奥の右（x 8〜12m、y 6〜9m）
FLOOR = np.array([(0, 0), (12, 0), (12, 6), (8, 6), (8, 9), (0, 9)], float)
CENTER = np.array([6.0, 4.5])
IMG_W, IMG_H = 4000, 3000
H0, PHI0 = 6.0, 35.0       # 基本：カメラの高さ 6m、向きは水平から 35° 下（床の真ん中へ向ける）
SD_CLICK = 2.0             # 写真の上で点を読む誤差（画素、標準偏差）：この場面だけ
N = 2000


def polyarea(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class Cam:
    """床の真ん中へ向けたカメラ。写真の中に床がちょうど収まる（端から1割の余白）ように画角を決める"""
    def __init__(self, H, phi):
        self.H, self.phi = H, phi
        t = np.radians(phi)
        back = H / np.tan(t) if phi < 90 else 0.0
        self.C = np.array([CENTER[0], CENTER[1] - back, H])
        self.fw = np.array([0, np.cos(t), -np.sin(t)])
        self.up = np.array([0, np.sin(t), np.cos(t)])
        self.rt = np.array([1.0, 0, 0])
        self.f = 1.0
        n = self._norm(FLOOR)
        self.f = min(0.9 * IMG_W / 2 / np.abs(n[:, 0]).max(), 0.9 * IMG_H / 2 / np.abs(n[:, 1]).max())

    def _norm(self, xy):
        P = np.c_[xy, np.zeros(len(xy))] - self.C
        zc = P @ self.fw
        return np.c_[(P @ self.rt) / zc, (P @ self.up) / zc]

    def proj(self, xy):
        n = self._norm(np.atleast_2d(xy))
        return np.c_[IMG_W / 2 + self.f * n[:, 0], IMG_H / 2 - self.f * n[:, 1]]


def homog(src, dst):
    """4点の対応から、写真の上の点→床の上の点への写し方（射影の直し）を解く"""
    A, b = [], []
    for (u, v), (x, y) in zip(src, dst):
        A.append([u, v, 1, 0, 0, 0, -u * x, -v * x]); b.append(x)
        A.append([0, 0, 0, u, v, 1, -u * y, -v * y]); b.append(y)
    h = np.linalg.solve(np.array(A), np.array(b))
    return np.append(h, 1).reshape(3, 3)


def apply_h(Hm, pts):
    q = np.c_[pts, np.ones(len(pts))] @ Hm.T
    return q[:, :2] / q[:, 2:3]


def click(p, rng, sd=SD_CLICK):
    return np.round(p + rng.normal(0, sd, p.shape))


def seg_len(cam, a, b):
    pa, pb = cam.proj(np.array([a, b]))
    return float(np.hypot(*(pb - pa)))


def naive(cam):
    """写真の上の長さを、手前の辺（12m）で決めた1画素あたりの長さで m に直す"""
    img = cam.proj(FLOOR)
    s_front = 12.0 / seg_len(cam, (0, 0), (12, 0))
    s_mid = 1.0 / seg_len(cam, (5.5, 4.5), (6.5, 4.5))     # 真ん中に置いた1mの棒（手前の辺と同じ向き）
    a_px = polyarea(img)
    return img, s_front, s_mid, a_px


main = {"floor_area_m2": polyarea(FLOOR), "floor_perimeter_m": 42.0, "H": H0, "phi": PHI0, "sd_click_px": SD_CLICK}
cam = Cam(H0, PHI0)
img, s_front, s_mid, a_px = naive(cam)
main["camera_xyz_m"] = [round(float(v), 4) for v in cam.C]
main["focal_px"] = round(float(cam.f), 2)
corner = pd.DataFrame({"corner": list("ABCDEF"), "x_m": FLOOR[:, 0], "y_m": FLOOR[:, 1],
                       "u_px": img[:, 0].round(2), "v_px": img[:, 1].round(2)})
corner.to_csv(DATA / "floor_corners.csv", index=False)

# ---- 1. 手前と奥の1mの長さ（手前の辺で決めた物差しで読む） ----
rows = []
for y in np.arange(0, 9.5, 0.5):
    across = seg_len(cam, (5.5, y), (6.5, y)) * s_front
    depth = seg_len(cam, (6, y), (6, y + 1)) * s_front if y <= 8 else np.nan
    rows.append({"y_m": y, "across_1m_read_m": round(across, 4), "depth_1m_read_m": round(depth, 4) if y <= 8 else None})
seg = pd.DataFrame(rows)
seg.to_csv(RES / "segments.csv", index=False)
main["across_front"] = float(seg.across_1m_read_m.iloc[0])
main["across_back"] = float(seg[seg.y_m == 9].across_1m_read_m.iloc[0])
main["depth_front"] = float(seg[seg.y_m == 0].depth_1m_read_m.iloc[0])
main["depth_back"] = float(seg[seg.y_m == 8].depth_1m_read_m.iloc[0])
# 辺の長さ（手前の辺の物差しで読む）
edges = {"手前の辺 A-B（12m）": (0, 1), "右の辺 B-C（6m）": (1, 2), "欠きの辺 C-D（4m）": (2, 3), "欠きの辺 D-E（3m）": (3, 4),
         "奥の辺 E-F（8m）": (4, 5), "左の辺 F-A（9m）": (5, 0)}
er = []
for k, (i, j) in edges.items():
    t = float(np.hypot(*(FLOOR[j] - FLOOR[i])))
    r_ = float(np.hypot(*(img[j] - img[i]))) * s_front
    er.append({"edge": k, "true_m": t, "read_front_scale_m": round(r_, 4), "ratio": round(r_ / t, 4),
               "read_mid_scale_m": round(float(np.hypot(*(img[j] - img[i]))) * s_mid, 4)})
pd.DataFrame(er).to_csv(RES / "edges.csv", index=False)
main["edges"] = er

# ---- 2. 写真の上で数えた面積 ----
main["area_front_scale_m2"] = round(a_px * s_front ** 2, 4)
main["area_mid_scale_m2"] = round(a_px * s_mid ** 2, 4)
main["area_front_ratio"] = round(a_px * s_front ** 2 / 96, 4)
main["area_mid_ratio"] = round(a_px * s_mid ** 2 / 96, 4)
# 手前半分（y<4.5）と奥（y≥4.5）の取り分
front_poly = np.array([(0, 0), (12, 0), (12, 4.5), (0, 4.5)])
fa_px = polyarea(cam.proj(front_poly))
main["front_half_true_m2"] = polyarea(front_poly)
main["front_half_true_share_pct"] = round(polyarea(front_poly) / 96 * 100, 2)
main["front_half_photo_share_pct"] = round(fa_px / a_px * 100, 2)
# 1m×1m のマスの写真の上の面積（手前の辺の物差しで読む）
cells = []
for y in range(9):
    for x in range(12):
        if x >= 8 and y >= 6:
            continue
        sq = np.array([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], float)
        cells.append({"x": x, "y": y, "area_read_m2": round(polyarea(cam.proj(sq)) * s_front ** 2, 4)})
cells = pd.DataFrame(cells)
cells.to_csv(RES / "cells.csv", index=False)
main["cell_min"] = float(cells.area_read_m2.min()); main["cell_max"] = float(cells.area_read_m2.max())
main["cell_max_over_min"] = round(main["cell_max"] / main["cell_min"], 3)

# ---- 3. 床に置いた正方形の見本（1辺 s m）で写真を真上から見た形に直す（射影の直し） ----
def rectify_area(cam, side, rng, n=N, sd=SD_CLICK, at=(1.0, 1.0)):
    x0, y0 = at
    ref = np.array([(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)])
    ref_img = cam.proj(ref); fl_img = cam.proj(FLOOR)
    out = np.empty(n)
    for i in range(n):
        Hm = homog(click(ref_img, rng, sd), ref)
        out[i] = polyarea(apply_h(Hm, click(fl_img, rng, sd)))
    return out


def stat(a):
    r = (a / 96 - 1) * 100
    return {"mean_pct": round(float(r.mean()), 3), "median_pct": round(float(np.median(r)), 3), "sd_pct": round(float(r.std()), 3),
            "p5_pct": round(float(np.percentile(r, 5)), 3), "p95_pct": round(float(np.percentile(r, 95)), 3),
            "within1_pct": round(float((np.abs(r) <= 1).mean() * 100), 2),
            "within5_pct": round(float((np.abs(r) <= 5).mean() * 100), 2)}


rect = {}
keep = []
for side in [1.0, 2.0, 4.0]:
    a = rectify_area(cam, side, rng)
    rect[str(side)] = stat(a)
    keep.append(pd.DataFrame({"ref_side_m": side, "rep": np.arange(N), "area_m2": a.round(4)}))
# 見本を床の大部分にかかる 6m 角にした場合（角は (1,0)〜(7,6)）
a = rectify_area(cam, 6.0, rng, at=(1.0, 0.0))
rect["6.0"] = stat(a)
keep.append(pd.DataFrame({"ref_side_m": 6.0, "rep": np.arange(N), "area_m2": a.round(4)}))
# 読みの誤差ありで、手前の辺の物差しのまま数えた面積
nv = []
for i in range(N):
    ci = click(img, rng)
    sf = 12.0 / float(np.hypot(*(ci[1] - ci[0])))
    nv.append(polyarea(ci) * sf ** 2)
rect["naive_front"] = stat(np.array(nv))
main["rectify"] = rect
pd.concat(keep).to_csv(DATA / "rectify_repeats.csv", index=False)

# ---- 4. 確かめ：カメラの高さ×向き（各 500 回） ----
rob = []
for H in [6.0, 10.0, 15.0]:
    for phi in [20.0, 35.0, 50.0, 70.0, 90.0]:
        c = Cam(H, phi)
        im, sf, sm, ap = naive(c)
        b = (0, 1)
        back = seg_len(c, (0, 9), (8, 9)) * sf / 8
        dep = seg_len(c, (0, 0), (0, 9)) * sf / 9
        r2 = stat(rectify_area(c, 2.0, rng, n=500))
        rob.append({"H_m": H, "phi_deg": phi, "focal_px": round(float(c.f), 1),
                    "fov_w_deg": round(float(2 * np.degrees(np.arctan(IMG_W / 2 / c.f))), 1),
                    "back_edge_ratio": round(back, 4), "left_edge_ratio": round(dep, 4),
                    "area_front_ratio": round(ap * sf ** 2 / 96, 4), "area_mid_ratio": round(ap * sm ** 2 / 96, 4),
                    "front_half_photo_share_pct": round(polyarea(c.proj(front_poly)) / ap * 100, 2),
                    "rect2_median_pct": r2["median_pct"], "rect2_p5_pct": r2["p5_pct"], "rect2_p95_pct": r2["p95_pct"], "rect2_within5_pct": r2["within5_pct"]})
# 読みの誤差の大きさ（基本のカメラ、見本 1・2・4m）
for sd in [1.0, 4.0]:
    for side in [1.0, 2.0, 4.0]:
        r = stat(rectify_area(cam, side, rng, n=500, sd=sd))
        rob.append({"H_m": H0, "phi_deg": PHI0, "sd_click": sd, "ref_side_m": side,
                    "rect_median_pct": r["median_pct"], "rect_p5_pct": r["p5_pct"], "rect_p95_pct": r["p95_pct"], "rect_within5_pct": r["within5_pct"]})
rb = pd.DataFrame(rob)
rb.to_csv(RES / "robust.csv", index=False)
g = rb[rb.phi_deg.notna() & rb.area_front_ratio.notna()]
main["robust_area_front_ratio_range"] = [float(g.area_front_ratio.min()), float(g.area_front_ratio.max())]
main["robust_area_mid_ratio_range"] = [float(g.area_mid_ratio.min()), float(g.area_mid_ratio.max())]
g2 = g[g.phi_deg < 90]
main["robust_area_front_ratio_range_oblique"] = [float(g2.area_front_ratio.min()), float(g2.area_front_ratio.max())]
main["robust_rect2_within5_range"] = [float(g.rect2_within5_pct.min()), float(g.rect2_within5_pct.max())]
main["robust_back_edge_ratio_range_oblique"] = [float(g2.back_edge_ratio.min()), float(g2.back_edge_ratio.max())]
main["robust_front_share_range_oblique"] = [float(g2.front_half_photo_share_pct.min()), float(g2.front_half_photo_share_pct.max())]
main["robust_area_mid_ratio_range_oblique"] = [float(g2.area_mid_ratio.min()), float(g2.area_mid_ratio.max())]
main["fov_w_deg"] = round(float(2 * np.degrees(np.arctan(IMG_W / 2 / cam.f))), 1)

# ---- 図1：写真に写った床と 1m のマス ----
fig, ax = plt.subplots(figsize=(7.6, 5.4))
for _, c in cells.iterrows():
    sq = np.array([(c.x, c.y), (c.x + 1, c.y), (c.x + 1, c.y + 1), (c.x, c.y + 1)], float)
    p = cam.proj(sq)
    ax.fill(p[:, 0], p[:, 1], color=LIGHT, ec="white", lw=0.8)
p = np.vstack([img, img[:1]])
ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=2)
for (_, r), q in zip(corner.iterrows(), img):
    ax.annotate(r.corner, q, textcoords="offset points", xytext=(6, 4), fontsize=10, color=INK)
ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_aspect("equal")
ax.set_xlabel("写真の横（画素）"); ax.set_ylabel("写真の縦（画素）")
ax.set_title(f"高さ{H0:g}m・{PHI0:g}°下向きで撮った L 字の床（1mのマス。いちばん大きいマスは小さいマスの{main['cell_max_over_min']}倍）", fontsize=10.5)
save(fig, "a1640_photo.png", SRC)

# ---- 図2：手前から奥へ、1m がいくつに読めるか ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(seg.y_m, seg.across_1m_read_m, "o-", color=BLUE, label="横向きの1m（手前の辺と同じ向き）")
ax.plot(seg.y_m + 0.5, seg.depth_1m_read_m, "s-", color=ORANGE, label="奥行きの向きの1m（区間の真ん中に点）")
ax.axhline(1, color=GRAY, lw=0.8)
ax.set_ylim(0, 1.1); ax.set_xlabel("手前の辺からの奥行き（m）"); ax.set_ylabel("写真の上で読んだ長さ（m）")
ax.set_title("手前の辺（12m）で物差しを決めて読んだ、床の上の1m")
ax.legend(fontsize=9, frameon=False, loc="lower left")
save(fig, "a1640_near_far.png", SRC)

# ---- 図3：面積の読み方ごとの比 ----
fig, ax = plt.subplots(figsize=(8, 4.2))
lab = ["手前の辺の\n物差しのまま", "真ん中の1mの\n物差しのまま", "1m角の見本で\n直す", "2m角の見本で\n直す", "4m角の見本で\n直す"]
val = [main["area_front_ratio"] * 100, main["area_mid_ratio"] * 100,
       100 + rect["1.0"]["median_pct"], 100 + rect["2.0"]["median_pct"], 100 + rect["4.0"]["median_pct"]]
err_lo = [0, 0] + [rect[k]["median_pct"] - rect[k]["p5_pct"] for k in ["1.0", "2.0", "4.0"]]
err_hi = [0, 0] + [rect[k]["p95_pct"] - rect[k]["median_pct"] for k in ["1.0", "2.0", "4.0"]]
ax.bar(range(5), val, color=[ORANGE, ORANGE, BLUE, BLUE, BLUE], width=0.6)
ax.errorbar(range(2, 5), val[2:], yerr=[err_lo[2:], err_hi[2:]], fmt="none", ecolor=INK, capsize=5)
txt = [f"{round(main['area_front_ratio'] * 100, 2):g}%", f"{round(main['area_mid_ratio'] * 100, 2):g}%"] + \
      [f"差の中央値\n{rect[k]['median_pct']:+g}%" for k in ["1.0", "2.0", "4.0"]]
for i, (v, t) in enumerate(zip(val, txt)):
    ax.text(i + 0.33, v + 2, t, ha="left" if i >= 2 else "center", fontsize=8.5)
ax.axhline(100, color=GRAY, lw=0.8)
ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9)
ax.set_ylim(0, 180); ax.set_ylabel("写真から出した面積÷本当の96㎡（%）")
ax.set_title("写真の上で数えた面積（見本で直すときは中央値、線は5〜95%、2,000回）")
save(fig, "a1640_area.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1640_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False))
print(rb.to_string())
print("sec", main["run_sec"])
