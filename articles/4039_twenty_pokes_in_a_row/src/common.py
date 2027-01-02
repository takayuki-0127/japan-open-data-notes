"""共通：フォント・保存先・落ち葉の重なりの共通の場（場の種4029）"""
from pathlib import Path
from math import exp, pi, sqrt
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"
PURPLE, BROWN, YELLOW = "#7b5ea7", "#8a5a3b", "#d9a400"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種4029） ----------------
# 縦横1mの地面に、葉が1枚ずつ、でたらめな所へ平らに落ちる。あとの葉が上に乗る。葉は動かず、しならず、地面の端は反対側につながる。
# 葉の並びは落ちた順（0番が最初）。形は円か、同じ広さの楕円。
# 葉どうしが重なるかは形から決める（ますを使わない）。見える広さ・枚数の重なり・高さは、ますの真ん中が葉の中にあるかで決める。
FIELD_SEED = 4029
SIDE = 100.0                   # 地面の1辺（cm）
RADIUS = 3.0                   # 丸い葉の半径（cm）
LEAVES = 400                   # 落ちる葉の枚数
GRID = 400                     # 1辺のますの数（1ます2.5mm）
KINDS = {"round": ((3.0,), 1.0), "long": ((3.0,), 4.0), "mixed": ((2.0, 4.0), 1.0)}   # 形の名前：（半径の組, 縦横の比）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first3_x_cm": [76.627, 52.7766, 48.0335],
    "first3_y_cm": [48.7988, 78.811, 51.7578],
    "first3_turn": [1.7112, 1.6122, 2.9724],
    "cells_first3": [453, 453, 455],
    "hidden_pct": 67.1769,
    "layers_mean": 1.1305,
    "layers_max": 7,
    "overlap_pairs": 909,
    "uncovered": 90,
    "half_seen": 236,
    "any_seen": 398,
    "seen_first3_pct": [83.0022, 100.0, 1.0989],
    "seen_last_pct": 100.0,
    "rounds": 10,
    "round2": 75,
    "height_mean_stiff": 2.5688,
    "height_mean_half": 1.7512,
    "height_max_stiff": 10.0,
    "above_centre": 3,
    "move_centre": 10,
    "long_overlap_pairs": 1298,
    "long_uncovered": 70,
    "mixed_first5_radius": [4.0, 4.0, 4.0, 4.0, 2.0],
    "mixed_uncovered_big": 29,
    "formula_hidden_pct": 67.7798,
    "formula_layers": 1.131,
    "formula_uncovered_round": 87.4848,
    "formula_uncovered_long": 61.6546,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def ground_rng(seed, ground=0, remake=0):
    """地面1枚ごとの乱数。seed は記事の番号、remake は作り直しの番号（主な値は0）"""
    return np.random.default_rng([seed, remake, ground])


# ---- 葉を落とす ----
def drop(rng, n=LEAVES, kind="round", radii=None, ratio=None):
    """n 枚の葉。引く順は、場所 (n, 2)、向き n、大きさが2通りのときだけ大小の並べかえ。
    行＝葉、列＝場所の横・縦（cm）、長い方の半径、短い方の半径、向き"""
    sizes, asp = KINDS[kind]
    sizes, asp = radii or sizes, ratio or asp
    place = rng.uniform(0, SIDE, (n, 2)); turn = rng.uniform(0, pi, n)
    r = np.repeat(np.array(sizes, float), n // len(sizes))
    if len(sizes) > 1:
        r = rng.permutation(r)
    return np.column_stack([place, r * sqrt(asp), r / sqrt(asp), turn])


def cells_of(leaves, grid=GRID):
    """葉ごとの、葉の中にあるますの番号"""
    c = SIDE / grid; m = int(leaves[:, 2].max() / c) + 2; step = np.arange(-m, m + 1); out = []
    for part in np.array_split(leaves, max(1, len(leaves) * len(step) ** 2 // 150_000)):
        x, y, a, b, t = part.T[:, :, None, None]
        ix, iy = (x / c).astype(int) + step[None, :, None], (y / c).astype(int) + step[None, None]
        dx, dy = (ix + 0.5) * c - x, (iy + 0.5) * c - y
        inside = ((dx * np.cos(t) + dy * np.sin(t)) / a) ** 2 + ((dy * np.cos(t) - dx * np.sin(t)) / b) ** 2 <= 1
        out += np.split((ix % grid * grid + iy % grid)[inside], np.cumsum(inside.sum(axis=(1, 2)))[:-1])
    return out


def look_down(cells, grid=GRID):
    """上から見る。ますごとの「いちばん上の葉」（なければ −1）と「重なりの枚数」、葉ごとの「見える割合」"""
    size = np.array([len(q) for q in cells]); every = np.concatenate(cells)
    top = np.full(grid * grid, -1); top[every] = np.repeat(np.arange(len(cells)), size)   # 同じますは、あとの葉の番号が残る
    return top, np.bincount(every, minlength=grid * grid), np.bincount(top[top >= 0], minlength=len(cells)) / size


# ---- 葉どうしの重なり ----
def apart(d):
    """端がつながる地面での、横（縦）の離れ"""
    return (d + SIDE / 2) % SIDE - SIDE / 2


def overlaps(leaves):
    """葉どうしが重なるか（n×n の真偽。自分どうしは False）"""
    x, y, a, b, t = leaves.T; n = len(x)
    gx, gy = np.abs(x[None] - x[:, None]), np.abs(y[None] - y[:, None])
    near = np.minimum(gx, SIDE - gx) ** 2 + np.minimum(gy, SIDE - gy) ** 2 < (a[:, None] + a[None]) ** 2
    np.fill_diagonal(near, False)
    if np.allclose(a, b):
        return near
    hit = np.zeros((n, n), bool); i, j = np.nonzero(np.triu(near, 1)); s = np.linspace(0, 2 * pi, 180, endpoint=False)
    dx, dy = apart(x[None] - x[:, None]), apart(y[None] - y[:, None])
    for k in range(0, len(i), 1000):                       # 葉 j のふちの180点が、葉 i の中に入るか（形の同じ葉どうしで使う）
        p, q = i[k:k + 1000], j[k:k + 1000]
        ex, ey = a[q, None] * np.cos(s), b[q, None] * np.sin(s)
        px = dx[p, q][:, None] + ex * np.cos(t[q, None]) - ey * np.sin(t[q, None])
        py = dy[p, q][:, None] + ex * np.sin(t[q, None]) + ey * np.cos(t[q, None])
        u, w = px * np.cos(t[p, None]) + py * np.sin(t[p, None]), -px * np.sin(t[p, None]) + py * np.cos(t[p, None])
        hit[p, q] = ((u / a[p, None]) ** 2 + (w / b[p, None]) ** 2 < 1).any(axis=1)
    return hit | hit.T


def uncovered(hit):
    """丸見え：あとから落ちた葉のどれとも重ならない葉"""
    return ~np.triu(hit, 1).any(axis=1)


def pick_round(hit):
    """丸見えの葉だけを1巡ごとに全部拾うとき、葉ごとの拾われる巡（1巡目から）。葉の上に乗る葉の巡の最大＋1"""
    n = len(hit); r = np.ones(n, int)
    for i in range(n - 2, -1, -1):
        on = r[i + 1:][hit[i, i + 1:]]
        if len(on):
            r[i] = on.max() + 1
    return r


def covers(leaves, px, py):
    """葉が点の真上にあるか（葉×点の真偽）"""
    x, y, a, b, t = leaves.T[:, :, None]
    dx, dy = apart(px[None] - x), apart(py[None] - y)
    u, w = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    return (u / a) ** 2 + (w / b) ** 2 <= 1


def must_move(hit, on_point):
    """点を出すためにどかす葉（葉×点の真偽）。点の真上の葉と、どかす葉の上に乗った葉を、順にみな数える"""
    go = on_point.copy()
    for i in range(1, len(hit)):
        below = np.nonzero(hit[i, :i])[0]
        if len(below):
            go[i] |= go[below].any(axis=0)
    return go


def pile_height(cells, bend=0.0, grid=GRID):
    """ますごとの積もった高さ（葉の厚さ＝1）。bend=0 は少しもしならず、下のいちばん高い所に乗る。1 はぴったり沿う。0.5 はその真ん中"""
    h = np.zeros(grid * grid)
    for q in cells:
        under = h[q]; h[q] = (1 - bend) * under.max() + bend * under + 1
    return h


# ---- 式で決まる値 ----
def mean_layers(n=LEAVES, r=RADIUS):
    """1か所に重なる葉の平均の枚数（式）"""
    return n * pi * r * r / SIDE ** 2


def hidden_share(n=LEAVES, r=RADIUS):
    """葉に隠れる地面の割合（式）"""
    return 1 - (1 - pi * r * r / SIDE ** 2) ** n


def edge_length(a, b, m=20_000):
    """だ円のまわりの長さ（cm）"""
    s = (np.arange(m) + 0.5) * 2 * pi / m
    return float(np.sqrt((a * np.sin(s)) ** 2 + (b * np.cos(s)) ** 2).sum() * 2 * pi / m)


def meet_share(a1, b1, a2, b2):
    """でたらめな所・向きの2枚が重なる見込み（式。（広さの和＋まわりの長さの積÷2π）÷地面の広さ）"""
    return (pi * a1 * b1 + pi * a2 * b2 + edge_length(a1, b1) * edge_length(a2, b2) / (2 * pi)) / SIDE ** 2


def uncovered_by_formula(n=LEAVES, a=RADIUS, b=RADIUS):
    """同じ形の葉 n 枚のうち、丸見えの葉の平均の枚数（式）"""
    p = meet_share(a, b, a, b)
    return (1 - (1 - p) ** n) / p


# ---- 図 ----
def draw_ground(ax, leaves, colours, edge="white", lw=0.4, side=SIDE):
    """落ちた順に葉を描く。端をまたぐ葉は反対側にも描く"""
    from matplotlib.patches import Ellipse
    for i, (x, y, a, b, t) in enumerate(leaves):
        for ox in (-SIDE, 0, SIDE):
            for oy in (-SIDE, 0, SIDE):
                if -a < x + ox < side + a and -a < y + oy < side + a:
                    ax.add_patch(Ellipse((x + ox, y + oy), 2 * a, 2 * b, angle=np.degrees(t), fc=colours[i], ec=edge, lw=lw, zorder=2 + i * 1e-4))
    ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(True)


# ---- 確かめの値 ----
def field_check():
    """共通の場の確かめの値（丸める前）"""
    leaves = drop(ground_rng(FIELD_SEED)); cells = cells_of(leaves); hit = overlaps(leaves)
    top, count, seen = look_down(cells); rnd = pick_round(hit)
    got = {"first3_x_cm": [float(v) for v in leaves[:3, 0]], "first3_y_cm": [float(v) for v in leaves[:3, 1]],
           "first3_turn": [float(v) for v in leaves[:3, 4]], "cells_first3": [len(q) for q in cells[:3]],
           "hidden_pct": 100 * float((count > 0).mean()), "layers_mean": float(count.mean()), "layers_max": int(count.max()),
           "overlap_pairs": int(hit.sum()) // 2, "uncovered": int(uncovered(hit).sum()), "half_seen": int((seen >= 0.5).sum()),
           "any_seen": int((seen > 0).sum()), "seen_first3_pct": [100 * float(v) for v in seen[:3]],
           "seen_last_pct": 100 * float(seen[-1]), "rounds": int(rnd.max()), "round2": int((rnd == 2).sum()),
           "height_mean_stiff": float(pile_height(cells).mean()), "height_mean_half": float(pile_height(cells, 0.5).mean()),
           "height_max_stiff": float(pile_height(cells).max())}
    on = covers(leaves, np.array([50.0]), np.array([50.0])); got["above_centre"] = int(on.sum())
    got["move_centre"] = int(must_move(hit, on).sum())
    long_ = drop(ground_rng(FIELD_SEED), kind="long"); hl = overlaps(long_)
    got["long_overlap_pairs"] = int(hl.sum()) // 2; got["long_uncovered"] = int(uncovered(hl).sum())
    mix = drop(ground_rng(FIELD_SEED), kind="mixed"); got["mixed_first5_radius"] = [float(v) for v in mix[:5, 2]]
    got["mixed_uncovered_big"] = int(uncovered(overlaps(mix))[mix[:, 2] > 3].sum())
    got["formula_hidden_pct"] = 100 * hidden_share(); got["formula_layers"] = mean_layers()
    got["formula_uncovered_round"] = uncovered_by_formula(); got["formula_uncovered_long"] = uncovered_by_formula(a=6.0, b=1.5)
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
