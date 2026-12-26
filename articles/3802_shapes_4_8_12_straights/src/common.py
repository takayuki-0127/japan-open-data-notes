"""共通：フォント・保存先・架空の模型の線路の共通の場（場の種3801）

曲線（1本で45度曲がる。半径1）と直線（長さ1）を1列につなぐ。長さはすべて曲線の半径を1とした値。
部品の番号：0＝左へ曲げた曲線、1＝右へ曲げた曲線、2＝直線、3＝半分の長さの直線
"""
from pathlib import Path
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
PURPLE, BROWN = "#8a5cc2", "#8c6a3f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return float(np.quantile(np.asarray(x), q, method="inverted_cdf"))


# ---------------- 共通の場 ----------------
FIELD_SEED = 3801
L, R, S, H = 0, 1, 2, 3
CURVE_DEG = 45                 # 曲線1本で曲がる角度
STRAIGHT = 1.0                 # 直線の長さ（曲線の半径＝1）
EPS = 1e-6                     # 端のずれがこれより小さければ「輪になる」
BASIC = (8, 0, 4, 0)           # 基本の箱：左の曲線8本＋直線4本
BOTH = (10, 2, 4, 0)           # 右へも曲げる箱：左10本・右2本＋直線4本


def orders(counts):
    """箱の中の部品（左・右・直線・半分の直線の本数）を1列に並べる順の全部。部品の番号の辞書の順"""
    left = np.array([counts], dtype=np.int8)
    seq = np.zeros((1, 0), dtype=np.int8)
    for _ in range(int(sum(counts))):
        row, kind = np.nonzero(left > 0)
        seq = np.concatenate([seq[row], kind[:, None].astype(np.int8)], axis=1)
        left = left[row]
        left[np.arange(len(row)), kind] -= 1
    return seq


def one_order(text):
    """文字で書いた並べ方（L・R・S・H）を部品の番号にする"""
    return np.array(["LRSH".index(c) for c in text], dtype=np.int8)


def walk(seq, deg=CURVE_DEG, straight=STRAIGHT):
    """つないでいったときの、つなぎ目の場所と向き。最初の端は (0,0)、向きは右。
    返り値：場所（並べ方, 部品の数＋1, 2）、向き（曲線何本ぶん左へ曲がったか。整数）"""
    seq = np.atleast_2d(seq)
    n = 360 // deg
    ang = np.radians(deg) * np.arange(n)
    c, s = np.cos(ang), np.sin(ang)
    b = np.radians(deg)
    ahead = np.array([np.sin(b), np.sin(b), straight, straight / 2])          # 進む向きの長さ
    side = np.array([1 - np.cos(b), -(1 - np.cos(b)), 0.0, 0.0])              # 左への長さ
    turn = np.where(seq == L, 1, np.where(seq == R, -1, 0)).astype(np.int16)
    head = np.zeros((len(seq), seq.shape[1] + 1), dtype=np.int16)
    np.cumsum(turn, axis=1, out=head[:, 1:])
    h = head[:, :-1] % n
    f, g = ahead[seq], side[seq]
    pos = np.zeros((len(seq), seq.shape[1] + 1, 2))
    np.cumsum(f * c[h] - g * s[h], axis=1, out=pos[:, 1:, 0])
    np.cumsum(f * s[h] + g * c[h], axis=1, out=pos[:, 1:, 1])
    return pos, head


def ends(seq, deg=CURVE_DEG, straight=STRAIGHT, part=50_000):
    """最後の端の、最初の端からの離れ（半径の何倍）と、向きがそろうか"""
    gap, same = [], []
    for i in range(0, len(seq), part):
        p, h = walk(seq[i:i + part], deg, straight)
        gap.append(np.hypot(p[:, -1, 0], p[:, -1, 1])); same.append(h[:, -1] % (360 // deg) == 0)
    return np.concatenate(gap), np.concatenate(same)


def is_loop(seq, deg=CURVE_DEG, straight=STRAIGHT):
    """輪になるか：場所のずれが EPS より小さく、向きがそろう"""
    gap, same = ends(seq, deg, straight)
    return (gap < EPS) & same


def shape_keys(loops, mirror=True):
    """輪の形の番号。どの部品から始めても、逆にたどっても同じ番号になる。mirror なら裏返しても同じ"""
    loops = np.atleast_2d(loops).astype(np.int64)
    m = loops.shape[1]
    swap = np.array([R, L, S, H])
    kinds = [loops, swap[loops[:, ::-1]]]                 # そのまま、逆にたどる（左右が入れかわる）
    if mirror:
        kinds += [swap[loops], loops[:, ::-1]]            # 裏返す、裏返して逆にたどる
    w = 4 ** np.arange(m - 1, -1, -1, dtype=np.int64)
    best = None
    for x in kinds:
        for r in range(m):
            v = np.roll(x, r, axis=1) @ w
            best = v if best is None else np.minimum(best, v)
    return best


def shapes(loops, mirror=True):
    """形ごとに1つずつの並べ方（形の番号の小さい順）と、その形になる並べ順の数"""
    key = shape_keys(loops, mirror)
    u, cnt = np.unique(key, return_counts=True)
    m = loops.shape[1]
    rep = (u[:, None] // 4 ** np.arange(m - 1, -1, -1, dtype=np.int64)) % 4
    return rep.astype(np.int8), cnt


def same_outline_rows(loops):
    """直線1本を半分の直線2本に書きかえた並べ方（部品の切れ目ではなく、線の形だけで同じかを見るため）"""
    return np.array([[v for k in one for v in ((H, H) if k == S else (k,))] for one in np.atleast_2d(loops)], dtype=np.int8)


def still_possible(seq, loop):
    """先頭から k 本（k＝1〜全部）をつないだところで、残りをうまく選べばまだ輪にできる並べ順の割合（%）"""
    m = seq.shape[1]; w = 4 ** np.arange(m - 1, -1, -1, dtype=np.int64)
    out = []
    for k in range(1, m + 1):
        head = seq[:, :k] @ w[:k]
        out.append(100 * float(np.isin(head, head[loop]).mean()))
    return out


def outline(one, deg=CURVE_DEG, straight=STRAIGHT, cut=16):
    """1つの並べ方の線の形（曲線は cut 等分した点。点は曲線の上にのる）。返り値：点と、点の始まりの部品の番号"""
    p, h = walk(one, deg, straight); p, h = p[0], h[0]
    pts, who = [], []
    b = np.radians(deg)
    for i, k in enumerate(one):
        a = b * h[i]; t = np.arange(cut) / cut
        if k in (L, R):
            sg = 1 if k == L else -1
            f, g = np.sin(b * t), sg * (1 - np.cos(b * t))
        else:
            ln = straight if k == S else straight / 2
            f, g = ln * t, np.zeros(cut)
        pts.append(p[i] + np.c_[f * np.cos(a) - g * np.sin(a), f * np.sin(a) + g * np.cos(a)])
        who += [i] * cut
    pts.append(p[-1:])
    return np.concatenate(pts), np.array(who)


def area(loops, deg=CURVE_DEG, straight=STRAIGHT):
    """輪の囲む広さ（半径を1とした広さ）。つなぎ目を結んだ多角形＋曲線のふくらみの分"""
    loops = np.atleast_2d(loops)
    p, _ = walk(loops, deg, straight)
    x, y = p[:, :, 0], p[:, :, 1]
    poly = 0.5 * (x[:, :-1] * y[:, 1:] - x[:, 1:] * y[:, :-1]).sum(axis=1)
    b = np.radians(deg); bulge = (b - np.sin(b)) / 2
    return np.abs(poly + bulge * ((loops == L).sum(axis=1) - (loops == R).sum(axis=1)))


def crosses(one, deg=CURVE_DEG, straight=STRAIGHT, cut=16):
    """輪の線が自分と交わるか・触れるか（曲線を cut 等分した折れ線で見る）と、
    2つ以上離れた部品どうしのいちばん近い所の長さ（線の途中の点どうしで見る）"""
    q, who = outline(one, deg, straight, cut)
    m = len(one); a, b = q[:-1], q[1:]
    d = b - a
    def cr(u, v): return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    r = a[None] - a[:, None]
    den = cr(d[:, None], d[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cr(r, d[None]) / den; u = cr(r, d[:, None]) / den
    gap = np.abs(who[:, None] - who[None]); gap = np.minimum(gap, m - gap)
    hit = (np.abs(den) > 1e-12) & (t > -1e-9) & (t < 1 + 1e-9) & (u > -1e-9) & (u < 1 + 1e-9) & (gap >= 2)
    dist = np.hypot(*(np.moveaxis(a[None] - a[:, None], -1, 0)))
    near = dist[gap >= 2].min()
    return bool(hit.any() or near < 1e-6), float(near)


def board_need(one, board, deg=CURVE_DEG, straight=STRAIGHT, step=0.1, cut=16):
    """板（長い辺, 短い辺）に置くとき、線の外側に残る余白のいちばん大きい値（負なら入らない）。
    向きは step 度おきに全部ためす。返り値：斜めも許す余白、45度おきの向きだけの余白"""
    q, _ = outline(one, deg, straight, cut)
    ang = np.radians(np.arange(0, 180, step))
    e = q @ np.stack([np.cos(ang), np.sin(ang)])
    w = e.max(axis=0) - e.min(axis=0)
    half = len(ang) // 2
    v = np.roll(w, -half)                                 # 直角の向きの幅
    room = np.minimum(board[0] - w, board[1] - v) / 2
    flat = room[::int(round(45 / step))]
    return float(room.max()), float(flat.max())


def bend_need(seq, deg=CURVE_DEG, straight=STRAIGHT, turns=12, aim=(0.0, 0.0)):
    """端がぴったり戻るのに要る曲げ。全部のつなぎ目（最後の端と最初の端のつなぎ目も入れる）を
    少しずつ曲げて輪を閉じるとき、いちばん大きく曲げる所の角度（度）を、できるだけ小さくした値。
    aim は閉じる場所のずれを許すときの行き先。返り値：その角度と、計算を終えたあとに残ったずれ
    （計算が落ち着かず、ずれが 1e-9 より大きく残った並べ方の角度は、無限大にして返す）"""
    seq = np.atleast_2d(seq); n, m = seq.shape
    b = np.radians(deg)
    p0, h0 = walk(seq, deg, straight)
    step = p0[:, 1:] - p0[:, :-1]                         # まっすぐつないだときの部品ごとの進み
    full = 2 * np.pi * np.round(h0[:, -1] * b / (2 * np.pi))
    off = h0[:, -1] * b - full                            # 向きの余り
    phi = np.zeros((n, m))                                # つなぎ目ごとの曲げ（部品 i の前。0 番目が閉じる所）
    I, J = np.triu_indices(m, 1)
    idx = np.arange(n)
    for _ in range(turns):
        c = np.cumsum(phi, axis=1)
        gx = np.cos(c) * step[:, :, 0] - np.sin(c) * step[:, :, 1]
        gy = np.sin(c) * step[:, :, 0] + np.cos(c) * step[:, :, 1]
        px = np.concatenate([np.zeros((n, 1)), np.cumsum(gx, axis=1)], axis=1)
        py = np.concatenate([np.zeros((n, 1)), np.cumsum(gy, axis=1)], axis=1)
        res = np.stack([px[:, -1] - aim[0], py[:, -1] - aim[1], phi.sum(axis=1) + off], axis=1)
        A = np.stack([-(py[:, -1:] - py[:, :-1]), px[:, -1:] - px[:, :-1], np.ones((n, m))], axis=1)  # (n,3,m)
        rhs = np.einsum("nkm,nm->nk", A, phi) - res       # A φ = rhs にしたい
        At = np.moveaxis(A, 1, 2)
        y = np.cross(At[:, I], At[:, J])                  # 候補の向き（2つのつなぎ目に直角）
        prod = np.einsum("npk,nmk->npm", y, At)
        den = np.abs(prod).sum(axis=2)
        num = np.einsum("npk,nk->np", y, rhs)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(den > 1e-12, np.abs(num) / den, -1.0)
        k = val.argmax(axis=1)
        d = val[idx, k]
        yk = y[idx, k] * np.sign(num[idx, k])[:, None]
        pr = np.einsum("nk,nmk->nm", yk, At)
        free = np.abs(pr) < 1e-9
        new = np.where(free, 0.0, d[:, None] * np.sign(pr))
        left = rhs - np.einsum("nkm,nm->nk", A, new)
        for i in range(n):                                # 残りを、動かせるつなぎ目で合わせる
            if np.abs(left[i]).max() > 1e-14:
                f = np.nonzero(free[i])[0]
                new[i, f] = np.linalg.lstsq(A[i][:, f], left[i], rcond=None)[0]
        phi = new
    c = np.cumsum(phi, axis=1)
    ex = (np.cos(c) * step[:, :, 0] - np.sin(c) * step[:, :, 1]).sum(axis=1)
    ey = (np.sin(c) * step[:, :, 0] + np.cos(c) * step[:, :, 1]).sum(axis=1)
    err = np.maximum(np.hypot(ex - aim[0], ey - aim[1]), np.abs(phi.sum(axis=1) + off))
    return np.where(err < 1e-9, np.degrees(np.abs(phi).max(axis=1)), np.inf), err


def wobble(one, sd_deg, runs, rng, deg=CURVE_DEG, straight=STRAIGHT):
    """つなぎ目（最後の端と最初の端の間を除く）が、1か所ごとに平均0・標準偏差 sd_deg 度の
    左右対称の山の形でばらつくときの、最後の端の、最初の端からの離れと向きのずれ（度）"""
    p, _ = walk(one, deg, straight); p = p[0]
    step = p[1:] - p[:-1]
    z = np.radians(sd_deg) * rng.standard_normal((runs, len(one) - 1))
    c = np.concatenate([np.zeros((runs, 1)), np.cumsum(z, axis=1)], axis=1)
    x = (np.cos(c) * step[:, 0] - np.sin(c) * step[:, 1]).sum(axis=1)
    y = (np.sin(c) * step[:, 0] + np.cos(c) * step[:, 1]).sum(axis=1)
    return np.hypot(x, y), np.degrees(np.abs(c[:, -1]))


def wobble_formula(one, sd_deg, deg=CURVE_DEG, straight=STRAIGHT):
    """ばらつきが小さいときの、離れの二乗の平均の平方根（式）：
    ばらつき×（つなぎ目から最後の端までの長さの二乗の合計）の平方根"""
    p, _ = walk(one, deg, straight); p = p[0]
    d2 = ((p[1:-1] - p[-1]) ** 2).sum(axis=1)
    return float(np.radians(sd_deg) * np.sqrt(d2.sum()))


def shuffled(counts, runs, rng):
    """箱の部品をでたらめな順に runs 回並べる：(runs, 部品の数) の一様な乱数を1回引き、小さい順に部品を置く"""
    parts = np.repeat(np.arange(4, dtype=np.int8), counts)
    return parts[np.argsort(rng.random((runs, len(parts))), axis=1, kind="stable")]


SHUFFLES = 100_000

FIELD_EXPECTED = {
    "basic_orders": 495, "basic_loops": 15, "basic_shapes": 3, "basic_shape_orders": [6, 6, 3],
    "basic_first5_gap": [4.0, 3.7739, 3.6955, 3.7739, 4.0], "basic_mean_gap": 2.09,
    "basic_areas": [7.1416, 7.8487, 8.1416],
    "both_orders": 120120, "both_loops": 456, "both_shapes": 23, "both_mean_gap": 3.6515,
    "shuffle_first": "LSLLLSLLLLSS", "shuffle_loops": 2911,
}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    got = {}
    seq = orders(BASIC); loop = is_loop(seq); gap, _ = ends(seq)
    rep, cnt = shapes(seq[loop])
    got["basic_orders"] = len(seq); got["basic_loops"] = int(loop.sum()); got["basic_shapes"] = len(rep)
    got["basic_shape_orders"] = cnt.tolist()
    got["basic_first5_gap"] = gap[:5].tolist(); got["basic_mean_gap"] = float(gap.mean())
    got["basic_areas"] = area(rep).tolist()
    seq = orders(BOTH); loop = is_loop(seq); gap, _ = ends(seq)
    got["both_orders"] = len(seq); got["both_loops"] = int(loop.sum()); got["both_shapes"] = len(shapes(seq[loop])[0])
    got["both_mean_gap"] = float(gap.mean())
    draw = shuffled(BASIC, SHUFFLES, np.random.default_rng([FIELD_SEED, 0]))
    got["shuffle_first"] = "".join("LRSH"[k] for k in draw[0]); got["shuffle_loops"] = int(is_loop(draw).sum())
    return got


def rounded(got, nd=4):
    """小数を四捨五入（round half up）した値にそろえる"""
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else ([f(x) for x in v] if isinstance(v, list) else v)
    return {k: f(v) for k, v in got.items()}
