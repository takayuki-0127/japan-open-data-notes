"""共通：フォント・保存先・石の角の取れ方の共通の場（場の種3729）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3729） ----------------
# 石の断面を、角のある平らな形（へこみのない多角形）に置く。1回当たるたびに、でたらめな向きでいちばん出た所が、
# その向きに直角な線で、決まった広さだけ平らに欠ける。重さは断面の広さで代える。決まりは、どれも作成者が置いたもの。
FIELD_SEED = 3729
BASKETS = 50                  # かごの数
STONES = 200                  # 1かごの石の数
FACES = 7                     # 始めの形の面の数
TURN = 0.3                    # 面の向きのずれ（面と面の間の角度に対する割合、±）
NEAR, FAR = 0.7, 1.3          # 真ん中から面までの遠さの幅
CHIP = 0.002                  # 1回の欠け（始めの広さに対する割合）
HITS = 100                    # 当たる回数（0.2%×100回＝2割）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "stone1_first_corner": [0.6756, 0.2734],
    "round_start_stone_1_to_5": [90.964, 84.1486, 84.8053, 83.1568, 88.1504],
    "round_100_stone_1_to_5": [97.3715, 95.226, 94.0051, 94.1991, 95.882],
    "slim_start_stone_1_to_5": [1.1063, 1.3816, 1.4875, 1.3366, 1.1451],
    "corners_100_stone_1_to_5": [22, 22, 24, 24, 21],
    "mean_round_0": 87.4039,
    "mean_round_25": 92.8141,
    "mean_round_50": 94.5778,
    "mean_round_75": 95.4925,
    "mean_round_100": 96.0397,
    "mean_slim_0": 1.3063,
    "mean_slim_100": 1.2145,
    "mean_wide_0": 1.3455,
    "mean_thin_0": 1.0342,
    "mean_wide_100": 1.1216,
    "mean_thin_100": 0.9266,
    "mean_area_100": 0.8,
    "all_corners_100": 226445,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def basket_mean(v, stones=STONES):
    """石ごとの値を、かごごとの平均にする"""
    return np.asarray(v, float).reshape(-1, stones).mean(1)


def mean_band(v):
    """かごごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """かごごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号のかごを組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 始めの形（どれも広さ1。角は左回りの順。返り値は 角の座標［石×角×2］と、角の数［石］） ----
def random_stones(n=BASKETS * STONES, seed=FIELD_SEED, faces=FACES, turn=TURN, near=NEAR, far=FAR):
    """でたらめな形：faces 本の線で囲む。線の向きは、等間隔（始めの向きはでたらめ）から±turn×間隔ずらし、真ん中からの遠さは near〜far。
    面が faces 個に足りない形（ほかの線に隠れた線がある形）は使わず、引き直す。乱数は [seed, 0] から、4,000個ずつ、向き・遠さの順に引く"""
    rng = np.random.default_rng([seed, 0]); got = []; have = 0; step = 2 * np.pi / faces
    while have < n:
        a = (np.arange(faces) + turn * rng.uniform(-1, 1, (4000, faces))) * step; r = rng.uniform(near, far, (4000, faces))
        b, s = np.roll(a, -1, 1), np.roll(r, -1, 1); det = np.sin(b - a)                 # となりの線との交わり
        v = np.stack([(r * np.sin(b) - s * np.sin(a)) / det, (s * np.cos(a) - r * np.cos(b)) / det], 2)
        e = v - np.roll(v, 1, 1); ok = ((-np.sin(a) * e[:, :, 0] + np.cos(a) * e[:, :, 1]) > 0).all(1)
        got.append(v[ok]); have += int(ok.sum())
    v = np.concatenate(got)[:n]
    return v / np.sqrt(area(v, np.full(n, faces)))[:, None, None], np.full(n, faces)


def same_stones(kind, n=BASKETS * STONES, long=2.0):
    """同じ形を n 個："square" 正方形、"triangle" 正三角形、"box" 縦横 long 対1の四角"""
    if kind == "triangle":
        t = np.arange(3) * 2 * np.pi / 3; v = np.stack([np.cos(t), np.sin(t)], 1)
    else:
        w = long if kind == "box" else 1.0; v = np.array([[0, 0], [w, 0], [w, 1], [0, 1.0]])
    v = np.broadcast_to(v, (n,) + v.shape).copy(); k = np.full(n, v.shape[1])
    return v / np.sqrt(area(v, k))[:, None, None], k


# ---- 形を測る（角の座標から、そのまま出す。向きの刻みは使わない） ----
def _next(v, k):
    """1つ先の角（k 個めより後ろは、始めの角で埋める）"""
    i = np.arange(v.shape[1]); j = np.where(i[None] + 1 < k[:, None], i[None] + 1, 0)
    return np.take_along_axis(v, j[:, :, None], 1), i[None] < k[:, None]


def area(v, k):
    w, on = _next(v, k); o = v[:, :1]; a, b = v - o, w - o
    return 0.5 * ((a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]) * on).sum(1)


def around(v, k):
    """まわりの長さ"""
    w, on = _next(v, k); return (np.hypot(*np.moveaxis(w - v, 2, 0)) * on).sum(1)


def roundness(v, k):
    """丸さ（%）＝4×円周率×広さ÷まわりの長さの2乗×100。円なら100"""
    return 400 * np.pi * area(v, k) / around(v, k) ** 2


def widths(v, k):
    """いちばん広い幅（いちばん遠い角どうしの距離）と、いちばん狭い幅（どれかの面に直角な向きの幅の、いちばん小さい値）"""
    wide, thin = np.empty(len(v)), np.empty(len(v))
    for s in range(0, len(v), 2000):
        a, m = v[s:s + 2000], k[s:s + 2000]; a = a[:, :m.max()]; b, on = _next(a, m); a = np.where(on[:, :, None], a, a[:, :1])
        x, y = a[:, :, 0], a[:, :, 1]
        wide[s:s + 2000] = np.sqrt(((x[:, :, None] - x[:, None]) ** 2 + (y[:, :, None] - y[:, None]) ** 2).max((1, 2)))
        e = np.where(on[:, :, None], b - a, 0); L = np.hypot(e[:, :, 0], e[:, :, 1]); good = L > 1e-12; L = np.where(good, L, 1)
        far = (e[:, :, None, 0] / L[:, :, None] * (y[:, None] - y[:, :, None]) - e[:, :, None, 1] / L[:, :, None] * (x[:, None] - x[:, :, None])).max(2)
        thin[s:s + 2000] = np.where(good, far, np.inf).min(1)
    return wide, thin


def slimness(v, k):
    """長さと幅の比＝いちばん広い幅÷いちばん狭い幅"""
    a, b = widths(v, k); return a / b


# ---- 1回当たる ----
def chip_once(v, k, angle, cut):
    """石ごとに、向き angle（ラジアン）でいちばん出た所を、その向きに直角な線で、広さ cut だけ切り落とす（cut＝0 の石はそのまま）。
    線の深さは、出た角から左右の角へ順にたどり、切り落とす広さを台形ごとに足して、式で求める"""
    n = len(v); row = np.arange(n); c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    h = v[:, :, 0] * c + v[:, :, 1] * s; h[np.arange(v.shape[1])[None] >= k[:, None]] = -np.inf
    x = -v[:, :, 0] * s + v[:, :, 1] * c                                   # 左回りに進むと、上では x が増える
    top = h.argmax(1); lo, hi = top.copy(), top.copy()                       # lo は右回り側、hi は左回り側の、切り落とす最後の角
    lev = h[row, top].copy(); xl, xh = x[row, top].copy(), x[row, top].copy(); left = np.array(cut, float)
    zero = left <= 0; act = np.flatnonzero(~zero); turns = 0
    while len(act):
        turns += 1
        if turns > v.shape[1] + 2:
            raise RuntimeError("欠けが、残っている石より大きい（回数が多すぎる）")
        r = act; a, b = (lo[r] - 1) % k[r], (hi[r] + 1) % k[r]; ha, hb = h[r, a], h[r, b]; to = np.maximum(ha, hb); d = lev[r] - to
        with np.errstate(divide="ignore", invalid="ignore"):
            ga = np.where(h[r, lo[r]] > ha, (x[r, a] - x[r, lo[r]]) / (h[r, lo[r]] - ha), 0.0)   # 1下がるごとの x の動き
            gb = np.where(h[r, hi[r]] > hb, (x[r, b] - x[r, hi[r]]) / (h[r, hi[r]] - hb), 0.0)
        w = xh[r] - xl[r]; g = gb - ga; full = d * (w + g * d / 2); done = full >= left[r]
        q = np.where(done, 2 * left[r] / (w + np.sqrt(np.maximum(w * w + 2 * g * left[r], 0)) + 1e-300), d)
        xl[r] += ga * q; xh[r] += gb * q; lev[r] -= q
        u = r[~done]; left[u] -= full[~done]; am, bm = (ha >= hb)[~done], (hb >= ha)[~done]
        i, j = u[am], u[bm]; lo[i] = a[~done][am]; xl[i] = x[i, lo[i]]; hi[j] = b[~done][bm]; xh[j] = x[j, hi[j]]
        act = u
    keep = k - ((hi - lo) % k + 1); m = np.where(zero, k, keep + 2); N = int(m.max()); idx = np.arange(N)[None]
    src = np.where(zero[:, None], idx, hi[:, None] + idx) % k[:, None]        # 新しい並び：切り口の左端、残った角、切り口の右端
    out = np.take_along_axis(v, src[:, :, None], 1); c, s = c[:, 0], s[:, 0]; z = np.flatnonzero(~zero)
    out[z, 0] = np.stack([lev * c - xh * s, lev * s + xh * c], 1)[z]
    out[z, m[z] - 1] = np.stack([lev * c - xl * s, lev * s + xl * c], 1)[z]
    return out, m


def face_angle(v, k, u):
    """まわりの長さに比例してでたらめに選んだ面の、外向きの直角の向き（平らな所にも当たる場面で使う）"""
    w, on = _next(v, k); e = (w - v) * on[:, :, None]; c = np.cumsum(np.hypot(e[:, :, 0], e[:, :, 1]), 1)
    i = np.minimum((c <= (u * c[:, -1])[:, None]).sum(1), k - 1); e = e[np.arange(len(v)), i]
    return np.arctan2(-e[:, 0], e[:, 1])


def tumble(stones, chips, seed=FIELD_SEED, stream=1, marks=(), flat=0.0, rest=False, each=None, until=None):
    """石に順に当てる。chips は、回ごとの欠けの広さの並び（1つの値か、石ごとの値の並び）。始めの広さを1とする。
    乱数は [seed, stream] から、1回ごとに、向き random(石の数) を引く。flat＞0 のときだけ、続けて random((2, 石の数)) を引く。
    flat：この割合の回は、いちばん出た所でなく、まわりの長さに比例して選んだ面が、面ごと平らに欠ける。
    rest：True なら、欠けを「そのときの広さ」に対する割合にする。each(回, v, k)：毎回あとに呼ぶ関数。
    until(回, v, k)：石ごとの真偽を返す関数。True になった石は、そのあと欠けない。
    返り値：最後の（v, k）と、marks の回の（v, k）の dict（0回めも可）"""
    v, k = stones; rng = np.random.default_rng([seed, stream]); n = len(v); kept = {}; alive = np.ones(n, bool)
    if 0 in marks:
        kept[0] = (v, k)
    for t, c in enumerate(chips, 1):
        ang = rng.random(n) * 2 * np.pi
        if flat > 0:
            u = rng.random((2, n)); ang = np.where(u[0] < flat, face_angle(v, k, u[1]), ang)
        c = np.where(alive, np.broadcast_to(np.asarray(c, float), (n,)) * (area(v, k) if rest else 1.0), 0.0)
        v, k = chip_once(v, k, ang, c)
        if t in marks:
            kept[t] = (v, k)
        if each is not None:
            each(t, v, k)
        if until is not None:
            alive &= ~until(t, v, k)
            if not alive.any():
                break
    return (v, k), kept


def field_check():
    """共通の場の確かめの値（丸める前）"""
    s = random_stones(); (v, k), m = tumble(s, [CHIP] * HITS, marks=(0, 25, 50, 75, 100)); r = {t: roundness(*m[t]) for t in m}
    a0, a1 = slimness(*s), slimness(v, k); w0, t0 = widths(*s); w1, t1 = widths(v, k)
    return {"stone1_first_corner": [float(i) for i in s[0][0, 0]], "round_start_stone_1_to_5": r[0][:5].tolist(), "round_100_stone_1_to_5": r[100][:5].tolist(),
            "slim_start_stone_1_to_5": a0[:5].tolist(), "corners_100_stone_1_to_5": k[:5].tolist(),
            "mean_round_0": float(r[0].mean()), "mean_round_25": float(r[25].mean()), "mean_round_50": float(r[50].mean()), "mean_round_75": float(r[75].mean()),
            "mean_round_100": float(r[100].mean()), "mean_slim_0": float(a0.mean()), "mean_slim_100": float(a1.mean()), "mean_wide_0": float(w0.mean()),
            "mean_thin_0": float(t0.mean()), "mean_wide_100": float(w1.mean()), "mean_thin_100": float(t1.mean()), "mean_area_100": float(area(v, k).mean()),
            "all_corners_100": int(k.sum())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
