"""共通：フォント・保存先・点の重なりの共通の場（場の種3177）"""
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
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3177） ----------------
# 500×500画素の架空の図に、丸い点を1つずつ順に打つ。あとから打った点が、前の点を隠す。
# 画素の真ん中が点の円の中（ふちも入れる）にあれば、その画素を塗る。図の端からはみ出た分は反対の端に出す。
FIELD_SEED = 3177
FIGS = 200                               # 図の枚数
SIZE = 500                               # 図の1辺（画素）
NMAX = 20000                             # 1枚に引いておく点の数（少ない点の図は、その頭）
EVEN_MAX = 10000                         # でたらめに散らばる点で引いておく数
RADIUS = 3                               # 主な点の半径（画素）
HILL = 60                                # 1つの山の広がり（縦・横それぞれの標準偏差、画素）
TWO = 40                                 # 2つの山の、それぞれの広がり（画素）
CENTERS = ((150, 250), (350, 250))       # 2つの山の中心（横・縦）
CELL = 10                                # 場所を丸める目の幅（画素）
INK_SHARE = 0.1                          # 重ね塗りの1回の濃さ

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "hill_first3_xy": [239.3997, 232.8833, 297.5911, 212.8531, 300.9087, 227.81],
    "even_first3_xy": [469.0452, 232.3198, 429.0674, 361.2348, 199.4087, 337.0521],
    "shake_first2": [-0.2299, 0.9099, -0.1669, -0.8469],
    "order_first3": [0.6946, 0.7628, 0.2578],
    "fig1_hill5000_area": 55179,
    "fig1_hill5000_seen": 3684,
    "fig1_hill5000_own": 141359,
    "hill1000_seen_pct": 98.492,
    "hill1000_area": 21404.65,
    "hill5000_seen_pct": 73.5155,
    "hill5000_area": 54535.905,
    "hill20000_seen_pct": 33.6541,
    "hill20000_area": 85900.77,
    "even5000_area": 107997.96,
    "two_left_area": 38983.9,
    "two_right_area": 16392.42,
    "fig1_join": 4800,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """図ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。図1枚を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


# ---- 点の場所を作る ----
def make_hill(seed=FIELD_SEED, figs=FIGS):
    """平均0・標準偏差1の左右対称の山の形の値［図×20,000点×横縦］。山の点の場所のもと"""
    return np.random.default_rng([seed, 0]).standard_normal((figs, NMAX, 2))


def make_even(seed=FIELD_SEED, figs=FIGS):
    """図のどこも同じ割合で散らばる点の場所［図×10,000点×横縦］"""
    return np.random.default_rng([seed, 1]).random((figs, EVEN_MAX, 2)) * SIZE


def make_shake(seed=FIELD_SEED, figs=FIGS):
    """ずらす向きと大きさのもと。−1〜1のどこも同じ割合［図×20,000点×横縦］"""
    return np.random.default_rng([seed, 2]).random((figs, NMAX, 2)) * 2 - 1


def make_order(seed=FIELD_SEED, figs=FIGS):
    """でたらめな順を決めるもと。0〜1の値の小さい順に打つ［図×20,000点］"""
    return np.random.default_rng([seed, 3]).random((figs, NMAX))


def one_hill(z, n, spread=HILL, center=(SIZE / 2, SIZE / 2)):
    """1枚分の1つの山：初めの n 点の場所"""
    return np.asarray(center, float) + spread * z[:n]


def two_hills(z, na, nb, spread=TWO, centers=CENTERS):
    """1枚分の2つの山：初めの na 点が左の山、続く nb 点が右の山（打つ順もこのまま）"""
    return np.concatenate([one_hill(z, na, spread, centers[0]), one_hill(z[na:], nb, spread, centers[1])])


def two_by_turns(z, n, spread=TWO, centers=CENTERS):
    """1枚分の2つの山：左・右・左・右…の順に1点ずつ、合わせて n 点"""
    return np.asarray(centers, float)[np.arange(n) % 2] + spread * z[:n]


def snap(xy, cell=CELL):
    """場所を、幅 cell 画素の目のいちばん近い所に丸める"""
    return np.floor(xy / cell + 0.5) * cell


# ---- 点を打つ ----
def cover(xy, r=RADIUS, fine=1, size=SIZE):
    """点ごとに塗る画素。返すのは、点の番号と画素の番号の列（打つ順に並ぶ）。fine=2 なら画素を縦横2倍に細かくする"""
    xy = np.asarray(xy, float) * fine; r = r * fine; m = size * fine
    k = np.arange(int(np.ceil(2 * r)) + 1); base = np.floor(xy - r).astype(np.int64)
    dx, dy = ((base[:, a, None] + k + 0.5 - xy[:, a, None]) ** 2 for a in (0, 1))
    f = np.flatnonzero((dy[:, :, None] + dx[:, None, :] <= r * r).ravel())
    col = (base[:, 0, None] + k) % m; row = (base[:, 1, None] + k) % m * m
    return f // len(k) ** 2, (row[:, :, None] + col[:, None, :]).ravel()[f]


def paint(xy, r=RADIUS, fine=1, size=SIZE):
    """点を順に打つ。owner＝画素ごとの、いちばん上の点の番号（塗られていなければ−1）、
    own＝点ごとの自分の画素の数、seen＝そのうち隠れずに見える画素の数、area＝塗られた画素の数"""
    p, q = cover(xy, r, fine, size); owner = np.full((size * fine) ** 2, -1, np.int32)
    owner[q] = p                         # 同じ画素に何度も塗ると、最後の点が残る
    top = owner[owner >= 0]
    return {"owner": owner, "own": np.bincount(p, minlength=len(xy)), "seen": np.bincount(top, minlength=len(xy)), "area": len(top)}


def depth_at(xy, r=RADIUS, size=SIZE):
    """点ごとに、その点の真ん中がある画素に重なっている点の数（自分も入れる）"""
    q = cover(xy, r, 1, size)[1]; c = np.floor(xy).astype(np.int64) % size
    return np.bincount(q, minlength=size * size)[c[:, 1] * size + c[:, 0]]


def cells(xy, cell, start=0.0, size=SIZE):
    """幅 cell 画素のマスごとの点の数。start はマスの始まりのずれ（画素）"""
    k = int(np.ceil(size / cell)); c = np.floor(((xy - start) % size) / cell).astype(np.int64)
    return np.bincount(c[:, 1] * k + c[:, 0], minlength=k * k).reshape(k, k)


# ---- つながった塊 ----
def blobs(m):
    """塗られた所 m［縦×横、真偽］を、上下左右でつながる塊に分ける。横に続く画素の列ごとの、行・始まり・終わり・塊の番号"""
    d = np.diff(np.pad(m, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    row, a = np.nonzero(d == 1); e = np.nonzero(d == -1)[1]
    run = np.cumsum((d[:, :-1] == 1).ravel()).reshape(m.shape) - 1
    t = m[:-1] & m[1:]; t[:, 1:] &= ~t[:, :-1]   # 上下に続く所は、重なりの始まりの1画素だけを見る
    u, v = run[:-1][t], run[1:][t]; g = np.arange(len(row))
    while True:                          # つながる列どうしを、いちばん小さい番号にそろえる
        x, y = g[u], g[v]; k = x != y
        if not k.any():
            return row, a, e, g
        u, v, x, y = u[k], v[k], x[k], y[k]; np.minimum.at(g, np.maximum(x, y), np.minimum(x, y))
        while (g[g] != g).any():
            g = g[g]


def joined(m):
    """図の左半分でいちばん大きい塊と、右半分でいちばん大きい塊が、同じ塊か。m は塗られた所［縦×横、真偽］"""
    _, a, e, g = blobs(m); h = m.shape[1] // 2
    left = np.bincount(g, np.minimum(e, h) - np.minimum(a, h)); right = np.bincount(g, np.maximum(e, h) - np.maximum(a, h))
    return bool(left.argmax() == right.argmax())


def first_paint(xy, r=RADIUS, size=SIZE):
    """画素ごとの、初めて塗られるのが何番目の点か［縦×横］（塗られなければ、点の数）"""
    p, q = cover(xy, r, 1, size); f = np.full(size * size, len(xy), np.int64); f[q[::-1]] = p[::-1]
    return f.reshape(size, size)


def join_count(z, r=RADIUS, step=50, top=NMAX, spread=TWO, centers=CENTERS):
    """左右に1点ずつ打っていくとき、2つの山がつながって見え始める点の数（合わせた数、step 点刻みで、間を半分ずつに狭めて探す）"""
    f = first_paint(two_by_turns(z, top, spread, centers), r); lo, hi = 0, top // step
    if not joined(f < top):
        return np.inf
    while hi - lo > 1:
        k = (lo + hi) // 2; lo, hi = (lo, k) if joined(f < k * step) else (k, hi)
    return hi * step


# ---- 式 ----
def even_area(n, r=RADIUS, size=SIZE):
    """でたらめに散らばる n 点で塗られる面積の、点の面積の合計に対する割合"""
    a = np.pi * r * r / size ** 2; return float((1 - (1 - a) ** n) / (n * a))


def hill_area(n, r=RADIUS, spread=HILL):
    """1つの山の n 点で塗られる面積の見込み（画素）。山が点よりずっと広く、図の端が遠いとき"""
    u = n * r * r / (2 * spread ** 2); t = (np.arange(200000) + 0.5) / 200000 * u
    return float(2 * np.pi * spread ** 2 * (-np.expm1(-t) / t).sum() * u / 200000)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z, e, s, o = make_hill(), make_even(), make_shake(), make_order()
    g = {"hill_first3_xy": one_hill(z[0], 3).ravel().tolist(), "even_first3_xy": e[0, :3].ravel().tolist(),
         "shake_first2": s[0, :2].ravel().tolist(), "order_first3": o[0, :3].tolist()}
    t = paint(one_hill(z[0], 5000))
    g.update(fig1_hill5000_area=int(t["area"]), fig1_hill5000_seen=int((t["seen"] > 0).sum()), fig1_hill5000_own=int(t["own"].sum()))
    for n in (1000, 5000, 20000):
        T = [((t["seen"] > 0).mean(), t["area"]) for t in (paint(one_hill(q, n)) for q in z)]
        v, a = np.mean(T, 0); g["hill%d_seen_pct" % n] = float(100 * v); g["hill%d_area" % n] = float(a)
    g["even5000_area"] = float(np.mean([paint(q[:5000])["area"] for q in e]))
    a = [(t[:10000].sum(), t[10000:].sum()) for t in (paint(two_hills(q, 10000, 1000))["seen"] for q in z)]
    g["two_left_area"], g["two_right_area"] = (float(x) for x in np.mean(a, 0))
    g["fig1_join"] = int(join_count(z[0])); return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
