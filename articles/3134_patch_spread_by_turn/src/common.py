"""共通：フォント・保存先・網点の重なりの共通の場（場の種3129）"""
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


# ---------------- 共通の場（場の種3129） ----------------
# 600×600画素の架空の版に、12画素の間隔で丸い点を置く。画素の真ん中が点の円の中（ふちも入れる）にあれば、塗られた画素と数える。
# 1枚目の版は画素の並びから10度傾け、2枚目・3枚目の角度は1枚目との差で決める。版の回す中心は画像の真ん中。
FIELD_SEED = 3129
SIZE = 600                               # 画像の1辺（画素）
GAP = 12.0                               # 点の間隔（画素）
BASE = 10.0                              # 1枚目の版の傾き（度）
DENSITY = 40.0                           # 主な濃さ（%）
RUNS = 100                               # 版の置き方の組
SHIFT_RUNS = 20                          # ずれを144通り試すときに使う、初めの組の数
STEPS = 12                               # ずれの刻み（1間隔を12に分ける。縦横で144通り）
DOTS = 2500                              # でたらめに置く点の数（600×600÷12÷12）
DOTS_MAX = 4000                          # でたらめな点を引いておく数（2,500個はその頭）
CELLS = 84                               # 点ごとの半径のばらつきを引いておく升の1辺
GAIN_RUNS = 1000                         # 太りのばらつきを引く版の数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "radius": [2.1409, 4.2819, 5.6644],
    "run1_phase": [0.5608, 0.3448, 0.3177, 0.6088, 0.8062, 0.5033],
    "run1_dots3": [281.0099, 437.7227, 200.5926, 301.527, 342.2114, 162.2278],
    "run1_uneven3": [-0.3322, 0.7006, -0.0605],
    "gain3": [1.1978, 1.1551, 1.107],
    "gain_mean": 1.0068,
    "run1_painted_pixels": 144024,
    "one_painted": 40.0009,
    "one_spread24": 0.9567,
    "one_spread60": 0.1653,
    "turn0_run1": 64.4864,
    "turn0_painted": 64.4164,
    "turn0_spread24": 0.9647,
    "turn5_run1": 63.9853,
    "turn5_painted": 64.0026,
    "turn5_spread24": 7.4688,
    "turn15_run1": 63.9978,
    "turn15_painted": 64.0015,
    "turn15_spread24": 4.9075,
    "turn30_run1": 64.0097,
    "turn30_painted": 63.999,
    "turn30_spread24": 1.5148,
    "random_painted": 32.9679,
    "random_spread60": 5.363,
    "uneven_painted": 40.395,
    "uneven_spread60": 1.5033,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=2000):
    """組ごとの値の列 cols の平均から fn で出す値と、組を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 式：点の半径と濃さ（画素に分けない円の面積） ----
def density_of(r, gap=GAP):
    """半径 r の点を間隔 gap で並べた版の濃さ（%）。隣とつながる前は円の面積、つながった後は重なりを引く、すき間がなくなれば100"""
    r = np.asarray(r, float); h = gap / 2; q = np.clip(h / np.maximum(r, 1e-12), 0, 1)
    a = np.pi * r ** 2 - np.where(r > h, 4 * (r ** 2 * np.arccos(q) - h * np.sqrt(np.maximum(r ** 2 - h ** 2, 0))), 0)
    return np.where(r >= gap / np.sqrt(2), 100.0, 100 * a / gap ** 2)


def radius_for(density=DENSITY, gap=GAP):
    """濃さ（%）になる半径（画素）。density_of を2つに分けながら逆に解く"""
    lo, hi = 0.0, gap / np.sqrt(2)
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if density_of(m, gap) < density else (lo, m)
    return (lo + hi) / 2


def overlap_at(shift, r, gap=GAP):
    """角度も間隔も同じ2枚が shift（間隔を1とした縦横のずれ）だけずれたときの、2色が重なる面積（%）。半径は間隔の半分まで"""
    s = np.asarray(shift, float); tot = 0.0
    for i in (-1, 0, 1, 2):
        for j in (-1, 0, 1, 2):
            t = np.hypot(s[..., 0] - i, s[..., 1] - j) * gap; c = np.clip(t / (2 * r), 0, 1)
            tot = tot + 2 * r ** 2 * np.arccos(c) - t / 2 * np.sqrt(np.maximum(4 * r ** 2 - t ** 2, 0)) * (t < 2 * r)
    return 100 * tot / gap ** 2


def stripe_gap(turn, gap=GAP):
    """間隔が同じ2枚の角度の差 turn（度）でできる、大きな縞の間隔（画素）"""
    return gap / (2 * np.sin(np.deg2rad(turn) / 2))


# ---- 版を塗る（どれも［縦×横］の、塗られた画素かどうか） ----
def _grid(turn, phase, gap, size):
    p = (np.arange(size) + .5 - size / 2).astype(np.float32); t = np.deg2rad(BASE + turn)
    c, s = np.float32(np.cos(t) / gap), np.float32(np.sin(t) / gap)
    return (p * c)[None] + (p * s)[:, None] - np.float32(phase[0]), (p * -s)[None] + (p * c)[:, None] - np.float32(phase[1])


def plate(turn=0.0, phase=(0, 0), r=None, gap=GAP, size=SIZE):
    """等しい間隔の版。turn＝1枚目との角度の差（度）、phase＝版のずれ（間隔を1とした版の向きの縦横）"""
    r = radius_for() if r is None else r; u, v = _grid(turn, phase, gap, size)
    u -= np.rint(u); v -= np.rint(v); u *= u; v *= v; u += v
    return u <= np.float32((r / gap) ** 2)


def plate_uneven(z, share=0.1, turn=0.0, phase=(0, 0), r=None, gap=GAP, size=SIZE):
    """点の半径が1つずつ r×（1＋share×z）になる版。z は［CELLS×CELLS］"""
    r = radius_for() if r is None else r; u, v = _grid(turn, phase, gap, size); m = np.zeros(u.shape, bool)
    i0, j0 = np.rint(u).astype(np.int32), np.rint(v).astype(np.int32); R = (np.maximum(r * (1 + share * z), 0) / gap).astype(np.float32) ** 2
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            m |= (u - i0 - i) ** 2 + (v - j0 - j) ** 2 <= R[(i0 + i) % CELLS, (j0 + j) % CELLS]
    return m


def plate_random(xy, r=None, size=SIZE):
    """点の真ん中の場所 xy［点×2］（画素）に半径 r の点を置く版。端からはみ出た分は反対の端に出す"""
    r = radius_for() if r is None else r; k = int(np.ceil(r)) + 1; w = np.arange(-k, k + 1)
    c = np.floor(xy).astype(np.int64); X, Y = c[:, 0, None] + w, c[:, 1, None] + w; m = np.zeros((size, size), bool)
    hit = (X[:, None, :] + .5 - xy[:, 0, None, None]) ** 2 + (Y[:, :, None] + .5 - xy[:, 1, None, None]) ** 2 <= r * r
    m[np.broadcast_to((Y % size)[:, :, None], hit.shape)[hit], np.broadcast_to((X % size)[:, None, :], hit.shape)[hit]] = True
    return m


# ---- 数える ----
def painted(m):
    """塗られた面積（%）"""
    return 100.0 * float(np.count_nonzero(m)) / m.size


def tiles(m, side):
    """side 画素四方ごとの濃さ（%）［縦×横］。割り切れない端の分は使わない"""
    n = m.shape[0] // side; k = n * side
    return 100.0 * m[:k, :k].reshape(n, side, n, side).sum((1, 3)) / side ** 2


def spread(m, side):
    """side 画素四方ごとの濃さの標準偏差（ポイント）"""
    return float(tiles(m, side).std())


# ---- 乱数 ----
def make_phase(seed=FIELD_SEED, runs=RUNS):
    """版のずれ［組×3枚×縦横］（間隔を1とした0〜1）"""
    return np.random.default_rng([seed, 0]).random((runs, 3, 2))


def make_dots(seed=FIELD_SEED, runs=RUNS):
    """でたらめな点の真ん中の場所［組×4,000個×横縦］（画素）。2,500個は初めの2,500個を使う"""
    return SIZE * np.random.default_rng([seed, 1]).random((runs, DOTS_MAX, 2))


def make_uneven(seed=FIELD_SEED, runs=RUNS):
    """点ごとの半径のばらつきのもと［組×84×84］（平均0・標準偏差1の左右対称の山の形）"""
    return np.random.default_rng([seed, 2]).standard_normal((runs, CELLS, CELLS))


def make_gain(seed=FIELD_SEED, runs=GAIN_RUNS):
    """版ごとの太り［版×2枚］（画素。0.5〜1.5のどこも同じ割合）"""
    return 0.5 + np.random.default_rng([seed, 3]).random((runs, 2))


def shifts():
    """ずれの144通り［144×縦横］（0〜11/12）"""
    a = np.arange(STEPS) / STEPS
    return np.stack(np.meshgrid(a, a, indexing="ij"), -1).reshape(-1, 2)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    P, D, Z, G = make_phase(), make_dots(), make_uneven(), make_gain()
    g = {"radius": [float(radius_for(c)) for c in (10, 40, 70)], "run1_phase": P[0].ravel().tolist(), "run1_dots3": D[0, :3].ravel().tolist(),
         "run1_uneven3": Z[0, 0, :3].tolist(), "gain3": G[:3, 0].tolist(), "gain_mean": float(G[:, 0].mean())}
    one, two, rnd, un = [], {t: [] for t in (0, 5, 15, 30)}, [], []
    for p, d, z in zip(P, D, Z):
        a = plate(0, p[0]); one.append((painted(a), spread(a, 24), spread(a, 60)))
        for t in two:
            b = a | plate(t, p[1]); two[t].append((painted(b), spread(b, 24)))
        b = plate_random(d[:DOTS]); rnd.append((painted(b), spread(b, 60)))
        b = plate_uneven(z, phase=p[0]); un.append((painted(b), spread(b, 60)))
    g["run1_painted_pixels"] = int(round(one[0][0] * SIZE * SIZE / 100))
    g["one_painted"], g["one_spread24"], g["one_spread60"] = np.mean(one, 0).tolist()
    for t in two:
        g["turn%d_run1" % t] = two[t][0][0]
        g["turn%d_painted" % t], g["turn%d_spread24" % t] = np.mean(two[t], 0).tolist()
    g["random_painted"], g["random_spread60"] = np.mean(rnd, 0).tolist()
    g["uneven_painted"], g["uneven_spread60"] = np.mean(un, 0).tolist()
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
