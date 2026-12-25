"""共通：フォント・保存先・種の飛び方の共通の場（場の種3633）"""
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


# ---------------- 共通の場（場の種3633） ----------------
# 1m角のマスに1株だけ立つ、広さに限りのない架空の草地。真ん中の5株が毎年種を飛ばし、親は1年で枯れる。
# 種の落ちたマスに次の年の株が立つ。同じマスに何粒落ちても1株。株の場所だけを覚えるので、草地のふちはない。
FIELD_SEED = 3633
RUNS = 400                    # くり返しの回数（1回ごとに乱数を引き直す）
YEARS = 20
SEEDS = 3.0                   # 1株が1年に飛ばす、芽の出る種の数の平均（株ごとの数はでたらめで、0粒の株もある）
MEAN_M = 2.0                  # 飛ぶ距離の平均（m）。3つの飛び方で同じ
START = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))   # 始めの5株：真ん中のマスと、その上下左右
KERNELS = ("near", "wide", "far")                    # 近くにそろう／ばらつく／まれに遠くへ飛ぶ
JP = {"near": "近くにそろう", "wide": "ばらつく", "far": "まれに遠くへ飛ぶ"}
HALF = 1 << 20                # 場所を1つの整数にまとめるときの、真ん中の番号

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "near_run1_plants_year_1_to_5": [9, 18, 49, 100, 187],
    "near_run1_plants_year20": 4172,
    "near_run1_edge_year20": 46.5296,
    "near_gone_runs": 0,
    "near_all_plants_year20": 1656080,
    "near_mean_plants_year20": 4140.2,
    "near_mean_edge_year10": 24.7169,
    "near_mean_edge_year20": 46.639,
    "wide_run1_plants_year_1_to_5": [11, 18, 48, 104, 191],
    "wide_run1_plants_year20": 8044,
    "wide_run1_edge_year20": 77.3369,
    "wide_gone_runs": 0,
    "wide_all_plants_year20": 3113464,
    "wide_mean_plants_year20": 7783.66,
    "wide_mean_edge_year10": 37.5455,
    "wide_mean_edge_year20": 71.164,
    "far_run1_plants_year_1_to_5": [10, 18, 49, 109, 219],
    "far_run1_plants_year20": 17291,
    "far_run1_edge_year20": 186.0349,
    "far_gone_runs": 0,
    "far_all_plants_year20": 6483365,
    "far_mean_plants_year20": 16208.4125,
    "far_mean_edge_year10": 79.3996,
    "far_mean_edge_year20": 190.1236,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """回ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の回を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


def share_band(k, n):
    """n 回のうち k 回の割合（%）と幅。0回・全部の回でも幅が出る形"""
    p = k / n; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * max(c - h, 0.0), 100 * min(c + h, 1.0)


# ---- 飛ぶ距離 ----
def distance(kernel, u, mean=MEAN_M):
    """0〜1の乱数 u を、飛ぶ距離（m）にする。平均はどれも mean"""
    if kernel == "near":                              # x・y のずれが左右対称の山の形（2m あたりにそろう）
        return mean * np.sqrt(4 / np.pi) * np.sqrt(-np.log1p(-u))
    if kernel == "wide":                              # 近いほど多く、同じ割合で減っていく
        return -mean * np.log1p(-u)
    if kernel == "far":                               # r m より遠くへ飛ぶ割合が（1＋r÷6）の4乗分の1
        return 3 * mean * ((1 - u) ** -0.25 - 1)
    raise ValueError(kernel)


def beyond(kernel, r, mean=MEAN_M):
    """r m より遠くへ飛ぶ種の割合（式）"""
    r = np.asarray(r, float)
    return {"near": np.exp(-np.pi / 4 * (r / mean) ** 2), "wide": np.exp(-r / mean), "far": (1 + r / (3 * mean)) ** -4.0}[kernel]


# ---- 株の場所 ----
def pack(x, y):
    return (x + HALF) * (2 * HALF) + (y + HALF)


def unpack(key):
    return key // (2 * HALF) - HALF, key % (2 * HALF) - HALF


def reach(x, y):
    """真ん中からいちばん遠い株までの距離（m）。株がなければ 0"""
    return float(np.sqrt((x * x + y * y).max())) if len(x) else 0.0


def grow(run, kernel="near", seeds=SEEDS, years=YEARS, seed=FIELD_SEED, start=START, equal=False, stay=False,
         dist=None, angle=None, land=None, remove=None, watch=None):
    """1回分を進める。乱数は [種, 回の番号] から、1年ごとに 種の数→距離→向き の順に引く。
    seeds は数か、年（1から）を渡すと数を返すもの。equal なら株ごとの種の数がみな同じ（整数だけ）。stay なら親が枯れずに残る。
    dist(u, rng) は距離、angle(u) は向き（度でなくラジアン）を決め直すとき。
    land(x, y) は育つマスなら True。remove(year, x, y) は残す株なら True。watch(year, x, y) は毎年の終わりに呼ぶ。
    返り値：n（年ごとの株の数）、edge（年ごとの端）、x・y（終わりの株の場所）"""
    rng = np.random.default_rng([seed, run]); s = np.array(sorted(start), np.int64); x, y = s[:, 0], s[:, 1]
    n = np.zeros(years + 1, np.int64); edge = np.zeros(years + 1); n[0] = len(x); edge[0] = reach(x, y)
    for t in range(1, years + 1):
        c = seeds(t) if callable(seeds) else seeds
        k = np.full(len(x), int(c)) if equal else rng.poisson(c, len(x)); m = int(k.sum())
        if m == 0 and not stay:
            x = y = np.zeros(0, np.int64); break
        u = rng.random(m); r = distance(kernel, u) if dist is None else dist(u, rng); w = rng.random(m)
        a = 2 * np.pi * w if angle is None else angle(w)
        px = np.repeat(x, k) + np.floor(r * np.cos(a) + 0.5).astype(np.int64); py = np.repeat(y, k) + np.floor(r * np.sin(a) + 0.5).astype(np.int64)
        if stay:
            px, py = np.concatenate([x, px]), np.concatenate([y, py])
        x, y = unpack(np.unique(pack(px, py)))
        if land is not None:
            ok = land(x, y); x, y = x[ok], y[ok]
        if remove is not None and len(x):
            ok = remove(t, x, y); x, y = x[ok], y[ok]
        if watch is not None:
            watch(t, x, y)
        n[t] = len(x); edge[t] = reach(x, y)
        if not len(x):
            break
    return n, edge, x, y


def grow_all(runs=RUNS, **kw):
    """runs 回分の、年ごとの株の数［回×年］と端［回×年］"""
    out = [grow(i, **kw)[:2] for i in range(runs)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def edge_mean(edge):
    """端の平均と幅。株が1つもなくなった回は入れない（入れなかった回の数は別に書く）"""
    e = np.asarray(edge, float); return mean_band(e[e > 0])


def circle_radius(n):
    """株の数を、1株1平方メートルのすき間のない円に直した半径（m）"""
    return np.sqrt(np.asarray(n, float) / np.pi)


def far_speed(kernel, seeds=SEEDS, mean=MEAN_M):
    """式：混み合いを無視したときに、ずっと先の年に端が1年に進む距離（m）。まれに遠くへ飛ぶ形では決まった値がない（None）"""
    if kernel == "far":
        return None
    if kernel == "near":
        return float(mean * np.sqrt(2 / np.pi) * np.sqrt(2 * np.log(seeds)))
    s = np.linspace(1e-4, 1 / mean - 1e-6, 200001)
    return float(((np.log(seeds) - 0.5 * np.log1p(-(s * mean) ** 2)) / s).min())


def field_check():
    """共通の場の確かめの値（丸める前）"""
    out = {}
    for k in KERNELS:
        n, e = grow_all(kernel=k)
        out[f"{k}_run1_plants_year_1_to_5"] = n[0, 1:6].tolist(); out[f"{k}_run1_plants_year20"] = int(n[0, -1]); out[f"{k}_run1_edge_year20"] = float(e[0, -1])
        out[f"{k}_gone_runs"] = int((n[:, -1] == 0).sum()); out[f"{k}_all_plants_year20"] = int(n[:, -1].sum())
        out[f"{k}_mean_plants_year20"] = float(n[:, -1].mean()); out[f"{k}_mean_edge_year10"] = float(e[:, 10].mean()); out[f"{k}_mean_edge_year20"] = float(e[:, -1].mean())
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
