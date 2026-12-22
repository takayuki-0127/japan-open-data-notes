"""共通：フォント・保存先・試し掘りの間隔の共通の場（場の種3057）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3c"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3057） ----------------
# 架空の四角い土地に、物の埋まった円い場所を20か所置く。等しい間隔で小さな穴を掘り、穴の真ん中が場所の中なら「当たった」、
# 当たった穴のどれかから物が出たら「見つかった」と数える。土地の端を越えた分は反対側から入れる。場所どうしは重なってもよく、1か所ずつ別に数える。
FIELD_SEED = 3057
RUNS = 5000                              # くり返し（場所を置く所から毎回やり直す）
LAND = 360.0                             # 土地の1辺（m）
SITES = 20                               # 場所の数
DIAMS = (10.0, 20.0, 30.0, 40.0)         # 場所の径（m）。5か所ずつ、この順に並ぶ
STEPS = (30.0, 20.0, 10.0)               # 穴の間隔（m）
OUT = 0.5                                # 当たった穴1つから物が出る割合
MAX_HIT = 32                             # 1か所に当たる穴の数の上限（乱数の用意の数）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_site1_xy": [346.6171, 98.8696],
    "run1_site2_xy": [235.6954, 320.6591],
    "run1_site1_u3": [0.8723, 0.3382, 0.9171],
    "mean_xy": [179.9075, 179.9792],
    "mean_u": 0.4999,
    "s30_holes": 144,
    "s30_mean_hits": 0.6566,
    "s30_hit_pct_by_diam": [8.7, 34.996, 78.728, 99.36],
    "s30_found_pct_by_diam": [4.18, 17.632, 39.872, 60.176],
    "s30_found_sites": 6.093,
    "run1_s20_hits": [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 2, 2, 1, 2, 2, 3, 3, 3, 4, 4],
    "run1_s20_found": [0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0],
    "s20_holes": 324,
    "s20_mean_hits": 1.4737,
    "s20_hit_pct_by_diam": [19.22, 78.808, 100.0, 100.0],
    "s20_found_pct_by_diam": [9.572, 38.888, 68.824, 87.308],
    "s20_found_sites": 10.2296,
    "s10_holes": 1296,
    "s10_mean_hits": 5.8915,
    "s10_hit_pct_by_diam": [78.468, 100.0, 100.0, 100.0],
    "s10_found_pct_by_diam": [39.556, 87.168, 99.108, 99.98],
    "s10_found_sites": 16.2906,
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


def boot_band(fn, *cols, reps=2000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を束にした引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, runs=RUNS, sites=SITES):
    """xy 場所の真ん中（m）［回×場所×2］、d 場所の径（m）［場所］、u 当たった穴の何番目かごとの0〜1の値［回×場所×32］"""
    xy = np.random.default_rng([seed, 0]).random((runs, sites, 2)) * LAND
    u = np.random.default_rng([seed, 1]).random((runs, sites, MAX_HIT))
    return {"xy": xy, "d": np.repeat(DIAMS, sites // len(DIAMS)), "u": u}


def holes_near(xy, step, reach, shift=(0.5, 0.5), row=None, stagger=False):
    """等しい間隔の穴のうち、場所の真ん中の近くにあるものを並べる。
    step 横の間隔、row 縦の間隔（書かなければ step と同じ）、reach 真ん中から見る広さ（m）、shift 並びの始まり（間隔の何倍か）、stagger 1列ごとに横へ半分ずらす
    返す値：dx, dy（場所の真ん中から見た穴の位置、m）、i, j（穴の横・縦の番号）。形は［…×近くの穴］"""
    row = row or step; shift = np.asarray(shift, float)
    a = int(np.ceil(reach / step + 0.5)); b = int(np.ceil(reach / row + 0.5))
    ky, kx = [k.ravel() for k in np.meshgrid(np.arange(-b, b + 1), np.arange(-a, a + 1), indexing="ij")]
    fy = xy[..., 1] / row - shift[..., 1]; j = np.floor(fy + 0.5).astype(int)[..., None] + ky
    fx = (xy[..., 0] / step - shift[..., 0])[..., None] - (0.5 * (j % 2) if stagger else 0.0)
    i = np.floor(fx + 0.5).astype(int) + kx
    return (i - fx) * step, (j - fy[..., None]) * row, i, j


def hit_count(xy, d, step, **kw):
    """1か所ごとに、当たった穴の数［回×場所］。d は径（m。1つの値か、場所ごとの値）"""
    d = np.broadcast_to(np.asarray(d, float), xy.shape[:-1])
    dx, dy, _, _ = holes_near(xy, step, d.max() / 2, **kw)
    return (dx ** 2 + dy ** 2 < (d[..., None] / 2) ** 2).sum(-1)


def hit_count_free(xy, d, holes):
    """回ごとに別の場所へ掘った穴 holes［回×穴×2］で、当たった穴の数［回×場所］"""
    d = np.broadcast_to(np.asarray(d, float), xy.shape[:-1]); n = np.empty(xy.shape[:-1], int)
    for a in range(0, len(xy), 250):
        s = slice(a, a + 250); g = np.abs(xy[s, :, None, :] - holes[s, None, :, :]); g = np.minimum(g, LAND - g)
        n[s] = ((g ** 2).sum(-1) < (d[s][..., None] / 2) ** 2).sum(-1)
    return n


def found_by_count(n, u, p=OUT):
    """当たった穴の数 n の場所で、どれかの穴から物が出たか（k番目の穴の値 u が p より小さければ出る）"""
    m = np.minimum.accumulate(u, axis=-1)
    return (n > 0) & (np.take_along_axis(m, np.maximum(n - 1, 0)[..., None], -1)[..., 0] < p)


def found_by_hole(hit, u, p):
    """穴ごとに物の出る割合 p［…×近くの穴］が違うとき、穴ごとに物が出たか"""
    k = np.maximum(np.cumsum(hit, -1) - 1, 0)
    return hit & (np.take_along_axis(u, k, -1) < p)


def area_share(d, step, p=1.0, cells=1000, **kw):
    """比べる式：並びの1ます分を細かく区切り、場所の真ん中がそこに来たときの見つかる割合 1−(1−p)^当たる数 を平均する"""
    row = kw.get("row") or step; g = (np.arange(cells) + 0.5) / cells; t = 0.0
    for part in np.array_split(g, 10):
        x, y = np.meshgrid(g * step, part * row * (2 if kw.get("stagger") else 1))
        t += (1 - (1 - p) ** hit_count(np.stack([x, y], -1), d, step, **kw)).sum()
    return float(t / cells ** 2)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); g = {}
    g["run1_site1_xy"] = [float(x) for x in F["xy"][0, 0]]; g["run1_site2_xy"] = [float(x) for x in F["xy"][0, 1]]
    g["run1_site1_u3"] = [float(x) for x in F["u"][0, 0, :3]]
    g["mean_xy"] = [float(x) for x in F["xy"].mean((0, 1))]; g["mean_u"] = float(F["u"].mean())
    for s in STEPS:
        n = hit_count(F["xy"], F["d"], s); f = found_by_count(n, F["u"]); t = "s%d_" % s
        if s == 20:
            g["run1_s20_hits"] = [int(x) for x in n[0]]; g["run1_s20_found"] = [int(x) for x in f[0]]
        g[t + "holes"] = int(round((LAND / s) ** 2)); g[t + "mean_hits"] = float(n.mean())
        g[t + "hit_pct_by_diam"] = [float(100 * (n[:, F["d"] == d] > 0).mean()) for d in DIAMS]
        g[t + "found_pct_by_diam"] = [float(100 * f[:, F["d"] == d].mean()) for d in DIAMS]
        g[t + "found_sites"] = float(f.sum(1).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
