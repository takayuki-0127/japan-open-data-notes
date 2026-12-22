"""共通：フォント・保存先・かけらの数の共通の場（場の種2985）"""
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


# ---------------- 共通の場（場の種2985） ----------------
# 架空の器200個を割り、1片ごとに残る・残らないを決める。残ったかけらから器の数を見込み、置いた200個と比べる。
# 1個の器のかけらは一列の番号を持つ：0番が底、1番から「ふち」、残りが胴。底は1個に1片だけ。
FIELD_SEED = 2985
RUNS = 2000                              # くり返し（器を割る所から毎回やり直す）
KINDS = ("小", "中", "大")
COUNTS = (100, 60, 40)                   # 大きさごとの器の数（5:3:2）
N_LO, N_HI = (3, 5, 9), (6, 10, 15)      # 1個が割れる片の数（どの数も同じ割合）
SURFACE = (1.0, 2.0, 4.0)                # 器1個の表の広さ（小を1とする）
RIM_SHARE = 0.6                          # 底のほかの片のうち、ふちの付く片の割合（少なくとも2片）
SHAPE = 3.0                              # 片の広さのばらつき（大きいほどそろう）
KEEPS = (0.1, 0.3, 0.6)                  # 残る割合
LAND = 40.0                              # 土地の1辺（m）
SPREADS = (1.0, 3.0, 9.0)                # かけらの散らばる広さ（器の置き場所からのずれの標準偏差、m）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first5_n_small": [3, 6, 3, 5, 6],
    "run1_first3_n_large": [14, 13, 11],
    "run1_vessel1_area": [0.1821, 0.4174, 0.4005],
    "run1_vessel1_rim": [0.0, 0.5103, 0.4897],
    "run1_vessel1_u": [0.9668, 0.2755, 0.2785],
    "run1_pieces_all": 1375,
    "mean_n": 6.9033,
    "mean_n_by_kind": [4.5045, 7.5005, 12.0041],
    "mean_rim_pieces": 3.5914,
    "p10_pieces": 137.9625,
    "p10_linked": 98.055,
    "p10_base": 19.901,
    "p10_rim": 20.0125,
    "run1_p30": [447, 177, 62],
    "run1_p30_rim": 67.0486,
    "p30_pieces": 414.3725,
    "p30_linked": 172.544,
    "p30_base": 59.84,
    "p30_rim": 60.02,
    "p60_pieces": 828.513,
    "p60_linked": 197.2585,
    "p60_base": 120.01,
    "p60_rim": 120.0304,
    "run1_vessel1_piece1_xy": [22.5461, 32.0797],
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
def make_field(seed=FIELD_SEED, runs=RUNS, counts=COUNTS, n_lo=N_LO, n_hi=N_HI, surface=SURFACE,
               split=1, rim_share=RIM_SHARE, shape=SHAPE, base="usual"):
    """場を作る。split は片の数を何倍に細かくするか。base は底の片の広さ（usual ほかの片と同じ決め方、max その器でいちばん広い片、min いちばん狭い片）
    kind 器の大きさ（0〜2）［器］、n 片の数［回×器］、area 片の広さ、rim ふちの長さ（1周＝1）、
    u 残るかどうかの0〜1の値［回×器×片］。ない片は area・rim が0、u が2（どの残る割合でも残らない）"""
    kind = np.repeat(np.arange(len(counts)), counts); lo, hi = np.array(n_lo)[kind], np.array(n_hi)[kind]
    v = np.random.default_rng([seed, 0]).random((runs, len(kind)))
    n = (lo + np.floor(v * (hi - lo + 1)).astype(np.int64)) * split
    m = int(max(n_hi)) * split; i = np.arange(m)
    w = np.random.default_rng([seed, 1]).standard_gamma(shape, (runs, len(kind), m))
    u = np.random.default_rng([seed, 2]).random((runs, len(kind), m))
    real = i < n[:, :, None]; w = np.where(real, w, 0.0); u = np.where(real, u, 2.0)
    if base != "usual":
        j = (w.argmax(2) if base == "max" else np.where(real, w, np.inf).argmin(2))[:, :, None]
        a = np.take_along_axis(w, j, 2); b = w[:, :, :1].copy()
        np.put_along_axis(w, j, b, 2); w[:, :, :1] = a
    k = np.maximum(2, np.floor(rim_share * (n - 1) + 0.5 + 1e-9).astype(np.int64))      # ふちの片の数
    rim = np.where((i >= 1) & (i <= k[:, :, None]), w, 0.0); rim /= rim.sum(2, keepdims=True)
    area = w / w.sum(2, keepdims=True) * np.array(surface)[kind][:, None]
    return {"kind": kind, "n": n, "area": area, "rim": rim, "u": u}


def make_places(F, spread, seed=FIELD_SEED):
    """片の見つかる場所（m）x, y。器の置き場所は土地に均しく、片は左右対称の山の形で散る。土地の端を越えた片は反対側から入れる"""
    s = F["u"].shape
    c = np.random.default_rng([seed, 3]).random((s[0], s[1], 2)) * LAND
    g = np.random.default_rng([seed, 4])
    return tuple(((c[:, :, a, None] + spread * g.standard_normal(s)) % LAND).astype(np.float32) for a in (0, 1))


# ---- 残し方 ----
def keep_even(F, p):
    """どの片も同じ割合 p で残る"""
    return F["u"] < p


def size_scale(F, p, power):
    """残る割合＝min(1, c×広さ^power) が全部の片の平均で p になる c"""
    a = F["area"][F["area"] > 0] ** power; lo, hi = 0.0, 1.0
    while np.minimum(1, hi * a).mean() < p:
        hi *= 2
    for _ in range(50):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.minimum(1, c * a).mean() < p else (lo, c)
    return (lo + hi) / 2


def keep_by_size(F, p=0.3, power=0.5):
    """狭い片ほど残りにくい（平均は p）"""
    return F["u"] < np.minimum(1, size_scale(F, p, power) * F["area"] ** power)


# ---- 数え方（どれも回ごとの値） ----
def count_pieces(k):
    """残ったかけらの数"""
    return k.sum((1, 2))


def count_linked(k):
    """同じ器のかけらを全部つないでまとめた数（1片以上残った器の数）"""
    return k.any(2).sum(1)


def count_base(k):
    """底の数"""
    return k[:, :, 0].sum(1)


def sum_rim(F, k):
    """ふちの長さの合計÷1周"""
    return (F["rim"] * k).sum((1, 2))


def none_share(p, n_lo=N_LO, n_hi=N_HI, split=1):
    """式：大きさごとの、1片も残らない割合＝(1−p)^片の数 の平均"""
    return np.array([np.mean([(1 - p) ** (split * n) for n in range(a, b + 1)]) for a, b in zip(n_lo, n_hi)])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); g = {}
    g["run1_first5_n_small"] = [int(x) for x in F["n"][0, :5]]
    g["run1_first3_n_large"] = [int(x) for x in F["n"][0, 160:163]]
    g["run1_vessel1_area"] = [float(x) for x in F["area"][0, 0, :F["n"][0, 0]]]
    g["run1_vessel1_rim"] = [float(x) for x in F["rim"][0, 0, :F["n"][0, 0]]]
    g["run1_vessel1_u"] = [float(x) for x in F["u"][0, 0, :F["n"][0, 0]]]
    g["run1_pieces_all"] = int(F["n"][0].sum()); g["mean_n"] = float(F["n"].mean())
    g["mean_n_by_kind"] = [float(F["n"][:, F["kind"] == j].mean()) for j in range(3)]
    g["mean_rim_pieces"] = float((F["rim"] > 0).sum() / F["n"].size)
    for p in KEEPS:
        k = keep_even(F, p); t = "p%d_" % round(100 * p)
        c = {"pieces": count_pieces(k), "linked": count_linked(k), "base": count_base(k), "rim": sum_rim(F, k)}
        if p == 0.3:
            g["run1_p30"] = [int(c["pieces"][0]), int(c["linked"][0]), int(c["base"][0])]; g["run1_p30_rim"] = float(c["rim"][0])
        g.update({t + a: float(v.mean()) for a, v in c.items()})
    x, y = make_places(F, 3.0); g["run1_vessel1_piece1_xy"] = [float(x[0, 0, 0]), float(y[0, 0, 0])]
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
