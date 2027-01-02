"""共通：フォント・保存先・縞がつもる水底の共通の場（場の種3957）"""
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


# ---------------- 共通の場（場の種3957） ----------------
# 架空の水底が、1年ごとに高くなる（つもる）か低くなる（削れる）。高さは0.001mm（1µm）の整数で持つので、足し算の端数は出ない。
#   1年の増減（µm）＝四捨五入（1000×（平均＋ばらつき×z））。z は平均0・標準偏差1の左右対称の山の形。
#   高さ S[場所, 年]：年0が始めの底（0）、年1〜1000がその年の終わり。
# ある年の縞＝その年の始めの高さ S[t−1] から、その年の終わり以後でいちばん低くなった高さ low[t] まで（正のときだけ残る）。
#   始めの底より下まで削れたあとにつもった分も、縞として数える。
# 年1000の終わりに、がけの縞を上から下まで全部読む。押し縮められる分・高さの読みのずれは入れない。
FIELD_SEED = 3957
SITES, YEARS = 2000, 1000
MEAN, SPREADS = 1.0, (1.5, 3.0, 6.0)     # mm

FIELD_EXPECTED = {       # field_check() の値を四捨五入で小数4桁にしたもの
    "z_first5": [0.0415, -0.3436, -0.4482, 1.5055, -0.9761],
    "z_mean": -0.0012,
    "change_um_first5_1.5mm": [1062, 485, 328, 3258, -464],
    "height_um_site1_last_1.5mm": 1096606,
    "stripes_site1_1.5mm": 668,
    "kept_pct_1.5mm": 64.0823,
    "rise_pct_1.5mm": 74.6648,
    "kept_thick_mm_1.5mm": 1.5584,
    "longest_gap_1.5mm": 14.2855,
    "change_um_first5_3mm": [1124, -31, -345, 5516, -1928],
    "height_um_site1_last_3mm": 1193229,
    "stripes_site1_3mm": 448,
    "kept_pct_3mm": 38.7869,
    "rise_pct_3mm": 62.9946,
    "kept_thick_mm_3mm": 2.5764,
    "longest_gap_3mm": 41.7825,
    "change_um_first5_6mm": [1249, -1062, -1689, 10033, -4856],
    "height_um_site1_last_6mm": 1386453,
    "stripes_site1_6mm": 284,
    "kept_pct_6mm": 21.5414,
    "rise_pct_6mm": 56.5824,
    "kept_thick_mm_6mm": 4.6783,
    "longest_gap_6mm": 108.922,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def draw_z(rng, sites=SITES, years=YEARS, kind="bell"):
    """1年ごとの振れ（平均0・標準偏差1）。bell＝左右対称の山、sharp＝とがった山、rare＝まれに大きく削れる、follow＝前の年に0.5だけ似る"""
    if kind == "bell":
        return rng.standard_normal((sites, years))
    if kind == "sharp":
        return rng.laplace(size=(sites, years)) / np.sqrt(2)
    if kind == "rare":
        return 1 - rng.exponential(size=(sites, years))
    if kind == "follow":
        z = rng.standard_normal((sites, years))
        for t in range(1, years):
            z[:, t] = 0.5 * z[:, t - 1] + np.sqrt(0.75) * z[:, t]
        return z
    raise ValueError(kind)


def changes(z, mean=MEAN, spread=3.0):
    """1年の増減（µm の整数）"""
    return np.floor(1000 * (mean + spread * z) + 0.5).astype(np.int32)


def heights(x):
    """高さ（µm）。列0が始めの底"""
    S = np.zeros((x.shape[0], x.shape[1] + 1), dtype=np.int32)
    np.cumsum(x, axis=1, out=S[:, 1:])
    return S


def low_after(S):
    """その年の終わり以後（その年を含む）でいちばん低い高さ"""
    return np.minimum.accumulate(S[:, ::-1], axis=1)[:, ::-1]


def kept(S, mixed=0):
    """年ごとに残った縞の厚さ（µm、残らなければ0）。mixed は毎年の終わりに表からかきまぜられる深さ（µm）"""
    low = low_after(S)
    return np.maximum(low[:, 1:] - mixed - S[:, :-1], 0)


def by_year(part, cuts):
    """1年を cuts 回に分けて進めたときの、年ごとの残った厚さの合計"""
    return part.reshape(part.shape[0], -1, cuts).sum(axis=2)


def longest_gap(left):
    """縞の残らない年が続く、いちばん長い年数（場所ごと）。始めと終わりの端も入れる"""
    run = np.zeros(left.shape[0], dtype=np.int64); best = run.copy()
    for t in range(left.shape[1]):
        run = np.where(left[:, t], 0, run + 1)
        np.maximum(best, run, out=best)
    return best


def year_at(low_row, h):
    """高さ h（µm）の所にある縞の年（1〜）。low_row は1か所の low_after"""
    return np.searchsorted(low_row, h, side="right")


def formula_kept(mean=MEAN, spread=3.0, terms=200_000):
    """縞が残る年の割合の式（左右対称の山の形、年が続くとき）：exp(−Σ (1/n)×P(n年の増減の合計≦0))"""
    from math import erfc, sqrt, exp
    r = mean / spread
    return exp(-sum(0.5 * erfc(r * sqrt(n / 2)) / n for n in range(1, terms) if r * r * n < 1500))


def mean_ci(v):
    """場所ごとの値の平均と、平均±1.96×標準誤差"""
    v = np.asarray(v, dtype=float); m = v.mean(); e = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - e), float(m + e)


def make_field(seed=FIELD_SEED, sites=SITES, years=YEARS):
    """共通の場の振れ z（場所×年）。3つのばらつきに同じ z を使う"""
    return draw_z(np.random.default_rng(seed), sites, years)


def field_check():
    """共通の場の確かめの値"""
    z = make_field()
    got = {"z_first5": [float(v) for v in z[0, :5]], "z_mean": float(z.mean())}
    for s in SPREADS:
        x = changes(z, MEAN, s); S = heights(x); th = kept(S); k = th > 0; n = f"{s:g}mm"
        got[f"change_um_first5_{n}"] = x[0, :5].tolist()
        got[f"height_um_site1_last_{n}"] = int(S[0, -1])
        got[f"stripes_site1_{n}"] = int(k[0].sum())
        got[f"kept_pct_{n}"] = float(100 * k.mean())
        got[f"rise_pct_{n}"] = float(100 * (x > 0).mean())
        got[f"kept_thick_mm_{n}"] = float(th[k].mean() / 1000)
        got[f"longest_gap_{n}"] = float(longest_gap(k).mean())
        assert (th.sum(1) == S[:, -1] - low_after(S)[:, 0]).all()
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); print(raw); print(rounded(raw)); print("all_equal", rounded(raw) == FIELD_EXPECTED)
