"""共通：フォント・保存先・振り子の列の共通の場（場の種4161）"""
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
PURPLE, BROWN = "#8056b8", "#8a6242"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 振り子の列 共通の場 ----------------
FIELD_SEED = 4161
G = 9.8                                  # 重力の加速度（m/秒2）
TARGET = 60.0                            # そろえたい時刻（秒）
COUNTS = np.arange(51, 63)               # 60秒でゆれる回数（いちばん長い振り子が51回）
WINDOW = 1.5                             # 60秒の前後、何秒まで見るか
STEP = 0.02                              # そろいを探す時刻の刻み（秒）
LINE = 0.9                               # 「9割以上そろう」の線
CHUNK = 2000                             # 1度に数える列の数


def lengths_for(counts=COUNTS, target=TARGET):
    """target 秒でちょうど counts 回ゆれる糸の長さ（m。重りの真ん中まで）"""
    return G * (target / np.asarray(counts, float) / (2 * np.pi)) ** 2


def period(length, angle=None):
    """1回ゆれる時間（秒）。angle は放す角度（度）。無ければごく小さいゆれの値"""
    t = 2 * np.pi * np.sqrt(np.asarray(length, float) / G)
    if angle is None:
        return t
    a = np.deg2rad(angle)
    return t * (1 + a ** 2 / 16 + 11 * a ** 4 / 3072)


def times_around(center, half, step):
    """center の前後 half 秒を step おきに（両端と真ん中を含む）"""
    m = int(round(half / step))
    return center + step * np.arange(-m, m + 1)


def sync_at(per, t, start=0.0):
    """時刻 t のそろい具合。per は1回ゆれる時間（…×振り子の数）、start は放した時刻のずれ（秒）"""
    return np.abs(np.exp(2j * np.pi * (t - start) / per).mean(-1))


def sync_table(per, first, step, n, start=0.0):
    """時刻 first から step おきに n 個の、そろい具合の表（列の数×n）。1刻みぶんずつ矢印を回して作る"""
    per = np.atleast_2d(per)
    z = np.exp(2j * np.pi * (first - start) / per)
    turn = np.exp(2j * np.pi * step / per)
    out = np.empty((len(per), n))
    for i in range(n):
        out[:, i] = np.abs(z.mean(-1))
        z *= turn
    return out


def best_sync(per, center=TARGET, half=WINDOW, step=STEP, start=0.0):
    """center の前後 half 秒で、いちばんそろった所のそろい具合と、その時刻（同点は早い方）"""
    per = np.atleast_2d(per)
    per, start = np.broadcast_arrays(per, np.atleast_2d(start))
    m = int(round(half / step))
    val, when = [], []
    for i in range(0, len(per), CHUNK):
        tab = sync_table(per[i:i + CHUNK], center - m * step, step, 2 * m + 1, start[i:i + CHUNK])
        k = tab.argmax(1)
        val.append(tab[np.arange(len(tab)), k]); when.append(center + (k - m) * step)
    return np.concatenate(val), np.concatenate(when)


def scene_rng(article, remake=0):
    """場面の主な値は [記事番号, 1]、作り直し1〜5は [記事番号×100＋1〜5, 1]"""
    return np.random.default_rng([article * 100 + remake, 1] if remake else [article, 1])


def half_range(p, n):
    """割合 p を n 回から数えたときの、回数による散らばりの幅（95%、片側）"""
    return 1.96 * np.sqrt(p * (1 - p) / n)


FIELD_RUNS = 4000


def field_check():
    """共通の場の確かめの値（丸める前）。ぶれは標準偏差1mm、列4,000、1列ずつ長い順に12本を引く"""
    base = lengths_for()
    z = np.random.default_rng(FIELD_SEED).standard_normal((FIELD_RUNS, len(COUNTS)))
    v, t = best_sync(period(base + 0.001 * z))
    quiet = sync_table(period(base), 5.0, 0.05, 1001)[0]          # 5〜55秒
    return {
        "longest_cm": float(base[0] * 100), "shortest_cm": float(base[-1] * 100),
        "smallest_gap_mm": float(-np.diff(base).max() * 1000), "largest_gap_mm": float(-np.diff(base).min() * 1000),
        "longest_period_s": float(period(base)[0]), "shortest_period_s": float(period(base)[-1]),
        "exact_sync_60": float(best_sync(period(base))[0][0]),
        "exact_mean_5_55": float(quiet.mean()), "exact_max_5_55": float(quiet.max()),
        "z1": float(z[0, 0]), "z2": float(z[0, 1]), "z3": float(z[0, 2]),
        "sync_run1": float(v[0]), "sync_run2": float(v[1]), "sync_run3": float(v[2]),
        "time_run1": float(t[0]), "sync_mean": float(v.mean()), "time_sd": float(t.std()),
        "over_line_count": int((v >= LINE).sum()),
    }


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(check, nd=4):
    """四捨五入（round half up）でそろえる"""
    return {k: (v if isinstance(v, int) else round_half_up(v, nd)) for k, v in check.items()}


FIELD_EXPECTED = {
    "longest_cm": 34.358,
    "shortest_cm": 23.248,
    "smallest_gap_mm": 7.6848,
    "largest_gap_mm": 13.0876,
    "longest_period_s": 1.1765,
    "shortest_period_s": 0.9677,
    "exact_sync_60": 1.0,
    "exact_mean_5_55": 0.0814,
    "exact_max_5_55": 0.2224,
    "z1": 1.9328,
    "z2": 0.3129,
    "z3": 0.5655,
    "sync_run1": 0.8402,
    "sync_run2": 0.9353,
    "sync_run3": 0.9243,
    "time_run1": 60.3,
    "sync_mean": 0.8399,
    "time_sd": 0.5441,
    "over_line_count": 787,
}

