"""共通：フォント・保存先・手で数える数の共通の場（場の種4173）"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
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


# ---------------- 手で数える数 共通の場 ----------------
FIELD_SEED = 4173
RUNS = 200_000                 # くり返しの基本（数える回）
ITEMS = 300                    # 1箱の物の数
FIRST, LAST = 0.001, 0.005     # 数え始めの1個目と、続けて数えた300個目で、見落とす割合（二重も同じ）
RISE = 300                     # ここまでまっすぐ上がり、その先は LAST のまま
CHUNK = 4_000_000              # 一度に引く乱数の数（メモリを抑えるため）


def rate(n, first=FIRST, last=LAST, rise=RISE):
    """続けて数えた1〜n個目で見落とす割合。1個目が first、rise個目が last、その先は last のまま。
    300個の平均は0.3%。first と last を同じにすると、いつも同じ割合になる"""
    j = np.arange(n)
    return first + (last - first) * np.minimum(j / (rise - 1), 1.0)


def slips(rng, runs, miss, double):
    """1行を1回として、見落とした数と二重に数えた数を返す。miss・double は1個ごとの割合の並び。
    1個に0〜1の乱数を1つ引き、miss 未満なら見落とし、miss 以上 miss＋double 未満なら二重"""
    miss = np.asarray(miss, dtype=np.float64); both = miss + np.asarray(double, dtype=np.float64)
    n = len(miss)
    m = np.empty(runs, dtype=np.int32); d = np.empty(runs, dtype=np.int32)
    step = max(1, CHUNK // n)
    for a in range(0, runs, step):
        b = min(runs, a + step)
        u = rng.random((b - a, n))
        under = (u < miss).sum(axis=1)
        m[a:b] = under
        d[a:b] = (u < both).sum(axis=1) - under
    return m, d


def count_error(rng, runs=RUNS, n=ITEMS, miss_x=1.0, double_x=1.0, **kw):
    """n個を続けて1回数えたときの「数えた数−本当の数」"""
    r = rate(n, **kw)
    m, d = slips(rng, runs, r * miss_x, r * double_x)
    return d - m


def pile_error(rng, runs=RUNS, n=ITEMS, size=10, pile_rate=None, **kw):
    """size個ずつの山にし、山を続けて数えて、山の数×size とする。山ごとに1から数え直す。
    山を数えるまちがいも、続けて数えるほど増える同じ割合。pile_rate を渡すと、いつもその割合"""
    k = n // size
    r = np.tile(rate(size, **kw), k)
    m, d = slips(rng, runs, r, r)
    p = rate(k, **kw) if pile_rate is None else np.full(k, pile_rate)
    pm, pd = slips(rng, runs, p, p)
    return (d - m) + size * (pd - pm)


def error_table(miss, double, half=60):
    """乱数を使わず、1個ずつ割合を重ねて出した「数えた数−本当の数」の割合。
    長さ 2×half＋1 の並びで、真ん中がぴったり"""
    p = np.zeros(2 * half + 1); p[half] = 1.0
    for a, b in zip(np.asarray(miss, float), np.asarray(double, float)):
        q = p * (1 - a - b)
        q[:-1] += a * p[1:]
        q[1:] += b * p[:-1]
        p = q
    return p


def summary(err):
    """ぴったり合う回（%）、外れの平均（個）、5個以上・10個以上外れる回（%）"""
    e = np.abs(np.asarray(err))
    return {"exact_pct": float((e == 0).mean() * 100), "mean_off": float(e.mean()),
            "off5_pct": float((e >= 5).mean() * 100), "off10_pct": float((e >= 10).mean() * 100)}


def half_width(x):
    """平均の±の幅（1.96×標準誤差）"""
    x = np.asarray(x, dtype=float)
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def round_half_up(x, nd=4):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(obj, nd=4):
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round_half_up(obj, nd)
    return obj


FIELD_EXPECTED = {
    "rate_1_150_300_pct": [0.1, 0.2993, 0.5], "rate_mean_pct": 0.3,
    "first10_missed": [1, 1, 2, 0, 2, 0, 2, 0, 0, 1], "first10_doubled": [3, 1, 0, 0, 1, 0, 1, 0, 1, 0],
    "first10_counted": [302, 300, 298, 300, 299, 300, 299, 300, 301, 299],
    "mean_missed": 0.8978, "mean_doubled": 0.897, "exact_pct": 32.95, "mean_off": 0.9821,
    "off5_pct": 0.212, "off10_pct": 0.0, "table_exact_pct": 32.8243, "table_mean_off": 0.9846,
    "first10_piles_counted": [300, 299, 300, 302, 299, 299, 300, 300, 299, 300],
    "piles_exact_pct": 54.5035, "piles_mean_off": 1.1414,
}


def field_check():
    """共通の場の確かめの値。見落とし・二重を200,000回分、続けて10個ずつの山を200,000回分引く"""
    rng = np.random.default_rng(FIELD_SEED)
    r = rate(ITEMS)
    m, d = slips(rng, RUNS, r, r)
    e = d - m
    p = pile_error(rng)
    t = error_table(r, r)
    return {"rate_1_150_300_pct": [float(r[i] * 100) for i in (0, 149, 299)], "rate_mean_pct": float(r.mean() * 100),
            "first10_missed": [int(v) for v in m[:10]], "first10_doubled": [int(v) for v in d[:10]],
            "first10_counted": [int(v) for v in 300 + e[:10]],
            "mean_missed": float(m.mean()), "mean_doubled": float(d.mean()), **summary(e),
            "table_exact_pct": float(t[60] * 100), "table_mean_off": float((np.abs(np.arange(-60, 61)) * t).sum()),
            "first10_piles_counted": [int(v) for v in 300 + p[:10]],
            "piles_exact_pct": summary(p)["exact_pct"], "piles_mean_off": summary(p)["mean_off"]}
