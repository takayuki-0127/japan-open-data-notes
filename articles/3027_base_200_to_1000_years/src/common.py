"""共通：フォント・保存先・架空の木の輪と400年の基準の共通の場（場の種3021）"""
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


# ---------------- 共通の場：架空の基準（長い並び）と、年の分からない木（短い並び） ----------------
# 値は「太り方の増え減り」（平均0・標準偏差1の、ばらつきが左右対称の山の形）。年は基準の1番目からの番号で表す。
FIELD_SEED = 3021
RUNS = 10_000                  # くり返し（基準と木の組）
YEARS_ALL = 1000               # 1回ごとに作る増え減りの年数。基準はふつう前の400年だけを使う
BASE = 400                     # 基準の長さ（年）
MAX_RINGS = 200                # 1本の木に用意するばらつきの年数
SHARE = 0.4                    # 共有の強さ：木の並びと、共通の増え減りとの相関
CHUNK = 1000


def make_field(seed=FIELD_SEED, runs=RUNS):
    """場。乱数は種の並び [種, 0]〜[種, 4] で1つずつ引く。
    g：共通の増え減り（基準）、u：木の始まりの年を決める値、own：木1・木2・木3だけのばらつき"""
    def r(k):
        return np.random.default_rng([seed, k])
    return {"g": r(0).standard_normal((runs, YEARS_ALL), dtype=np.float32), "u": r(1).random(runs),
            "own": [r(2 + k).standard_normal((runs, MAX_RINGS), dtype=np.float32) for k in range(3)]}


def start_of(f, n, base=BASE):
    """木の1番目の輪の、基準の上の位置（0から）。木がまるごと基準に入る base−n＋1 か所から同じ割合で選ぶ"""
    return np.floor(f["u"] * (base - n + 1)).astype(np.int64)


def cut_out(g, start, n):
    """1回ごとに違う位置 start から n 年分を切り出す"""
    return np.take_along_axis(g, start[:, None] + np.arange(n), axis=1).astype(np.float64)


def tree(f, n, share=SHARE, base=BASE, which=0, start=None):
    """木の並び＝共有の強さ×共通の増え減り＋√(1−共有の強さ²)×その木だけのばらつき。返り値：並び、始まりの位置"""
    s = start_of(f, n, base) if start is None else start
    return share * cut_out(f["g"], s, n) + np.sqrt(1 - share ** 2) * f["own"][which][:, :n], s


def corr_all(x, base):
    """木の並び x（回×n）を基準 base（回×T）の上で1年ずつずらし、T−n＋1 か所全部の相関を出す（回×か所）"""
    x, base = np.asarray(x, dtype=np.float64), np.asarray(base)
    n, m = x.shape[1], base.shape[1] - x.shape[1] + 1
    z = x - x.mean(1, keepdims=True)
    z /= np.sqrt((z ** 2).sum(1, keepdims=True))
    out = np.empty((len(x), m), dtype=np.float64)
    for i in range(0, len(x), CHUNK):
        b = base[i:i + CHUNK].astype(np.float64)
        c1 = np.pad(np.cumsum(b, 1), ((0, 0), (1, 0))); c2 = np.pad(np.cumsum(b ** 2, 1), ((0, 0), (1, 0)))
        s1, s2 = c1[:, n:] - c1[:, :-n], c2[:, n:] - c2[:, :-n]
        w = np.lib.stride_tricks.sliding_window_view(b, n, axis=1)
        out[i:i + CHUNK] = np.einsum("rpk,rk->rp", w, z[i:i + CHUNK]) / np.sqrt(s2 - s1 ** 2 / n)
    return out


def best(c):
    """相関がいちばん高い位置、その相関、2番目の相関（ほかの全部の位置の中でいちばん高いもの）。同じ値なら古い位置"""
    p = c.argmax(1); r = np.arange(len(c)); top = c[r, p]
    d = c.copy(); d[r, p] = -np.inf
    return p, top, d.max(1)


def hit_rate(f, n, share=SHARE, base=BASE):
    """既定の場で、正しい位置を選べたか（回ごとの0・1）"""
    x, s = tree(f, n, share, base)
    return corr_all(x, f["g"][:, :base]).argmax(1) == s


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と幅（平均±1.96×標準偏差÷√回数）"""
    x = np.asarray(x, dtype=float)
    m, h = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - h), float(m + h)


def ratio_band(x, y):
    """平均どうしの比（x の平均÷y の平均）と幅。同じ回どうしの組で、比のまわりの振れから出す"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r = x.mean() / y.mean()
    h = 1.96 * (x - r * y).std(ddof=1) / np.sqrt(len(x)) / y.mean()
    return float(r), float(r - h), float(r + h)


FIELD_EXPECTED = {
    "first_g": [1.3973, -0.1893, -0.776],
    "first_own1": [1.6077, -1.6713, -0.0586],
    "first_own2": [-1.108, 0.4509, -0.9529],
    "first_own3": [-1.4924, -1.3357, 0.8493],
    "first_u": [0.3502, 0.697, 0.3086],
    "first10_true_pos": [123, 245, 109, 167, 241, 4, 24, 285, 56, 347],
    "first10_best_pos": [245, 280, 342, 167, 265, 143, 24, 285, 56, 347],
    "first3_tree1": [1.5603, -2.2004, 0.2107],
    "places": 351,
    "mean_g_400": -0.0009,
    "sd_g_400": 0.9996,
    "mean_corr_true": 0.4,
    "mean_corr_best": 0.4528,
    "mean_corr_second": 0.3859,
    "hit_pct_50": 50.32,
    "hit_pct_80": 78.08,
}


def field_check(f=None):
    """共通の場の確かめの値（丸める前）"""
    f = make_field() if f is None else f
    x, s = tree(f, 50); c = corr_all(x, f["g"][:, :BASE]); p, top, sec = best(c)
    r = np.arange(len(s))
    return {"first_g": [float(v) for v in f["g"][0, :3]], "first_own1": [float(v) for v in f["own"][0][0, :3]],
            "first_own2": [float(v) for v in f["own"][1][0, :3]], "first_own3": [float(v) for v in f["own"][2][0, :3]],
            "first_u": [float(v) for v in f["u"][:3]], "first10_true_pos": [int(v) + 1 for v in s[:10]],
            "first10_best_pos": [int(v) + 1 for v in p[:10]], "first3_tree1": [float(v) for v in x[0, :3]],
            "places": int(c.shape[1]), "mean_g_400": float(f["g"][:, :BASE].astype(np.float64).mean()),
            "sd_g_400": float(f["g"][:, :BASE].astype(np.float64).std()),
            "mean_corr_true": float(c[r, s].mean()), "mean_corr_best": float(top.mean()),
            "mean_corr_second": float(sec.mean()), "hit_pct_50": float((p == s).mean() * 100),
            "hit_pct_80": float(hit_rate(f, 80).mean() * 100)}


def rounded(got, nd=4):
    def one(v):
        return v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [one(x) for x in v] if isinstance(v, list) else one(v) for k, v in got.items()}


if __name__ == "__main__":
    import json
    raw = field_check()
    print(json.dumps(raw, ensure_ascii=False)); print(json.dumps(rounded(raw), ensure_ascii=False))
    print("all_equal", rounded(raw) == FIELD_EXPECTED)
