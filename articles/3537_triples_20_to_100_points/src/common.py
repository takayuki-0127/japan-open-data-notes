"""共通：フォント・保存先・一直線に並ぶ点の共通の場（場の種3537）"""
from pathlib import Path
import atexit, ctypes, logging, shutil, subprocess, tempfile, warnings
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


# ---------------- 共通の場（場の種3537） ----------------
# 1,000×1,000 の架空の図に、点をでたらめに置く（縦・横とも、どこも同じ出やすさ）。これを10,000枚作る。
# 線　　　　　：図の2つの点を通る、まっすぐで端のない線。点の組の全部（50個なら1,225組）で1本ずつ引く。
# 線に乗る点　：線からの離れが幅（片側）以下の点。線を引いた2点も数える。
# 3点の並び　：3点のうち、いちばん離れた2点を通る線から、残りの1点の離れが幅以下の組。1組を1回だけ数える。
# 違う線　　　：乗る点の顔ぶれが同じ線は1本と数え、顔ぶれがほかの線に丸ごと含まれる線は数えない。
FIELD_SEED = 3537
CHARTS, CHARTS_200 = 10000, 5000      # 図の枚数（200個の図だけ、始めの5,000枚）
SIDE, POINTS, POINTS_MAX = 1000.0, 50, 200
WIDTH = 1.0                           # 線の幅（片側）
REAL, REAL_LEN = 6, 600.0             # 本物の並びの点の数と、点を置く線の長さ

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "chart1_first3": [255.3459, 367.4982, 445.5437, 540.1683, 754.5684, 741.3951], "chart1_triples": 62, "chart1_top": 4,
    "chart1_first_pair_length": 256.8855, "triples_1_to_5": [62, 51, 64, 57, 54], "top_1_to_5": [4, 4, 4, 4, 3],
    "triples_total": 612735, "mean_triples": 61.2735, "mean_top": 3.9124, "charts_4": 8548, "charts_5": 561, "charts_6": 14,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def band(v, scale=1.0):
    """図1枚の値の平均と幅（平均±1.96×標準誤差）。割合や差をポイントで出すときは scale=100"""
    v = np.asarray(v, float) * scale; h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def ratio_band(a, b, paired=True):
    """平均どうしの比（a の平均÷b の平均）と幅。同じ番号の図どうしに関わりがあるときは paired=True"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    v = (a - r * b).var(ddof=1) / len(a) if paired else a.var(ddof=1) / len(a) + r * r * b.var(ddof=1) / len(b)
    h = 1.96 * np.sqrt(v) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 点を置く ----
def random_points(seed=FIELD_SEED, n=POINTS, charts=CHARTS):
    """でたらめな点［図×点×2］。乱数は [種,0] で (10000, 200, 2) を引き、始めから使う（100個の図の始めの50個は、50個の図と同じ）"""
    return np.random.default_rng([seed, 0]).random((CHARTS, POINTS_MAX, 2))[:charts, :n] * SIDE


def clustered_points(seed, spots=5, spread=80.0, n=POINTS, charts=CHARTS):
    """かたまった点。中心を図のどこかにでたらめに spots か所置き、点を順に1つずつ割り当て、
    中心から縦・横それぞれ標準偏差 spread の山の形で散らす。図の外に出た点は引き直す"""
    g = np.random.default_rng(seed); c = g.random((charts, spots, 2)) * SIDE
    c = c[:, np.arange(n) % spots].reshape(-1, 2); p = c + g.standard_normal(c.shape) * spread
    while True:
        bad = ((p < 0) | (p > SIDE)).any(1); m = int(bad.sum())
        if not m:
            return p.reshape(charts, n, 2)
        p[bad] = c[bad] + g.standard_normal((m, 2)) * spread


def grid_points(seed, shift, cols=10, rows=5, charts=CHARTS):
    """マス目に近い点。cols×rows のマスの真ん中に1つずつ置き、縦・横それぞれ ±shift のどこかへずらす"""
    x, y = np.meshgrid((np.arange(cols) + .5) * SIDE / cols, (np.arange(rows) + .5) * SIDE / rows)
    p = np.stack([x.ravel(), y.ravel()], 1)
    return p + np.random.default_rng(seed).uniform(-shift, shift, (charts, cols * rows, 2))


def real_points(seed, k=REAL, length=REAL_LEN, charts=CHARTS):
    """本物の並び［図×k×2］。向きはどれも同じ出やすさ、長さ length の線が図に丸ごと入る場所へ置き、
    線の上のどこも同じ出やすさで k 点を置く（ずれなし）"""
    g = np.random.default_rng(seed); a = g.random(charts) * np.pi; u = np.stack([np.cos(a), np.sin(a)], 1)
    room = SIDE - np.abs(u) * length; mid = SIDE / 2 + (g.random((charts, 2)) - .5) * room
    t = (g.random((charts, k)) - .5) * length
    return mid[:, None] + t[..., None] * u[:, None]


# ---- 線を引いて数える ----
_PAIRS = {}


def pairs(n):
    """点の組の番号（1-2・1-3・…の順）"""
    if n not in _PAIRS:
        _PAIRS[n] = np.triu_indices(n, 1)
    return _PAIRS[n]


def spans(p):
    """1枚の図 p［点×2］の、組の2点の間の長さ［組］"""
    i, j = pairs(len(p)); return np.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1])


def far_from_lines(p, at=None):
    """全部の組（at を渡すと、その番号の組だけ）の線からの、点の離れ［組×点］"""
    i, j = pairs(len(p)); i, j = (i, j) if at is None else (i[at], j[at]); v = p[j] - p[i]; d = np.hypot(v[:, 0], v[:, 1])
    x = p[None, :, 0] - p[i, 0][:, None]; y = p[None, :, 1] - p[i, 1][:, None]
    h = np.abs((v[:, 0] / d)[:, None] * y - (v[:, 1] / d)[:, None] * x); r = np.arange(len(i)); h[r, i] = 0; h[r, j] = 0
    return h


C_SOURCE = """
#include <math.h>
/* c 枚の図（n 点ずつ）で、組ごとに線を引き、幅 w[q] 以下の点の数を数える。
   top[c*q]＝いちばん多く乗る線の点の数、tri[c*q]＝3点の並びの数（longest 以下の組だけ）、each（空でなければ）＝線ごとの点の数［組×幅］ */
void scan(long c, long n, const double *xy, long nw, const double *w, double longest, int want3, long *tri, long *top, long *each) {
    static double x[1024], y[1024], h[1024];
    for (long a = 0; a < c; a++) {
        const double *p = xy + a * n * 2; long r = 0;
        for (long k = 0; k < n; k++) { x[k] = p[2 * k]; y[k] = p[2 * k + 1]; }
        for (long q = 0; q < nw; q++) tri[a * nw + q] = top[a * nw + q] = 0;
        for (long i = 0; i < n; i++) for (long j = i + 1; j < n; j++, r++) {
            double vx = x[j] - x[i], vy = y[j] - y[i], d = sqrt(vx * vx + vy * vy), ux = vx / d, uy = vy / d, xi = x[i], yi = y[i];
            for (long k = 0; k < n; k++) h[k] = fabs(ux * (y[k] - yi) - uy * (x[k] - xi));
            h[i] = h[j] = 0;
            for (long q = 0; q < nw; q++) {
                long m = 0; double wq = w[q];
                for (long k = 0; k < n; k++) m += h[k] <= wq;
                if (m > top[a * nw + q]) top[a * nw + q] = m;
                if (each) each[r * nw + q] = m;
                if (want3 && m > 2 && d <= longest)
                    for (long k = 0; k < n; k++) if (h[k] <= wq && k != i && k != j &&
                        hypot(x[k] - x[i], y[k] - y[i]) < d && hypot(x[k] - x[j], y[k] - y[j]) < d) tri[a * nw + q]++;
            }
        }
    }
}
"""
_LIB = None


def fast_lib():
    """上の C を作って読み込む。gcc がなければ False（下の numpy の版で数える。答えは同じで、10倍ほど遅い）"""
    global _LIB
    if _LIB is None:
        _LIB = False; gcc = shutil.which("gcc") or shutil.which("cc")
        if gcc:
            d = Path(tempfile.mkdtemp(prefix="lines_")); atexit.register(shutil.rmtree, d, True)
            (d / "p.c").write_text(C_SOURCE, encoding="utf-8")
            r = subprocess.run([gcc, "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(d / "p.so"), str(d / "p.c"), "-lm"])
            if r.returncode == 0:
                _LIB = ctypes.CDLL(str(d / "p.so"))
    return _LIB


def _scan_c(lib, x, w, want3, longest, each):
    x = np.ascontiguousarray(x, float); c, n = x.shape[:2]; tri, top = np.zeros((c, len(w)), np.int64), np.zeros((c, len(w)), np.int64)
    at = lambda v, t=ctypes.c_long: None if v is None else v.ctypes.data_as(ctypes.POINTER(t)); D = ctypes.c_double; L = ctypes.c_long
    lib.scan(L(c), L(n), at(x, D), L(len(w)), at(w, D), D(longest), int(want3), at(tri), at(top), at(each)); return tri, top


def scan(points, widths=(WIDTH,), want3=True, longest=1e9, plain=False):
    """図ごとの、3点の並びの数［図×幅］と、いちばん多く乗る線の点の数［図×幅］。
    longest を渡すと、3点の並びは両端の間がそれ以下のものだけを数える"""
    w = np.array(widths, float); lib = False if plain else fast_lib()
    if lib:
        return _scan_c(lib, points, w, want3, longest, None)
    tri, top = np.zeros((len(points), len(w)), int), np.zeros((len(points), len(w)), int)
    for c, p in enumerate(points):
        h = far_from_lines(p)
        for q, v in enumerate(w):
            top[c, q] = np.count_nonzero(h <= v, axis=1).max(); tri[c, q] = len(triples(p, v, longest)[0]) if want3 else 0
    return tri, top


def on_line(p, w=WIDTH):
    """1枚の図の、線ごとの乗る点の数［組］"""
    lib = fast_lib()
    if not lib:
        return np.count_nonzero(far_from_lines(p) <= w, axis=1)
    each = np.zeros((len(pairs(len(p))[0]), 1), np.int64); _scan_c(lib, p[None], np.array([w], float), False, 1e9, each); return each[:, 0]


def triples(p, w=WIDTH, longest=1e9):
    """1枚の図の、3点の並び。返り値：両端の組の番号と、間の点の番号"""
    i, j = pairs(len(p)); d = spans(p); at = np.nonzero((on_line(p, w) >= 3) & (d <= longest))[0]
    a, k = np.nonzero(far_from_lines(p, at) <= w); a = at[a]; keep = (k != i[a]) & (k != j[a]); a, k = a[keep], k[keep]
    e = lambda s: np.hypot(p[s, 0] - p[k, 0], p[s, 1] - p[k, 1])
    ok = (d[a] > e(i[a])) & (d[a] > e(j[a])); return a[ok], k[ok]


def distinct_lines(p, least, w=WIDTH):
    """1枚の図の、least 点以上が乗る違う線。返り値：乗る点の印［線×点］と、その線を引いた組の番号（同じ顔ぶれなら始めの組）"""
    at = np.nonzero(on_line(p, w) >= least)[0]; m = far_from_lines(p, at) <= w
    if not len(at):
        return m, at
    _, first = np.unique(np.packbits(m, axis=1), axis=0, return_index=True); first = np.sort(first); m, at = m[first], at[first]
    s = m.astype(np.float32); c = s @ s.T; n = np.diag(c); keep = ~((c == n[:, None]) & (n[None] > n[:, None])).any(1)
    return m[keep], at[keep]


def triple_formula(n, w=WIDTH, mean_far=0.5214054331 * SIDE, area=SIDE * SIDE):
    """3点の並びの平均の近い式：組の数×残りの点の数×（幅2w・長さが2点の間の平均の帯の広さ÷図の広さ）"""
    return n * (n - 1) / 2 * (n - 2) * 2 * w * mean_far / area


def field_check():
    """共通の場の確かめの値（丸める前）"""
    p = random_points(); t, top = scan(p); d = spans(p[0])
    return {"chart1_first3": [float(v) for v in p[0, :3].ravel()], "chart1_triples": int(t[0, 0]), "chart1_top": int(top[0, 0]),
            "chart1_first_pair_length": float(d[0]), "triples_1_to_5": t[:5, 0].tolist(), "top_1_to_5": top[:5, 0].tolist(),
            "triples_total": int(t.sum()), "mean_triples": float(t.mean()), "mean_top": float(top.mean()),
            "charts_4": int((top >= 4).sum()), "charts_5": int((top >= 5).sum()), "charts_6": int((top >= 6).sum())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}
