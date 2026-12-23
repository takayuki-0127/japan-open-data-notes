"""共通：フォント・保存先・粒の詰まり方の共通の場（場の種3333）"""
from pathlib import Path
import atexit, ctypes, logging, math, shutil, subprocess, tempfile, warnings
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


# ---------------- 共通の場（場の種3333） ----------------
# 平らな（2次元の）架空の容器に、円い粒を1つずつ置く。長さの単位は粒の直径の平均（または大きい粒の直径）＝1。
# 平らな容器の値なので、立体の容器の割合とは違う。
FIELD_SEED = 3333
REPS = 1000                              # 詰め直す回数（1回ごとに粒の列が違う）
GRAINS = 130                             # 主な粒の数
GRAINS_MAX = 700                         # 引いておく粒の数（少ない粒の列は、その頭）
WIDTH = 5.0                              # 主な容器の幅
WIDTHS = (3.5, 5.0, 7.0, 10.0)
LID = 20.0                               # 入る個数を数えるときの容器の高さ
CUT = 0.8                                # 占める割合を測る高さ（いちばん高い粒のてっぺんの8割まで）
SPREAD = 0.2                             # ±20%
NEAT = math.pi / (2 * math.sqrt(3))      # きれいに並べたときの割合（式）
TOL = 1e-9                               # 重なり・同じ高さとみなす幅
LOWEST, ABOVE, ROLL = 0, 1, 2            # 置き方：下のすき間も含めていちばん低い所／上の50か所から落として転がし、いちばん低く止まる所／1か所から落として転がり止まる所
DROPS = 50                               # ABOVE で落とす場所の数（等しい間隔）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first5_diameter": [0.9796, 0.8675, 0.8009, 1.0256, 0.8112],
    "first5_x": [3.0565, 0.4338, 1.2673, 4.0588, 2.0733],
    "first5_y": [0.4898, 0.4338, 0.4005, 0.5128, 0.4056],
    "first_mixed": [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5],
    "mean_diameter": 0.9998,
    "area_sum": 103.4182,
    "spread_top": 27.3964,
    "spread_level": 26.8193,
    "spread_fill_pct": 76.5999,
    "spread_fill_sway": 0.4879,
    "spread_fill_top_pct": 75.502,
    "overlap_ok": True,
    "roll_fill_pct": 75.0655,
    "slow_equal": True,
    "same_fill_pct": 76.936,
    "mixed_fill_pct": 79.7504,
    "w3.5_fill_pct": 74.2658,
    "w10_fill_pct": 79.4087,
    "count_first5": [93, 94, 92, 94, 93],
    "count_mean": 93.708,
    "count_sway": 2.393,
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


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(列…) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）。
    fn は列そのものを受け取る（平均の比・標準偏差など）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def share_band(hit):
    """当てはまる回の割合（%）と幅（0%や100%に近くてもはみ出さない式）"""
    hit = np.asarray(hit, bool); n = len(hit); p = hit.mean(); z = 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(100 * p), float(100 * (c - h)), float(100 * (c + h))


# ---- 粒の列を作る ----
def draws(seed=FIELD_SEED, reps=REPS, grains=GRAINS):
    """0〜1の乱数［回×粒］3枚：大きさ用、大小の割り当て用、横の場所用"""
    return tuple(np.random.default_rng([seed, k]).random((reps, GRAINS_MAX))[:, :grains] for k in range(3))


def same_size(u):
    """直径がどれも1"""
    return np.ones_like(u)


def spread_size(u, spread=SPREAD):
    """直径が 1−spread〜1+spread のどこも同じ出やすさ"""
    return 1 - spread + 2 * spread * u


def mixed_size(v, big_share=0.25, small=0.5):
    """直径1の粒と small の粒。大きい粒の個数はどの回も 粒の数×big_share（四捨五入）で、順番だけがでたらめ"""
    n = v.shape[1]; k = int(math.floor(n * big_share + 0.5))
    rank = np.argsort(np.argsort(v, 1, kind="stable"), 1, kind="stable")
    return np.where(rank < k, 1.0, small)


# ---- 粒を置く（速い版：C） ----
C_SOURCE = r"""
#include <math.h>
#define TOL 1e-9
#define DROPS 50
#define MOST 5000
/* どの粒とも重ならないか。全部の粒を見る（近そうな番号 at の前後から順に見て、重なったらすぐやめる） */
static int free_at(double x, double y, double r, double W, int n, int at, double tol,
                   const double *X, const double *Y, const double *R) {
    if (x < r - tol || x > W - r + tol || y < r - tol) return 0;
    for (int m = 0, k; m < n; m++) {
        for (int side = 0; side < 2; side++) {
            k = side ? at - 1 - m : at + m;
            if (k < 0 || k >= n) continue;
            double dx = x - X[k], dy = y - Y[k], s = r + R[k];
            if (dx * dx + dy * dy < s * s - tol) return 0;
        }
    }
    return 1;
}
/* 粒 i に触れて、いちばん小さい粒（半径 r）を置ける所がまだあるか。なければ、もっと大きい粒も置けない。
   粒はあとから動かないので、一度埋まった粒は、もう調べなくてよい（答えは変わらず、速くなる） */
static int still_open(int i, double r, double W, int n, const double *X, const double *Y, const double *R) {
    double a = r + R[i], w[2] = {r, W - r}, q, tol = 1e-7;
    for (int k = 0; k < n; k++) {
        double dx = X[k] - X[i], dy = Y[k] - Y[i], g = dx * dx + dy * dy, b = r + R[k];
        if (k == i || g > (a + b) * (a + b) + tol || g == 0) continue;
        double t = (a * a - b * b + g) / (2 * g); q = a * a / g - t * t; q = q > 0 ? sqrt(q) : 0;
        for (int m = -1; m <= 1; m += 2)
            if (free_at(X[i] + t * dx - m * q * dy, Y[i] + t * dy + m * q * dx, r, W, n, k, tol, X, Y, R)) return 1;
    }
    for (int m = 0; m < 2; m++) {
        q = a * a - (w[m] - X[i]) * (w[m] - X[i]);
        if (q >= 0 && (free_at(w[m], Y[i] + sqrt(q), r, W, n, i, tol, X, Y, R)
                       || free_at(w[m], Y[i] - sqrt(q), r, W, n, i, tol, X, Y, R))) return 1;
    }
    q = a * a - (r - Y[i]) * (r - Y[i]);
    if (q >= 0 && (free_at(X[i] - sqrt(q), r, r, W, n, i, tol, X, Y, R)
                   || free_at(X[i] + sqrt(q), r, r, W, n, i, tol, X, Y, R))) return 1;
    return free_at(X[i], Y[i] + a, r, W, n, i, tol, X, Y, R);
}
static void lowest(double r, double W, int n, int m, const int *L, double *X, double *Y, const double *R) {
    double by = 1e300, bx = 0, x, y; int at = 0;
#define TRY(px, py) do { x = (px); y = (py); \
        if ((y < by - TOL || (y <= by + TOL && x < bx - TOL)) && free_at(x, y, r, W, n, at, TOL, X, Y, R)) { \
            by = y; bx = x; } } while (0)
    TRY(r, r); TRY(W - r, r);
    for (int c = 0; c < m; c++) {
        int i = at = L[c];
        double s = r + R[i], q = s * s - (r - Y[i]) * (r - Y[i]);
        if (q >= 0) { q = sqrt(q); TRY(X[i] - q, r); TRY(X[i] + q, r); }
        q = s * s - (r - X[i]) * (r - X[i]);
        if (q >= 0) TRY(r, Y[i] + sqrt(q));
        q = s * s - (W - r - X[i]) * (W - r - X[i]);
        if (q >= 0) TRY(W - r, Y[i] + sqrt(q));
    }
    for (int c = 0; c < m; c++)
        for (int e = c + 1; e < m; e++) {
            int i = L[c], j = L[e];
            if (Y[i] > by && Y[j] > by) continue;
            double dx = X[j] - X[i], dy = Y[j] - Y[i], g = dx * dx + dy * dy;
            double a = r + R[i], b = r + R[j];
            at = j;
            if (g > (a + b) * (a + b) || g == 0) continue;
            double t = (a * a - b * b + g) / (2 * g), q = a * a / g - t * t;
            if (q < 0) q = 0;
            q = sqrt(q); if (dx < 0) q = -q;
            double px = X[i] + t * dx - q * dy, py = Y[i] + t * dy + q * dx;
            double lo = dx < 0 ? X[j] : X[i], hi = dx < 0 ? X[i] : X[j];
            if (px < lo - TOL || px > hi + TOL) continue;
            TRY(px, py);
        }
    X[n] = bx; Y[n] = by;
}
static void roll(double x, double r, double W, int n, double *X, double *Y, const double *R) {
    double y = 1e300; int on = -1, dir = 0, from = -1;
    for (int step = 0; step < 10000; step++) {
        if (on < 0) {
            double by = r; int b = -1;
            for (int k = 0; k < n; k++) {
                if (k == from) continue;
                double s = r + R[k], q = s * s - (x - X[k]) * (x - X[k]);
                if (q <= 0) continue;
                q = Y[k] + sqrt(q);
                if (q > by && q <= y + TOL) { by = q; b = k; }
            }
            y = by;
            if (b < 0) break;
            on = b; dir = x >= X[b] ? 1 : -1;
            if ((dir > 0 && x >= W - r - TOL) || (dir < 0 && x <= r + TOL)) break;
        }
        double s = r + R[on], best = s, h = dir > 0 ? W - r - X[on] : X[on] - r, now = dir * (x - X[on]);
        int kind = 0, hit = -1;
        if (h <= best) { best = h; kind = 1; }
        if (Y[on] < r) { double q = s * s - (r - Y[on]) * (r - Y[on]); if (q >= 0 && sqrt(q) < best) { best = sqrt(q); kind = 2; } }
        for (int k = 0; k < n; k++) {
            if (k == on) continue;
            double dx = X[k] - X[on], dy = Y[k] - Y[on], g = dx * dx + dy * dy, b = r + R[k];
            if (g > (s + b) * (s + b) || g == 0) continue;
            double t = (s * s - b * b + g) / (2 * g), q = s * s / g - t * t;
            if (q < 0) q = 0;
            q = sqrt(q);
            for (int m = -1; m <= 1; m += 2) {
                double ex = t * dx - m * q * dy, ey = t * dy + m * q * dx, d = dir * ex;
                if (ey < -TOL || d < now - 1e-7 || d >= best) continue;
                /* 進むと重なりに入る接点だけ */
                double vx = dir * ey, vy = -dir * ex;
                if ((ex - dx) * vx + (ey - dy) * vy >= 0) continue;
                best = d; kind = 3; hit = k;
            }
        }
        double up = s * s - best * best;
        x = X[on] + dir * best; y = Y[on] + (up > 0 ? sqrt(up) : 0);
        if (kind == 1) { x = dir > 0 ? W - r : r; break; }
        if (kind == 2) { y = r; break; }
        if (kind == 0) { from = on; on = -1; continue; }
        if (dir * (X[hit] - x) > 0) break;
        on = hit;
    }
    X[n] = x; Y[n] = y;
}
void pack(const double *D, const double *U, int reps, int n, double W, int mode, double *X, double *Y, double *R) {
    int L[MOST];                                       /* まだ埋まっていない粒の番号 */
    for (int t = 0; t < reps; t++, D += n, U += n, X += n, Y += n) {
        double small = 1e300; int m = 0;
        for (int i = 0; i < n; i++) if (D[i] / 2 < small) small = D[i] / 2;
        for (int i = 0; i < n; L[m++] = i++) {
            double r = R[i] = D[i] / 2;
            if (mode == 0 && i % 8 == 0) {
                int c = 0;
                for (int k = 0; k < m; k++) if (still_open(L[k], small, W, i, X, Y, R)) L[c++] = L[k];
                m = c;
            }
            if (mode == 2) roll(r + U[i] * (W - 2 * r), r, W, i, X, Y, R);
            else if (i == 0) { X[0] = r + U[0] * (W - 2 * r); Y[0] = r; }
            else if (mode == 0) lowest(r, W, i, m, L, X, Y, R);
            else {
                double bx = 0, by = 1e300;
                for (int k = 0; k < DROPS; k++) {
                    roll(r + (k + 0.5) / DROPS * (W - 2 * r), r, W, i, X, Y, R);
                    if (Y[i] < by - TOL) { bx = X[i]; by = Y[i]; }
                }
                X[i] = bx; Y[i] = by;
            }
        }
    }
}
"""
_LIB = None


def fast_lib():
    """C を作って読み込む。gcc がなければ False"""
    global _LIB
    if _LIB is None:
        _LIB = False; gcc = shutil.which("gcc") or shutil.which("cc")
        if gcc:
            d = Path(tempfile.mkdtemp(prefix="grain_")); atexit.register(shutil.rmtree, d, True)
            (d / "p.c").write_text(C_SOURCE, encoding="utf-8")
            r = subprocess.run([gcc, "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(d / "p.so"), str(d / "p.c"), "-lm"])
            if r.returncode == 0:
                _LIB = ctypes.CDLL(str(d / "p.so"))
    return _LIB


# ---- 粒を置く（素朴な版：Python。答えは同じで、とても遅い） ----
def _free(x, y, r, W, P):
    return r - TOL <= x <= W - r + TOL and y >= r - TOL and all(
        (x - a) * (x - a) + (y - b) * (y - b) >= (r + c) * (r + c) - TOL for a, b, c in P)


def slow_lowest(r, W, P):
    """接して止まれる場所を全部挙げ、どの粒とも重ならないものから、いちばん低い所（同じ高さなら左）を選ぶ"""
    spots = [(r, r), (W - r, r)]
    for a, b, c in P:
        q = (r + c) * (r + c) - (r - b) * (r - b)
        if q >= 0:
            spots += [(a - math.sqrt(q), r), (a + math.sqrt(q), r)]
        for wall in (r, W - r):
            q = (r + c) * (r + c) - (wall - a) * (wall - a)
            if q >= 0:
                spots.append((wall, b + math.sqrt(q)))
    for i, (a, b, c) in enumerate(P):
        for e, f, h in P[i + 1:]:
            dx, dy, s, z = e - a, f - b, r + c, r + h; g = dx * dx + dy * dy
            if g > (s + z) * (s + z) or g == 0:
                continue
            t = (s * s - z * z + g) / (2 * g); q = math.sqrt(max(s * s / g - t * t, 0)) * (-1 if dx < 0 else 1)
            x = a + t * dx - q * dy
            if min(a, e) - TOL <= x <= max(a, e) + TOL:
                spots.append((x, b + t * dy + q * dx))
    ok = [s for s in spots if _free(*s, r, W, P)]
    low = min(y for _, y in ok)
    return min(s for s in ok if s[1] <= low + TOL)


def slow_roll(x, r, W, P):
    """上から落とし、触れた粒のふちを転がす。両側から支えられるか、壁・床に着いたら止まる"""
    y, on, off, side = 1e300, None, None, 0
    while True:
        if on is None:                                  # まっすぐ落ちて、次に触れる粒か床を探す
            low = r
            for p in P:
                q = (r + p[2]) * (r + p[2]) - (x - p[0]) * (x - p[0])
                if p is not off and q > 0 and low < p[1] + math.sqrt(q) <= y + TOL:
                    low, on = p[1] + math.sqrt(q), p
            y = low
            if on is None:
                return x, y
            side = 1 if x >= on[0] else -1
            if (side > 0 and x >= W - r - TOL) or (side < 0 and x <= r + TOL):
                return x, y
        a, b, c = on; s = r + c; far, end, hit = s, "横", None; now = side * (x - a)
        wall = W - r - a if side > 0 else a - r
        if wall <= far:
            far, end = wall, "壁"
        q = s * s - (r - b) * (r - b)
        if b < r and q >= 0 and math.sqrt(q) < far:
            far, end = math.sqrt(q), "床"
        for p in P:                                     # 転がる途中で、進むと重なる粒に触れる所
            dx, dy, z = p[0] - a, p[1] - b, r + p[2]; g = dx * dx + dy * dy
            if p is on or g > (s + z) * (s + z) or g == 0:
                continue
            t = (s * s - z * z + g) / (2 * g); q = math.sqrt(max(s * s / g - t * t, 0))
            for m in (-1, 1):
                ex, ey = t * dx - m * q * dy, t * dy + m * q * dx; d = side * ex
                if ey >= -TOL and now - 1e-7 <= d < far and (ex - dx) * side * ey - (ey - dy) * side * ex < 0:
                    far, end, hit = d, "粒", p
        x, y = a + side * far, b + math.sqrt(max(s * s - far * far, 0))
        if end == "壁":
            return (W - r if side > 0 else r), y
        if end == "床":
            return x, r
        if end == "横":
            off, on = on, None
        elif side * (hit[0] - x) > 0:
            return x, y
        else:
            on = hit


def pack_slow(D, U, W=WIDTH, mode=LOWEST):
    X, Y = np.empty_like(D), np.empty_like(D)
    for t in range(len(D)):
        P = []
        for d, u in zip(D[t].tolist(), U[t].tolist()):
            r = d / 2; x0 = r + u * (W - 2 * r)
            if mode == ROLL:
                x, y = slow_roll(x0, r, W, P)
            elif not P:
                x, y = x0, r
            elif mode == LOWEST:
                x, y = slow_lowest(r, W, P)
            else:
                x, y = 0, 1e300
                for k in range(DROPS):
                    s = slow_roll(r + (k + 0.5) / DROPS * (W - 2 * r), r, W, P)
                    x, y = s if s[1] < y - TOL else (x, y)
            P.append((x, y, r))
        X[t], Y[t] = [p[0] for p in P], [p[1] for p in P]
    return X, Y


def pack(D, U, W=WIDTH, mode=LOWEST):
    """粒の直径 D［回×粒］を順に置き、中心の横 X と高さ Y［回×粒］を返す。
    U は横の場所用の乱数（LOWEST と ABOVE では最初の1個だけ、ROLL では全部の粒の落とす場所に使う）"""
    D, U = np.ascontiguousarray(D, float), np.ascontiguousarray(U, float); lib = fast_lib()
    if mode == ROLL and (D == D[0, 0]).all():
        raise ValueError("そろった粒は、転がる途中でちょうど触れ合う所が多く、計算の丸めで行き先が決まるので、ROLL では使わない")
    if not lib:
        return pack_slow(D, U, float(W), mode)
    if D.shape[1] > 5000:
        raise ValueError("粒は5,000個まで")
    X, Y, R = np.empty_like(D), np.empty_like(D), np.empty(D.shape[1])
    p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.pack(p(D), p(U), D.shape[0], D.shape[1], ctypes.c_double(W), mode, p(X), p(Y), p(R))
    return X, Y


def worst_overlap(X, Y, D, W):
    """全部の粒どうし・壁・床で、いちばん大きい食い込み（0以下なら重なりなし）"""
    w = -1e300
    for x, y, r in zip(X, Y, D / 2):
        g = r[:, None] + r - np.hypot(x[:, None] - x, y[:, None] - y); np.fill_diagonal(g, -1e300)
        w = max(w, g.max(), (r - x).max(), (x + r - W).max(), (r - y).max())
    return float(w)


# ---- 数える ----
def top_height(Y, D):
    """いちばん高い粒のてっぺんの高さ（回ごと）"""
    return (Y + D / 2).max(1)


def area_below(Y, D, h):
    """高さ h（回ごと）より下にある粒の面積の合計（切られた粒は、切り口の下の分だけ）"""
    r = D / 2; t = np.clip((np.asarray(h)[:, None] - Y) / r, -1, 1)
    return (r * r * (math.pi / 2 + np.arcsin(t) + t * np.sqrt(1 - t * t))).sum(1)


def fill_share(Y, D, W=WIDTH, cut=CUT, floor=0.0):
    """占める割合（%、回ごと）：いちばん高い粒のてっぺんの floor〜cut 倍の高さで測る"""
    H = top_height(Y, D)
    return 100 * (area_below(Y, D, cut * H) - (area_below(Y, D, floor * H) if floor else 0)) / (W * (cut - floor) * H)


def level_height(X, Y, D, W=WIDTH, step=0.01):
    """上をならした高さ：横 step ごとに見た、いちばん上の粒の表面の高さの平均（粒のない所は床の0）"""
    g = (np.arange(int(round(W / step))) + 0.5) * step; out = np.empty(len(D))
    for t in range(len(D)):
        q = (D[t] / 2)[:, None] ** 2 - (g - X[t][:, None]) ** 2
        out[t] = np.where(q > 0, Y[t][:, None] + np.sqrt(np.maximum(q, 0)), 0).max(0).mean()
    return out


def side_cover(X, Y, D, W=WIDTH, cut=CUT, step=0.01):
    """横の場所ごとの占める割合［回×横の区切り］（0〜1）。高さは床から、てっぺんの cut 倍まで"""
    g = (np.arange(int(round(W / step))) + 0.5) * step; h = cut * top_height(Y, D); out = np.empty((len(D), len(g)))
    for t in range(len(D)):
        q = np.sqrt(np.maximum((D[t] / 2)[:, None] ** 2 - (g - X[t][:, None]) ** 2, 0)); y = Y[t][:, None]
        out[t] = (np.minimum(y + q, h[t]) - np.minimum(y - q, h[t])).sum(0) / h[t]
    return out


def count_in(Y, D, lid=LID):
    """高さ lid の容器に入る個数：順に置いて、初めてふちをはみ出した粒の手前まで"""
    over = Y + D / 2 > lid + TOL
    if not over.any(1).all():
        raise ValueError("粒が足りない回がある")
    return over.argmax(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    u, v, x = draws(grains=GRAINS); D = spread_size(u); X, Y = pack(D, x)
    g = {"first5_diameter": D[0, :5].tolist(), "first5_x": X[0, :5].tolist(), "first5_y": Y[0, :5].tolist(),
         "first_mixed": mixed_size(v)[0, :8].tolist(), "mean_diameter": float(D.mean()), "area_sum": float((math.pi / 4 * D ** 2).sum(1).mean()),
         "spread_top": float(top_height(Y, D).mean()), "spread_level": float(level_height(X, Y, D).mean()),
         "spread_fill_pct": float(fill_share(Y, D).mean()), "spread_fill_sway": float(fill_share(Y, D).std(ddof=1)),
         "spread_fill_top_pct": float(fill_share(Y, D, cut=1).mean()), "overlap_ok": bool(worst_overlap(X[:50], Y[:50], D[:50], WIDTH) < 1e-6)}
    A, B = pack(D, x, WIDTH, ROLL); g["roll_fill_pct"] = float(fill_share(B, D).mean())
    a, b = pack_slow(D[:2, :40], x[:2, :40]); g["slow_equal"] = bool(max(abs(a - X[:2, :40]).max(), abs(b - Y[:2, :40]).max()) < 1e-9)
    E = same_size(u); g["same_fill_pct"] = float(fill_share(pack(E, x)[1], E).mean())
    u, v, x = draws(grains=297); M = mixed_size(v); P, Q = pack(M, x); g["mixed_fill_pct"] = float(fill_share(Q, M).mean())
    for W in (3.5, 10.0):
        u, v, x = draws(grains=int(26 * W)); D = spread_size(u); g["w%g_fill_pct" % W] = float(fill_share(pack(D, x, W)[1], D, W).mean())
    u, v, x = draws(grains=160); D = spread_size(u); n = count_in(pack(D, x)[1], D)
    g["count_first5"] = n[:5].tolist(); g["count_mean"] = float(n.mean()); g["count_sway"] = float(n.std(ddof=1))
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
