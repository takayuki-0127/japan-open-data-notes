"""共通：フォント・保存先・曲がった線の共通の場（場の種3201）"""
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
PURPLE, BROWN, PINK = "#7b5ea7", "#8a5a2b", "#c2408c"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3201） ----------------
# 架空の線2,000本。両端は1,000離れていて、まっすぐな線の真ん中を横へずらし、できた2本の線分の真ん中をまたずらす、を11段くり返す。
# 横のずれ＝その線分の長さ×曲がりの強さ0.22×（平均0・標準偏差1の左右対称の山の形の乱数）。1本は2,049個の点を結んだ折れ線になる。
FIELD_SEED = 3201
LINES = 2000                             # 線の本数（どの測り方でも同じ線を使う）
SPAN = 1000.0                            # 両端のまっすぐの距離
LEVELS = 11                              # 曲がりを重ねる段の数
STRENGTH = 0.22                          # 曲がりの強さ（主）
WEAK = 0.12                              # 弱い線の曲がりの強さ
FADE = 0.85                              # 確かめ用：1段細かくなるごとに、曲がりの強さをこの倍にする
RULERS = (100, 50, 20, 10, 5)            # 物差しの長さ
KEEP = 206                               # 10分の1に間引いたときに残す点の数（両端を入れる）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "line1_middle": [500.0, 115.6842],
    "line1_point1": [0.4048, 1.0599],
    "line1_true": 2504.0042,
    "true_mean": 2493.566,
    "true_sd": 372.394,
    "step_mean": 1.2176,
    "r100_line1_count": 13,
    "r100_line1_rest": 6.4388,
    "r100_mean": 1299.721,
    "r50_line1_count": 27,
    "r50_line1_rest": 40.0441,
    "r50_mean": 1420.4605,
    "r20_line1_count": 80,
    "r20_line1_rest": 7.0055,
    "r20_mean": 1599.0074,
    "r10_line1_count": 177,
    "r10_line1_rest": 9.4254,
    "r10_mean": 1753.6618,
    "r5_line1_count": 387,
    "r5_line1_rest": 1.1733,
    "r5_mean": 1922.2342,
    "even_points": 206,
    "even_mean": 1803.396,
    "big_mean_first250": 2104.4016,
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


def ratio_band(a, b):
    """線ごとの値 a・b の、合計どうしの割り算（%にはしない）と幅。線1本を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ線での2つの割合の差 a÷b − c÷d と幅。線ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """線ごとの値の列 cols の平均から fn で出す値と、線を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_lines(seed=FIELD_SEED, lines=LINES, levels=LEVELS, strength=STRENGTH, fade=1.0):
    """線の点の場所［線×点×2］。k 段目（0から）の乱数は default_rng([seed, k]) から［線×2のk乗］で引く"""
    X = np.zeros((lines, 2, 2)); X[:, 1, 0] = SPAN
    for k in range(levels):
        z = np.random.default_rng([seed, k]).standard_normal((lines, 2 ** k))
        d = X[:, 1:] - X[:, :-1]
        mid = X[:, :-1] + d / 2 + (strength * fade ** k * z)[..., None] * np.stack([-d[..., 1], d[..., 0]], -1)
        Y = np.empty((lines, 2 ** (k + 1) + 1, 2)); Y[:, ::2] = X; Y[:, 1::2] = mid; X = Y
    return X


# ---- 測り方 ----
def length(X):
    """点を順に結んだ長さ（線ごと）"""
    return np.hypot(*np.moveaxis(np.diff(X, axis=1), 2, 0)).sum(1)


def walk(X, r, points=False):
    """物差し r を線の始まりから順に当てる。次の端は、今の端からまっすぐ r 離れる所へ、線に沿って初めて着く点（点と点の間でもよい）。
    返すのは、当てた回数と、最後の端から線の終わりまでの余り（まっすぐの距離、r より短い）。points=True なら端の場所も返す"""
    N, n, _ = X.shape; row = np.arange(N); c = X[:, 0].copy(); i = np.ones(N, np.int64)
    cnt = np.zeros(N, np.int64); rec = [(row.copy(), c.copy())]; go = np.arange(N)
    while len(go):
        p = X[go, i[go]]; v = p - c[go]; far = (v * v).sum(1) >= r * r
        i[go[~far]] += 1
        g = go[far]
        if len(g):
            b = X[g, i[g]]; a = X[g, i[g] - 1]; u = b - a; w = a - c[g]
            A = (u * u).sum(1); B = (w * u).sum(1); C = (w * w).sum(1) - r * r
            t = (-B + np.sqrt(np.maximum(B * B - A * C, 0))) / A
            c[g] = a + np.clip(t, 0, 1)[:, None] * u; cnt[g] += 1
            if points:
                rec.append((g, c[g].copy()))
        go = go[i[go] < n]
    rest = np.hypot(*(X[:, -1] - c).T)
    if not points:
        return cnt, rest
    P = np.repeat(X[:, -1][:, None], cnt.max() + 2, 1); at = np.zeros(N, np.int64)   # 余った所は線の終わりで埋める
    for g, q in rec:
        P[g, at[g]] = q; at[g] += 1
    return cnt, rest, P


def ruler(X, r):
    """物差し r で測った長さ（線ごと）＝当てた回数×r＋終わりの余り"""
    cnt, rest = walk(X, r)
    return cnt * float(r) + rest


# ---- 間引き ----
def even_keep(n, step=10):
    """step 個に1個残す点の番号（両端は必ず残す）"""
    k = np.arange(0, n, step)
    return k if k[-1] == n - 1 else np.append(k, n - 1)


def off_chord(P, A, B):
    """点 P から、A と B を結ぶ線分までの距離"""
    u = B - A; L = (u * u).sum(-1); t = np.clip(((P - A) * u).sum(-1) / np.where(L > 0, L, 1), 0, 1)
    return np.hypot(*np.moveaxis(P - A - t[..., None] * u, -1, 0))


def big_order(X):
    """離れの大きい点から選ぶ順。両端を結び、いちばん離れた点で2つに分ける、を全部の点がなくなるまでくり返す。
    点の大きさ＝自分の離れと、分ける前の区間の点の大きさの、小さい方。大きい順（同じなら先に分けた方）の点の番号［線×点−2］"""
    N, n, _ = X.shape; out = np.empty((N, n - 2), np.int64)
    for s in range(0, N, 250):
        Y = X[s:s + 250]; m = len(Y); F = Y.reshape(-1, 2); size = np.full(m * n, np.inf); depth = np.zeros(m * n)
        a = np.arange(m) * n; b = a + n - 1; top = np.full(m, np.inf); d = 0
        while len(a):
            d += 1; k = b - a - 1; st = np.cumsum(k) - k; seg = np.repeat(np.arange(len(a)), k)
            j = np.arange(k.sum()) - st[seg] + a[seg] + 1
            h = off_chord(F[j], F[a[seg]], F[b[seg]]); mx = np.maximum.reduceat(h, st)
            hit = np.flatnonzero(h == mx[seg]); hit = hit[np.unique(seg[hit], return_index=True)[1]]
            p = j[hit]; val = np.minimum(mx, top); size[p] = val; depth[p] = d
            a, b, top = np.concatenate([a, p]), np.concatenate([p, b]), np.concatenate([val, val])
            ok = b - a > 1; a, b, top = a[ok], b[ok], top[ok]
        S = size.reshape(m, n)[:, 1:-1]; D = depth.reshape(m, n)[:, 1:-1]
        out[s:s + 250] = np.lexsort((D, -S), axis=1) + 1
    return out


def big_keep(X, keep=KEEP, order=None):
    """離れの大きい点を、両端を入れて keep 個残すときの点の番号［線×keep］（線に沿った順）"""
    o = big_order(X) if order is None else order; N, n, _ = X.shape
    return np.sort(np.concatenate([np.zeros((N, 1), np.int64), o[:, :keep - 2], np.full((N, 1), n - 1)], 1), 1)


def pick(X, idx):
    """番号 idx の点だけ残した線（idx は全部の線で同じ［点］か、線ごと［線×点］）"""
    return X[:, idx] if idx.ndim == 1 else np.take_along_axis(X, idx[..., None], 1)


def farthest(X, idx):
    """間引いた線から元の点がいちばん離れる距離（線ごと）。元の点から、その点をはさむ残した2点を結ぶ線分まで"""
    N, n, _ = X.shape; idx = np.broadcast_to(idx, (N, idx.shape[-1])); on = np.zeros((N, n), np.int64)
    np.put_along_axis(on, idx, 1, 1); g = np.minimum(np.cumsum(on, 1) - 1, idx.shape[1] - 2)
    A = pick(X, np.take_along_axis(idx, g, 1)); B = pick(X, np.take_along_axis(idx, g + 1, 1))
    return off_chord(X, A, B).max(1)


# ---- 式 ----
def growth_formula(strength, long, short):
    """曲がりを同じ割合で重ねた線の、物差しを long から short に縮めたときの伸び（倍）の近い式。
    1段で長さが g 倍、線分の長さが g÷2 倍になるとして、long から short までの段の数だけ g を掛ける"""
    z = (np.arange(-80000, 80000) + 0.5) / 10000; p = np.exp(-z * z / 2)
    g = float((np.sqrt(1 + 4 * strength ** 2 * z * z) * p).sum() / p.sum())
    return g, g ** (np.log(long / short) / np.log(2 / g))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    X = make_lines(); T = length(X)
    g = {"line1_middle": X[0, 1024].tolist(), "line1_point1": X[0, 1].tolist(), "line1_true": float(T[0]),
         "true_mean": float(T.mean()), "true_sd": float(T.std(ddof=1)), "step_mean": float(T.mean() / (X.shape[1] - 1))}
    for r in RULERS:
        c, e = walk(X, r)
        g["r%d_line1_count" % r] = int(c[0]); g["r%d_line1_rest" % r] = float(e[0])
        g["r%d_mean" % r] = float((c * float(r) + e).mean())
    k = even_keep(X.shape[1]); g["even_points"] = len(k); g["even_mean"] = float(length(pick(X, k)).mean())
    g["big_mean_first250"] = float(length(pick(X[:250], big_keep(X[:250]))).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
