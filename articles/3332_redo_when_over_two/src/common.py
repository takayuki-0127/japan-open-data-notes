"""共通：フォント・保存先・羽根の並べ順の共通の場（場の種3321）"""
from pathlib import Path
import logging, math, warnings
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


# ---------------- 共通の場（場の種3321） ----------------
# 重さの少しずつ違う架空の羽根を、円の上に等しい間隔で付ける。1か所目を角度0とし、番号の順に角度が増える。
# かたより＝重さの長さの矢印を、その羽根の向きに置いて全部足した大きさ。重さと同じ目盛りで書く（1枚の散らばりを1とする）。
FIELD_SEED = 3321
SETS = 20000                             # 組の数（どの付け方でも同じ羽根を使う）
MOST = 48                                # 引いておく羽根の枚数（24枚の組は頭の24枚）
BLADES = 24
MEAN, SD = 100.0, 1.0
TRIES = 2000                             # 入れかえを試す回数（ほぼ0にした並び）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first5_blade": [100.2393, 101.2643, 100.0491, 98.3981, 99.008],
    "mean_blade": 100.0004,
    "sd_blade": 0.9986,
    "first3_mixed": [6.6095, 3.8015, 1.363],
    "mixed_6": 2.1768,
    "mixed_24": 4.3455,
    "mixed_48": 6.1214,
    "first_set_alike_first4": [101.5071, 101.3979, 100.0491, 98.3981],
    "alike_24": 0.8931,
    "heavy_first_24": 1.189,
    "alike3_24": 1.127,
    "alike4_24": 1.3296,
    "first_set_swapped_order": [4, 5, 6, 3, 16, 18, 10, 7, 13, 8, 23, 0, 22, 9, 14, 15, 17, 2, 1, 20, 21, 19, 12, 11],
    "swapped_24": 0.0142,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """組ごとの値 a・b の、平均どうしの割り算と幅。同じ組で対にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def make_blades(seed=FIELD_SEED, sets=SETS, shape="hill"):
    """羽根の重さ［組×48］。shape：hill＝左右対称の山、flat＝均しい、tail＝重い側に長い（どれも平均100・散らばり1）"""
    if shape == "hill":
        return np.random.default_rng([seed, 0]).normal(MEAN, SD, (sets, MOST))
    u = np.random.default_rng([seed, 4]).random((sets, MOST))
    return MEAN + SD * ((u - 0.5) * math.sqrt(12) if shape == "flat" else -np.log1p(-u) - 1)


def seats(n=BLADES):
    """n か所の向き（複素数）"""
    return np.exp(2j * np.pi * np.arange(n) / n)


def offset(P):
    """かたより［組］。P は［組×付ける場所］の重さ"""
    e = seats(P.shape[1]); return np.hypot(P @ e.real, P @ e.imag)


# ---- 付け方（どれも［組×付ける場所］の重さを返す） ----
def alike_groups(W, size=2, seed=FIELD_SEED, by=None):
    """重さの順に size 枚ずつ組にし、組の中は等しい間隔（2枚なら向かい合わせ）に付ける。
    組を付ける場所も、組の中のどれをどこに付けるかも、でたらめに決める。by は順を決める重さ（測った重さなど）"""
    S, n = W.shape; m = n // size; o = np.argsort(W if by is None else by, 1)
    where = np.argsort(np.random.default_rng([seed, 1]).random((S, MOST))[:, :m], 1)
    mix = np.argsort(np.random.default_rng([seed, 2]).random((S, MOST))[:, :n].reshape(S, m, size), 2)
    G = np.take_along_axis(np.take_along_axis(W, o, 1).reshape(S, m, size), mix, 2)
    P = np.empty_like(W); r = np.arange(S)[:, None]
    for k in range(size):
        P[r, where + k * m] = G[:, :, k]
    return P


def heavy_first(W, axes=None, flip=False):
    """重い順に2枚ずつ、向かい合わせの位置へ振っていく。1番目を1か所目、2番目をその向かい、3番目を2か所目、4番目をその向かい…。
    axes は組を付ける場所の順（決めなければ隣へ順に）。
    flip=False なら重い方をいつも若い番号の側に、True なら1組ごとに逆の側に付ける"""
    S, n = W.shape; m = n // 2; D = -np.sort(-W, 1); P = np.empty_like(W)
    for k, a in enumerate(range(m) if axes is None else axes):
        up = a + m * (flip and k % 2); P[:, up] = D[:, 2 * k]; P[:, (up + m) % n] = D[:, 2 * k + 1]
    return P


def swap_down(W, seed=FIELD_SEED, tries=TRIES):
    """でたらめに選んだ2枚を入れかえてみて、かたよりが小さくなるときだけ入れかえることを tries 回くり返す。
    戻り値：並び（場所ごとの、もとの羽根の番号）［組×場所］と、終わりのかたより［組］"""
    S, n = W.shape; e = seats(n); P = W.copy(); who = np.tile(np.arange(n, dtype=np.uint8), (S, 1)); r = np.arange(S)
    R = P @ e; g = np.random.default_rng([seed, 3])
    for _ in range(tries):
        i = g.integers(0, n, S); j = (i + g.integers(1, n, S)) % n
        a, b = P[r, i], P[r, j]; Q = R + (b - a) * (e[i] - e[j])
        ok = np.flatnonzero(Q.real ** 2 + Q.imag ** 2 < R.real ** 2 + R.imag ** 2)
        x, y = i[ok], j[ok]; P[ok, x], P[ok, y] = b[ok], a[ok]
        t = who[ok, x].copy(); who[ok, x] = who[ok, y]; who[ok, y] = t; R[ok] = Q[ok]
    return who, offset(P)


def seat_by(W, who):
    """並び who のとおりに、重さ W を場所の順に並べる"""
    return np.take_along_axis(W, who.astype(np.int64), 1)


# ---- 式 ----
def mixed_formula(n=BLADES, sd=SD):
    """でたらめに付けたときのかたよりの平均（重さが左右対称の山の形のとき）＝散らばり×√(円周率×枚数÷4)"""
    return sd * math.sqrt(math.pi * n / 4)


def over_formula(line, n=BLADES, sd=SD):
    """でたらめに付けたとき、かたよりが line を超える割合（%）"""
    return 100 * math.exp(-line ** 2 / (n * sd ** 2))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    W = make_blades(); A = W[:, :BLADES]; who, left = swap_down(A)
    P, H = alike_groups(A), heavy_first(A)
    return {"first5_blade": W[0, :5].tolist(), "mean_blade": float(A.mean()), "sd_blade": float(A.std()),
            "first3_mixed": offset(A)[:3].tolist(), "mixed_6": float(offset(W[:, :6]).mean()),
            "mixed_24": float(offset(A).mean()), "mixed_48": float(offset(W).mean()),
            "first_set_alike_first4": P[0, :4].tolist(), "alike_24": float(offset(P).mean()),
            "heavy_first_24": float(offset(H).mean()), "alike3_24": float(offset(alike_groups(A, 3)).mean()),
            "alike4_24": float(offset(alike_groups(A, 4)).mean()),
            "first_set_swapped_order": who[0].tolist(), "swapped_24": float(left.mean())}


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
