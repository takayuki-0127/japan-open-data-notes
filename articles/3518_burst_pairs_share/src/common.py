"""共通：フォント・保存先・同じ写真探しの共通の場（場の種3513）"""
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



# ---------------- 共通の場（場の種3513） ----------------
# 写真を64個の0と1の印に縮め、2枚の印の違いの数で「同じ写真か」を決める架空の場。写真そのものは作らない。
# 印の元になる数（左右対称の山の形）を64個作り、0より大きければ1、そうでなければ0とする。
FIELD_SEED = 3513
RUNS = 20                      # くり返し（1回＝写真の集まり1つ）
PHOTOS = 4000                  # 1回の写真の枚数
BITS = 64                      # 印の数
SHARE = 0.6                    # 似た構図の組に入る写真の割合
PER_GROUP = 12                 # 似た構図の組1つあたりの平均の枚数
SIZE_SD = 0.7                  # 組の大きさの散らばり（対数の標準偏差）
NEAR = (0.2, 0.6)              # 同じ組の写真どうしの、元の数の近さ（組ごとに、この間で均しく決まる）
POWERS = (0.2, 0.3, 0.5)       # 直しの強さ（弱い・中くらい・強い）：元の数に足すずれの大きさ
POWER_SD = 0.4                 # 同じ強さでも1枚ごとに効き方が違う分（対数の標準偏差）
LINES = (4, 8, 12, 16)         # 同じとみなす線（違いがこの数以内なら同じ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数6桁にしたもの
    "run1_first3_ones": [33, 33, 39],
    "run1_first3_group": [-1, 39, 165],
    "run1_edits": 7971,
    "run1_first5_differ": [7, 7, 6, 3, 5],
    "run1_pairs_16": 1371,
    "mean_edits": 7997.1,
    "mean_in_group": 0.601863,
    "mean_differ_pairs": 31.975214,
    "mean_differ_edits": 6.816977,
    "pairs_4": 0.05,
    "found_4": 0.33584,
    "pairs_8": 2.65,
    "found_8": 0.704171,
    "pairs_12": 117.5,
    "found_12": 0.897662,
    "pairs_16": 1657.6,
    "found_16": 0.972682,
    "found_8_weak": 0.931502,
    "found_8_middle": 0.769204,
    "found_8_strong": 0.413386,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 幅の付け方（写真の集まり1つ＝1回を単位にする） ----
_T = {3: 4.303, 5: 2.776, 10: 2.262, 20: 2.093, 40: 2.023, 100: 1.984}     # 回数が少ない分だけ広くとる倍数


def mean_band(v):
    """1回ごとの値の列 v の平均と幅"""
    v = np.asarray(v, float); m = v.mean(); h = _T.get(len(v), 1.96) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def gap_band(a, b):
    """同じ回から出した2つの値の差 a−b の平均と幅"""
    return mean_band(np.asarray(a, float) - np.asarray(b, float))


def ratio_band(a, b):
    """平均どうしの割り算 a÷b と幅（同じ回から出した2つの値）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = _T.get(len(a), 1.96) * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 写真を作る ----
def pack(X):
    """元の数の表［枚×印の数］→ 印（64個ずつ1つの整数にまとめる）［枚×(印の数÷64)］"""
    return np.ascontiguousarray(np.packbits(X > 0, axis=1)).view(np.uint64)


def make_photos(run=0, seed=FIELD_SEED, photos=PHOTOS, bits=BITS, share=SHARE, near=NEAR, per_group=PER_GROUP, size_sd=SIZE_SD, who=0):
    """写真の集まりを1つ作る。返り値：X［枚×印の数］（印の元の数）、group（似た構図の組の番号。入らない写真は−1）。
    who：印の種類（0＝主の印。別の種類の印を作るときに変える）"""
    R = lambda k: np.random.default_rng([seed, run, who, k])
    many = max(int(photos * share / per_group + 0.5), 1)
    size = np.exp(size_sd * R(0).standard_normal(many)); lo, hi = near
    close = lo + (hi - lo) * R(1).random(many)
    u = R(2).random((photos, 2))
    group = np.where(u[:, 0] < share, np.minimum(np.searchsorted(np.cumsum(size) / size.sum(), u[:, 1], side="right"), many - 1), -1)
    X = R(3).standard_normal((photos, bits), dtype=np.float32)
    middle = R(4).standard_normal((many, bits), dtype=np.float32)
    a = np.where(group >= 0, close[group], 0.0).astype(np.float32)[:, None]
    X = np.sqrt(1 - a) * X + np.sqrt(a) * middle[group]
    return X, group


def make_edits(X, run=0, seed=FIELD_SEED, powers=POWERS, power_sd=POWER_SD, who=0):
    """直した写真を作る。もとの1枚ごとに1〜3枚（同じ割合）、強さは1枚ごとに3段から同じ割合。
    返り値：Y（直した写真の元の数）、src（もとの写真の番号）、level（強さ0・1・2）、s（1枚ごとのずれの大きさ）"""
    R = lambda k: np.random.default_rng([seed, run, who, k])
    src = np.repeat(np.arange(len(X)), R(5).integers(1, 4, len(X)))
    level = R(6).integers(0, 3, len(src))
    s = np.asarray(powers)[level] * np.exp(power_sd * R(7).standard_normal(len(src)))
    Y = X[src] + s[:, None].astype(np.float32) * R(8).standard_normal((len(src), X.shape[1]), dtype=np.float32)
    return Y, src, level, s


# ---- 比べる ----
def differ(A, B):
    """同じ行どうしの印の違いの数"""
    return np.bitwise_count(A ^ B).sum(axis=1).astype(np.int64)


def _blocks(A, B, step):
    for i in range(0, len(A), step):
        d = np.bitwise_count(A[i:i + step, None, 0] ^ B[None, :, 0])
        if A.shape[1] > 1:
            d = d.astype(np.uint16)
            for w in range(1, A.shape[1]):
                d += np.bitwise_count(A[i:i + step, None, w] ^ B[None, :, w])
        yield i, d


def pair_counts(A, step=250):
    """A の中の全部の組（i＜j）の、違いの数ごとの組の数［0〜印の数］"""
    top = A.shape[1] * 64; h = np.zeros(top + 1, np.int64)
    for i, d in _blocks(A, A, step):
        h += np.bincount(d.ravel(), minlength=top + 1)
    h[0] -= len(A)                       # 自分どうしを除く
    return h // 2


def near_pairs(A, line, step=250):
    """違いが line 以内の組（i＜j）：i・j・違いの数"""
    I, J, D = [], [], []
    for i, d in _blocks(A, A, step):
        a, b = np.nonzero(d <= line); k = a + i < b
        I.append(a[k] + i); J.append(b[k]); D.append(d[a[k], b[k]].astype(np.int64))
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def clusters(n, i, j):
    """つながった写真を1つのまとまりにする。返り値：まとまりごとの枚数（多い順。1枚だけも入れる）"""
    top = np.arange(n)
    while True:                          # つながった先のいちばん小さい番号を配り合い、動かなくなるまでくり返す
        new = top.copy(); np.minimum.at(new, i, top[j]); np.minimum.at(new, j, top[i]); new = new[new]
        if np.array_equal(new, top):
            break
        top = new
    return np.sort(np.bincount(top)[np.unique(top)])[::-1]


def chance(line, bits=BITS, p=0.5):
    """（式）印の1個ずつが割合 p で違うとき、違いが line 以内になる割合"""
    from math import comb
    return float(sum(comb(bits, k) * p ** k * (1 - p) ** (bits - k) for k in range(line + 1)))


# ---- 確かめの値 ----
def field_run(run=0, seed=FIELD_SEED, **kw):
    """1回分の主な数：違いの数ごとの別の写真の組の数 h、直した写真ともとの写真の違いの数 d、強さ level、もとの番号 src"""
    X, group = make_photos(run, seed, **kw); A = pack(X)
    Y, src, level, s = make_edits(X, run, seed)
    return {"h": pair_counts(A), "d": differ(pack(Y), A[src]), "level": level, "src": src, "group": group, "A": A}


def field_check():
    F = [field_run(r) for r in range(RUNS)]; f = F[0]; got = {}
    got["run1_first3_ones"] = [int(v) for v in np.bitwise_count(f["A"][:3, 0])]
    got["run1_first3_group"] = [int(v) for v in f["group"][:3]]
    got["run1_edits"] = int(len(f["d"]))
    got["run1_first5_differ"] = [int(v) for v in f["d"][:5]]
    got["run1_pairs_16"] = int(f["h"][:17].sum())
    got["mean_edits"] = float(np.mean([len(x["d"]) for x in F]))
    got["mean_in_group"] = float(np.mean([(x["group"] >= 0).mean() for x in F]))
    got["mean_differ_pairs"] = float(np.mean([(x["h"] * np.arange(BITS + 1)).sum() / x["h"].sum() for x in F]))
    got["mean_differ_edits"] = float(np.mean([x["d"].mean() for x in F]))
    for L in LINES:
        got[f"pairs_{L}"] = float(np.mean([x["h"][:L + 1].sum() for x in F]))
        got[f"found_{L}"] = float(np.mean([(x["d"] <= L).mean() for x in F]))
    for k, w in enumerate(("weak", "middle", "strong")):
        got[f"found_8_{w}"] = float(np.mean([(x["d"][x["level"] == k] <= 8).mean() for x in F]))
    return got


def rounded(got, nd=6):
    return {k: round_half_up(v, nd) if isinstance(v, float) else v for k, v in got.items()}
