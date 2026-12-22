"""共通：フォント・保存先・出土品の並べ方の共通の場（場の種3093）"""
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


# ---------------- 共通の場（場の種3093） ----------------
# 架空の30か所に本当の年（0が古く100が新しい）を置き、8つの型のはやりすたりから、出た物の型を1個ずつ決める。
# 型の割合だけから場所を1列に並べ、本当の古い順と比べる。場所の番号は本当の古い順（1がいちばん古い）。
FIELD_SEED = 3093
RUNS = 5000                              # くり返し（場所の年から毎回やり直す）
SITES = 30                               # 場所の数
SPAN = 100.0                             # 年の幅
TYPES = 8                                # 型の数
LENGTH = 40.0                            # 型のはやる長さ（はやりの山の標準偏差、年）
LENGTHS = (18.0, 40.0, 60.0)             # 短い・ふつう・長い
FINDS = (10, 30, 100)                    # 1か所で出た数
BLOCK = 100                              # 物の乱数は100個ずつ引く

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first3_year": [1.9286, 5.8234, 6.6446],
    "mean_year": 50.0492,
    "run1_site1_share": [0.2428, 0.2318, 0.1947, 0.144, 0.0938, 0.0537, 0.0271, 0.012],
    "corr_n10": 0.8122,
    "run1_site1_n30": [5, 7, 7, 3, 3, 4, 1, 0],
    "run1_all_n30": [83, 115, 126, 129, 119, 129, 112, 87],
    "run1_place_n30_first10": [1, 5, 6, 4, 2, 8, 13, 10, 17, 11],
    "run1_corr_n30": 0.8794,
    "mean_shift_n30": 2.5381,
    "corr_n30": 0.9247,
    "corr_n100": 0.9704,
    "corr_no_noise": 1.0,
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
def make_field(seed=FIELD_SEED, runs=RUNS, sites=SITES):
    """t 場所の本当の年［回×場所］（古い順に並べてある）、key 並びの値が同じ場所どうしの順を決めるでたらめな値"""
    t = np.sort(np.random.default_rng([seed, 0]).random((runs, sites)) * SPAN, 1)
    return {"seed": seed, "t": t, "key": np.random.default_rng([seed, 2]).random((runs, sites))}


def peaks(k=TYPES, lo=0.0, hi=SPAN):
    """型のはやりの山の真ん中の年。lo から hi まで等しい間隔"""
    return np.linspace(lo, hi, k)


def type_share(t, center=None, length=LENGTH, weight=1.0):
    """年 t の場所で、出る物が各型になる割合［回×場所×型］。はやりの強さ＝weight×左右対称の山の形、を足して1にそろえる"""
    c = peaks() if center is None else np.asarray(center, float)
    a = weight * np.exp(-0.5 * ((t[:, :, None] - c) / length) ** 2)
    return a / a.sum(2, keepdims=True)


def draw_types(F, share, n):
    """1か所で n 個（整数か、回×場所の表）出したときの型ごとの数［回×場所×型］。
    物の0〜1の値は100個ずつ引くので、n を増やしても先に出た物は同じまま"""
    cum = np.cumsum(share, 2).astype(np.float32); cum[:, :, -1] = 2.0
    n = np.broadcast_to(np.asarray(n), share.shape[:2]); below = np.zeros(share.shape, np.int64)
    for b in range(-(-int(n.max()) // BLOCK)):
        w = min(BLOCK, int(n.max()) - b * BLOCK)
        u = np.random.default_rng([F["seed"], 1, b]).random(share.shape[:2] + (BLOCK,), dtype=np.float32)[:, :, :w]
        u = np.where(np.arange(w) + b * BLOCK < n[:, :, None], u, 9.0)
        for k in range(share.shape[2]):
            below[:, :, k] += (u < cum[:, :, k, None]).sum(2)
    return np.diff(below, axis=2, prepend=0)


# ---- 並べ方 ----
def axis_score(X):
    """型の数の表（割合の表でもよい）から、いちばん大きい違いの軸を1本取り出した場所ごとの値。
    出た数の合計から見込む数との差を、見込む数の平方根で割った表を使う"""
    P = np.asarray(X, float); P = P / P.sum((1, 2), keepdims=True)
    r, c = P.sum(2, keepdims=True), P.sum(1, keepdims=True); e = r * c
    S = np.where(e > 0, (P - e) / np.sqrt(np.where(e > 0, e, 1)), 0.0)
    v = np.linalg.eigh(np.einsum("rik,ril->rkl", S, S))[1][:, :, -1]
    return np.einsum("rik,rk->ri", S, v) / np.sqrt(r[:, :, 0])


def to_place(score, key):
    """値の小さい順の番（1から）。小数9桁まで同じ値の場所どうしは key の順"""
    o = np.lexsort((key, np.round(score, 9) + 0.0), axis=1); pos = np.empty_like(o)
    np.put_along_axis(pos, o, np.broadcast_to(np.arange(1, o.shape[1] + 1), o.shape), 1)
    return pos


def rank_corr(pos):
    """並べた番と本当の番（1から古い順）の、順位どうしの相関［回］"""
    s = pos.shape[1]; d = pos - np.arange(1, s + 1)
    return 1 - 6 * (d ** 2).sum(1) / (s * (s ** 2 - 1))


def turn(pos):
    """並びの向きを、本当の順との相関が0以上になるほうへそろえる"""
    return np.where(rank_corr(pos)[:, None] < 0, pos.shape[1] + 1 - pos, pos)


def arrange(F, X):
    """型の数の表 X から場所を並べ、向きをそろえた番［回×場所］"""
    return turn(to_place(axis_score(X), F["key"]))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field(); p = type_share(F["t"]); g = {}
    g["run1_first3_year"] = [float(x) for x in F["t"][0, :3]]
    g["mean_year"] = float(F["t"].mean())
    g["run1_site1_share"] = [float(x) for x in p[0, 0]]
    for n in FINDS:
        X = draw_types(F, p, n); q = arrange(F, X); c = rank_corr(q)
        if n == 30:
            g["run1_site1_n30"] = [int(x) for x in X[0, 0]]; g["run1_all_n30"] = [int(x) for x in X[0].sum(0)]
            g["run1_place_n30_first10"] = [int(x) for x in q[0, :10]]; g["run1_corr_n30"] = float(c[0])
            g["mean_shift_n30"] = float(np.abs(q - np.arange(1, SITES + 1)).mean())
        g["corr_n%d" % n] = float(c.mean())
    g["corr_no_noise"] = float(rank_corr(arrange(F, p)).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
