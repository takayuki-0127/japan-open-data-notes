"""共通：フォント・保存先・塗りの重ね幅の共通の場（場の種3261）"""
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


# ---------------- 共通の場（場の種3261） ----------------
# 1,000×1,000の架空の面を、幅100の帯を同じ向きに並べて塗る。帯は横に並び、1本の帯の中では縦に厚さが変わらない。
# 帯の間隔（送りの幅）＝100×（1−重ね幅）。1本に付ける量は、間隔がどれでも面の平均の厚さが目標（＝1）になるように決める。
# 帯は面の端の外まで並べる。面の端と帯の位置の関係は、面ごとにでたらめに変える。
FIELD_SEED = 3261
FACES = 10000                            # 面の数（どの重ね幅・どのぶれでも同じ乱数を使う）
SIZE = 1000                              # 面の1辺
BAND = 100                               # 帯の幅
KMAX = 72                                # 1回塗りあたりに引いておく帯の本数
LEFT = 120                               # 面の左の外に取っておく広さ
XS = np.arange(SIZE) + 0.5               # 厚さを数える点（間隔1）
P25, P50, P67 = 75.0, 50.0, 100.0 / 3    # 重ね幅25%・50%・67%（3分の2）の、帯の間隔
SHAKE = 5.0                              # 手のぶれ（帯の真ん中の位置の標準偏差）
LINE = 0.8                               # 薄い所の線（目標の8割）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first3_phase": [0.0947, 0.0473, 0.3579],
    "first3_z": [2.7618, -0.6083, 1.2353],
    "first3_z_second": [1.606, 1.0388, -1.1486],
    "first3_v": [-0.5543, 2.1689, -0.6704],
    "mean_z": -0.0001,
    "face1_first3": [1.1138, 1.1282, 1.1414],
    "o25_shake0_mean": 100.0012,
    "o25_shake0_swing": 8.5011,
    "o25_shake0_thin": 0.0,
    "o25_shake0_lowest": 84.9259,
    "o25_shake5_mean": 100.0024,
    "o25_shake5_swing": 15.8074,
    "o25_shake5_thin": 11.2852,
    "o25_shake5_lowest": 50.0195,
    "o25_shake10_mean": 100.0041,
    "o25_shake10_swing": 26.9265,
    "o25_shake10_thin": 18.1873,
    "o25_shake10_lowest": 13.8928,
    "o50_shake0_mean": 100.0,
    "o50_shake0_swing": 11.1804,
    "o50_shake0_thin": 6.904,
    "o50_shake0_lowest": 75.7425,
    "o50_shake5_mean": 99.9982,
    "o50_shake5_swing": 14.5634,
    "o50_shake5_thin": 11.807,
    "o50_shake5_lowest": 69.4219,
    "o50_shake10_mean": 99.995,
    "o50_shake10_swing": 22.1153,
    "o50_shake10_thin": 22.5541,
    "o50_shake10_lowest": 52.2194,
    "o67_shake0_mean": 100.0,
    "o67_shake0_swing": 4.969,
    "o67_shake0_thin": 0.0,
    "o67_shake0_lowest": 89.0554,
    "o67_shake5_mean": 99.9982,
    "o67_shake5_swing": 9.9133,
    "o67_shake5_thin": 1.7599,
    "o67_shake5_lowest": 76.0738,
    "o67_shake10_mean": 99.9968,
    "o67_shake10_swing": 17.6669,
    "o67_shake10_thin": 12.4851,
    "o67_shake10_lowest": 55.8938,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 幅の付け方（どれも面1つを1つの単位にする） ----
def mean_band(v):
    """面ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√面の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """面ごとの値の列 cols の平均から fn で出す値と、面を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = np.stack([np.asarray(x, float) for x in cols], 1); g = np.random.default_rng(1); n = len(c)
    r = np.empty(reps)
    for b in range(reps):
        r[b] = fn(*c[g.integers(0, n, n)].mean(0))
    return float(fn(*c.mean(0))), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 帯の山の形（u＝真ん中からの離れ÷50。−1〜1の外は0。どれも帯の全体の平均が1） ----
def steep(u):
    """主の形：端で急に薄くなる山（2次の形）。真ん中1.5、端で0"""
    return np.maximum(0, 1.5 * (1 - u * u))


def gentle(u):
    """確かめの形：端へなだらかに薄くなる山。真ん中2、端で0"""
    return np.where(np.abs(u) < 1, 1 + np.cos(np.pi * u), 0)


def broad(u):
    """確かめの形：真ん中が平らに近い山（4次の形）。真ん中1.25、端で0"""
    return np.maximum(0, 1.25 * (1 - u ** 4))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, faces=FACES):
    """phase［面×2］：端と帯の位置の関係（0〜1）。z［面×2×帯］：帯の位置のぶれのもと。v［面×帯］：送りの速さのもと。
    2つ目の軸は、1回目の塗りと2回目の塗り"""
    phase = np.random.default_rng([seed, 0]).random((faces, 2))
    z = np.stack([np.random.default_rng([seed, 1 + i]).standard_normal((faces, KMAX)) for i in (0, 1)], 1)
    v = np.random.default_rng([seed, 3]).standard_normal((faces, KMAX))
    return {"phase": phase, "z": z, "v": v}


def centers(phase, z, pitch=P50, shake=SHAKE, shift=0.0, walk=False):
    """帯の真ん中の位置［面×帯］。決めた位置は −120＋（番号＋phase＋shift）×間隔。
    ふだんは帯ごとに決めた位置から別々にぶれる。walk=True は、前の帯の位置から測って送り、ずれが積もる"""
    n = min(KMAX, int(np.ceil((SIZE + 2 * LEFT + (200 if walk else 0)) / pitch)) + 1); e = shake * z[:, :n]
    return -LEFT + (np.arange(n) + phase[:, None] + shift) * pitch + (np.cumsum(e, 1) if walk else e)


def paint(c, pitch=P50, shape=steep, amount=None, xs=XS):
    """面の厚さ［面×点］（目標＝1）。c：帯の真ん中［面×帯］、amount：帯ごとの量の倍率［面×帯］、
    shape：帯の山の形（関数）か、帯の番号ごとの関数の並び（番号÷並びの長さの余りで選ぶ）"""
    T = np.zeros((len(c), len(xs))); fs = shape if isinstance(shape, (list, tuple)) else [shape]; half = BAND / 2
    for k in range(c.shape[1]):
        a = np.searchsorted(xs, c[:, k].min() - half); b = np.searchsorted(xs, c[:, k].max() + half)
        if a >= b: continue
        h = fs[k % len(fs)]((xs[a:b] - c[:, k:k + 1]) / half)
        T[:, a:b] += h if amount is None else h * amount[:, k:k + 1]
    return T * (pitch / BAND)


def coat(F, pitch=P50, shake=SHAKE, shape=steep, turn=0, shift=0.0, walk=False, amount=None):
    """1回塗った面の厚さ。turn=1 なら2回目の塗りのぶれを使う（決めた位置は1回目と同じ）"""
    return paint(centers(F["phase"][:, 0], F["z"][:, turn], pitch, shake, shift, walk), pitch, shape, amount)


# ---- 数える量 ----
def moments(T):
    """面ごとの厚さの平均と、厚さの2乗の平均"""
    return T.mean(1), (T * T).mean(1)


def swing(m1, m2):
    """厚さの振れ（%）＝標準偏差÷平均。全部の面の全部の点を合わせて出す"""
    return 100 * np.sqrt(np.maximum(0, m2 - m1 * m1)) / m1


def swing_band(T):
    return boot_band(swing, *moments(T))


def thin(T, line=LINE):
    """目標の line 倍に届かない広さ（面ごとの%）"""
    return 100 * (T < line).mean(1)


def lowest(T):
    """いちばん薄い所の厚さ（面ごと、目標の%）"""
    return 100 * T.min(1)


# ---- ぶれのない面（計算で決まる） ----
def one_pitch(pitch, shape=steep, n=20000):
    """ぶれのない面の、間隔1つ分の厚さ［細かい点］"""
    x = (np.arange(n) + .5) / n * pitch; m = int(np.ceil(BAND / pitch)) + 1
    return sum(shape((x - j * pitch) / (BAND / 2)) for j in range(-m, m + 1)) * pitch / BAND


def exact(pitch, shape=steep):
    """ぶれのない面の、厚さの振れ（%）・いちばん薄い所（%）・目標の8割に届かない広さ（%）"""
    t = one_pitch(pitch, shape)
    return {"swing": float(100 * t.std() / t.mean()), "lowest": float(100 * t.min()), "thin": float(100 * (t < LINE).mean())}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    F = make_field()
    g = {"first3_phase": F["phase"][:3, 0].tolist(), "first3_z": F["z"][0, 0, :3].tolist(), "first3_z_second": F["z"][0, 1, :3].tolist(),
         "first3_v": F["v"][0, :3].tolist(), "mean_z": float(F["z"].mean()), "face1_first3": coat(F)[0, :3].tolist()}
    for nm, p in (("o25", P25), ("o50", P50), ("o67", P67)):
        for k in (0, 5, 10):
            T = coat(F, p, k); t = "%s_shake%d_" % (nm, k)
            g[t + "mean"] = float(100 * T.mean()); g[t + "swing"] = float(swing(*(m.mean() for m in moments(T))))
            g[t + "thin"] = float(thin(T).mean()); g[t + "lowest"] = float(lowest(T).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
