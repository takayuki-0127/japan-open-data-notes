"""共通：フォント・保存先・企画147の共通の場（場の種2553）"""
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


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)
# ---------------- 企画147 共通の場（場の種2553） ----------------
# 架空の糸 10,000本。1本は長さ10m＝1cmの区間1,000個。力の単位は「1」（実在の単位にしない）。
# 区間の強さ＝ふだんの強さ（ばらつきが左右対称の山の形、平均100・標準偏差5）。
# 区間ごとに0.5%の割合で「弱い所」（1mあたり平均0.5か所）。弱い所の強さ＝ふだんの強さ×（一様 0.3〜0.7）。
# 長さ L の糸の切れる力＝その L に入る区間の強さのいちばん小さい値（いちばん弱い所で切れる）。
FIELD_SEED = 2553
N_THREADS = 10_000             # 糸の本数
CELLS = 1000                   # 1本の区間の数（1cm×1,000＝10m）
BASE_MEAN, BASE_SD = 100.0, 5.0
WEAK_P = 0.005                 # 1cmの区間が弱い所になる割合（1mあたり平均0.5か所）
WEAK_MULT = (0.3, 0.7)         # 弱い所の強さ＝ふだんの強さ×一様(0.3, 0.7)
TEST_LENGTHS = (10, 50, 100)   # 試験の長さ（cm）：10cm・50cm・1m
USE_LENGTH = 1000              # 使う長さ（cm）：10m

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_147.md の「共通の場の確かめの値」）
    "S_first5": [97.696, 109.724, 93.038, 99.982, 99.059],
    "weak_count": 49659, "weak_first3": [[0, 21], [0, 223], [0, 325]],
    "cell_mean": 99.753, "mean_10cm": 90.245, "mean_50cm": 80.036, "mean_1m": 72.125, "mean_10m": 37.873,
    "q01_10m": 28.066, "has_weak_10m": 0.9926, "thread1_10m": 40.911,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n=N_THREADS, cells=CELLS, p=WEAK_P, mean=BASE_MEAN, sd=BASE_SD,
               mult=WEAK_MULT, with_weak=True):
    """糸 n 本×区間 cells 個を作る。乱数を引く順番（どれも (n, cells) の形で、行＝糸の順に詰める）：
    ① ふだんの強さ base：rng.normal(mean, sd, (n, cells))
    ② 弱い所かを決める u：rng.random((n, cells))（u < p なら弱い所）
    ③ 弱い所の倍率 m：rng.uniform(0.3, 0.7, (n, cells))（弱い所でない区間の分も引く）
    with_weak=False でも①〜③を同じ順に引き、弱い所だけを入れない（ふだんの強さのばらつきだけの糸）。
    返り値 dict：S（区間の強さ (n, cells)）、weak（弱い所か (n, cells) の bool）"""
    rng = np.random.default_rng(seed)
    S = rng.normal(mean, sd, (n, cells))
    weak = rng.random((n, cells)) < p
    m = rng.uniform(mult[0], mult[1], (n, cells))
    if with_weak:
        S[weak] *= m[weak]
    else:
        weak[:] = False
    del m
    return {"S": S, "weak": weak}


def pieces(S, length_cm, start=0):
    """長さ length_cm の切れる力。1本の糸を start から重ならずに切り分けた全部の片の、いちばん弱い区間の強さ。
    返り値 (n, 片の数)。例：pieces(S, 10) は (10000, 100)、pieces(S, 1000) は (10000, 1)"""
    k = (S.shape[1] - start) // length_cm
    return S[:, start:start + k * length_cm].reshape(S.shape[0], k, length_cm).min(axis=2)


def piece_weak(F, length_cm, start=0):
    """pieces() と同じ片で、いちばん弱い区間（切れる位置）が弱い所かどうか (n, 片の数) の bool"""
    S, W = F["S"], F["weak"]
    k = (S.shape[1] - start) // length_cm
    sub = S[:, start:start + k * length_cm].reshape(S.shape[0], k, length_cm)
    idx = sub.argmin(axis=2)
    w = W[:, start:start + k * length_cm].reshape(S.shape[0], k, length_cm)
    return np.take_along_axis(w, idx[..., None], axis=2)[..., 0]


def bundle_strength(x, share=True):
    """束ねた糸の切れる力。x は (束の数, 本数) の1本ずつの切れる力。
    share=True（1本が切れると残りが分を受け持つ・等しく分ける）：小さい順 x(1)≤…≤x(m) で max_k x(k)×(m−k+1)
    share=False（受け持たない）：1本目が切れた力で束も切れる＝本数×いちばん弱い1本"""
    x = np.sort(np.asarray(x, dtype=float), axis=-1)
    m = x.shape[-1]
    if share:
        return (x * np.arange(m, 0, -1)).max(axis=-1)
    return m * x[..., 0]


def cell_survival(f, p=WEAK_P, mean=BASE_MEAN, sd=BASE_SD, mult=WEAK_MULT, grid=4001):
    """式：1cmの区間が力 f で切れない割合 =(1−p)×P(base>f)＋p×P(base×一様(0.3,0.7)>f)（数値で積分）"""
    from math import erf, sqrt
    f = float(f)
    sf = lambda z: 0.5 * (1 - erf(z / sqrt(2)))
    a, b = mult
    us = np.linspace(a, b, grid)
    weak_part = np.mean([sf((f / u - mean) / sd) for u in us])
    return (1 - p) * sf((f - mean) / sd) + p * weak_part


def field_check(F=None):
    """共通の場の確かめの値を出す"""
    if F is None:
        F = make_field()
    S, W = F["S"], F["weak"]
    r3 = lambda v: round_half_up(v, 3)
    wi = np.argwhere(W)[:3]
    m10 = pieces(S, 1000)[:, 0]
    return {
        "S_first5": [r3(v) for v in S[0, :5]],
        "weak_count": int(W.sum()), "weak_first3": [[int(a), int(b)] for a, b in wi],
        "cell_mean": r3(S.mean()), "mean_10cm": r3(pieces(S, 10).mean()), "mean_50cm": r3(pieces(S, 50).mean()),
        "mean_1m": r3(pieces(S, 100).mean()), "mean_10m": r3(m10.mean()),
        "q01_10m": r3(q_inv(m10, 0.01)), "has_weak_10m": round_half_up(W.any(axis=1).mean(), 4),
        "thread1_10m": r3(m10[0]),
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    got = field_check()
    print(got)
    print("all_equal", got == FIELD_EXPECTED, f"{time.time() - t0:.1f}s")
