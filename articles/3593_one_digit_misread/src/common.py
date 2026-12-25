"""共通：フォント・保存先・通し番号の共通の場（場の種3585）"""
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
PURPLE, BROWN, PINK = "#7b5ea7", "#8a5a3b", "#c2557f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3585） ----------------
# 1から2,000まで番号を振った架空の番号札のうち、何枚かがでたらめに目に入る。同じ札は2度見ない。
# 見えた番号だけから全体の枚数を見込み、置いた枚数と比べる。これを100,000回くり返す。
FIELD_SEED = 3585
RUNS = 100_000                # くり返しの回数
TOTAL = 2000                  # 札の枚数（番号は1〜2,000）
DRAW = 40                     # 1回に見る札（場面で使う枚数だけ、前から使う）
SEEN = 10                     # ふつうに見る枚数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_cards_1_to_10": [277, 1348, 1145, 516, 266, 1869, 661, 1006, 1092, 468],
    "run2_cards_1_to_5": [1167, 654, 916, 222, 1122],
    "run1_max_10": 1869,
    "run1_from_max_10": 2054.9,
    "run1_from_mean_10": 1728.6,
    "sum_all_cards": 4002568675,
    "sum_max_10": 181918888,
    "mean_max_10": 1819.1889,
    "mean_from_max_10": 2000.1078,
    "mean_from_mean_10": 2000.5479,
    "mean_from_width_10": 2000.9424,
    "miss_pct_from_max_10": 6.9828,
    "miss_pct_from_mean_10": 14.632,
    "miss_pct_from_width_10": 10.8065,
    "miss_pct_from_second_10": 10.834,
    "miss_pct_from_max_40": 1.7867,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）。はい・いいえの列なら割合になる"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """回ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の回を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 札を見る ----
def pick_cards(u, total=TOTAL):
    """0〜1の値 u［回×枚目］から、同じ札を2度見ない番号を作る［回×枚目］（見えた順）。
    j 枚目は、まだ見ていない札のうち、番号の小さいほうから floor(u×残りの枚数) 枚を飛ばした次の札。
    total は1つの数か、回ごとの枚数の列"""
    runs, k = u.shape; total = np.broadcast_to(np.asarray(total, np.int64), (runs,))
    out = np.empty((runs, k), np.int64); past = np.empty((runs, 0), np.int64)   # past は見た番号の小さい順
    for j in range(k):
        x = np.minimum(np.floor(u[:, j] * (total - j)).astype(np.int64), total - j - 1) + 1
        for i in range(j):
            x += x >= past[:, i]
        out[:, j] = x
        past = np.sort(np.concatenate([past, x[:, None]], 1), 1)
    return out


def draw_field(seed=FIELD_SEED, total=TOTAL, runs=RUNS, draw=DRAW):
    """共通の場：見えた番号［回×40枚］。n 枚だけ見る場面では、前の n 列を使う"""
    return pick_cards(np.random.default_rng([seed, 0]).random((runs, draw)), total)


# ---- 全体の枚数の見込み（x は見えた番号［回×枚数］） ----
def from_max(x):
    """最大から直した見込み：いちばん大きい番号×（1＋1÷枚数）−1"""
    return x.max(1) * (1 + 1 / x.shape[1]) - 1


def from_mean(x):
    """平均の2倍の見込み：番号の平均×2−1"""
    return 2 * x.mean(1) - 1


def from_width(x):
    """幅から直した見込み：（いちばん大きい番号−いちばん小さい番号）×（枚数＋1）÷（枚数−1）−1。始まりの番号を使わない"""
    n = x.shape[1]
    return (x.max(1) - x.min(1)) * (n + 1) / (n - 1) - 1


def from_second(x):
    """2番目から直した見込み：2番目に大きい番号×（枚数＋1）÷（枚数−1）−1"""
    n = x.shape[1]
    return np.partition(x, n - 2, axis=1)[:, n - 2] * (n + 1) / (n - 1) - 1


def miss(est, true=TOTAL):
    """外れ：見込みと本当の枚数の差の大きさ÷本当の枚数"""
    return np.abs(est - true) / true


def chance_max_at_most(m, n, total=TOTAL):
    """式：total 枚から n 枚見たとき、いちばん大きい番号が m 以下になる割合"""
    j = np.arange(n)
    return float(np.prod((m - j) / (total - j))) if m >= n else 0.0


def field_check():
    """共通の場の確かめの値（丸める前）"""
    x = draw_field(); a = x[:, :SEEN]
    return {"run1_cards_1_to_10": [int(v) for v in x[0, :10]], "run2_cards_1_to_5": [int(v) for v in x[1, :5]],
            "run1_max_10": int(a[0].max()), "run1_from_max_10": float(from_max(a)[0]), "run1_from_mean_10": float(from_mean(a)[0]),
            "sum_all_cards": int(x.sum()), "sum_max_10": int(a.max(1).sum()),
            "mean_max_10": float(a.max(1).mean()), "mean_from_max_10": float(from_max(a).mean()),
            "mean_from_mean_10": float(from_mean(a).mean()), "mean_from_width_10": float(from_width(a).mean()),
            "miss_pct_from_max_10": float(100 * miss(from_max(a)).mean()), "miss_pct_from_mean_10": float(100 * miss(from_mean(a)).mean()),
            "miss_pct_from_width_10": float(100 * miss(from_width(a)).mean()),
            "miss_pct_from_second_10": float(100 * miss(from_second(a)).mean()),
            "miss_pct_from_max_40": float(100 * miss(from_max(x)).mean())}


def rounded(d, nd=4):
    return {k: (round_half_up(v, nd) if isinstance(v, float) else v) for k, v in d.items()}
