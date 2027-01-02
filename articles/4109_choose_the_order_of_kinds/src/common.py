"""共通：フォント・保存先・本棚の並べ替えの共通の場（場の種4101）"""
from pathlib import Path
from bisect import bisect_left, bisect_right
from decimal import Decimal, ROUND_HALF_UP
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
PURPLE, BROWN = "#8056b8", "#8a6242"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 本棚の並べ替え 共通の場 ----------------
FIELD_SEED = 4101
BOOKS = 40                     # 1段の冊数。番号は1〜40で、同じ番号はない
RUNS = 10000                   # くり返しの基本（段の数）


def shelves(rng, runs=RUNS, books=BOOKS):
    """でたらめな順に並んだ段。1行が1段で、左から右へ番号（1〜冊数）が入る。
    0〜1の乱数を1冊に1つ引き、小さい順の番目を並びにする"""
    return rng.random((runs, books)).argsort(axis=1, kind="stable") + 1


def longest_up(row):
    """左から右へ番号が増える並びの、いちばん多い冊数（動かさなくてよい本の数）"""
    ends = []
    for x in row:
        i = bisect_left(ends, x)
        if i == len(ends):
            ends.append(x)
        else:
            ends[i] = x
    return len(ends)


def longest_not_down(row):
    """同じ値が続いてもよい場合（種類ごとに集めるとき）のいちばん多い冊数"""
    ends = []
    for x in row:
        i = bisect_right(ends, x)
        if i == len(ends):
            ends.append(x)
        else:
            ends[i] = x
    return len(ends)


def fewest_moves(z):
    """1冊を抜いて別のすき間へ差し込むのを1回と数えた、最少の回数（段ごと）"""
    n = z.shape[1]
    return np.array([n - longest_up(r) for r in z.tolist()])


def fewest_moves_kinds(z):
    """種類の番号が左から増える（同じ種類は続く）ようにする最少の回数（段ごと）"""
    n = z.shape[1]
    return np.array([n - longest_not_down(r) for r in z.tolist()])


def insert_from_left(z):
    """左の端から1冊ずつ見て、左側の並んだ本の中の正しいすき間へ差し込む回数。
    左にあるどの本よりも番号が大きい本は動かさない"""
    top = np.maximum.accumulate(z, axis=1)
    return (z != top).sum(axis=1)


def swaps_needed(z):
    """2冊の場所を入れかえるのを1回と数えた、最少の回数（段ごと）。
    番号の行き先をたどって戻るまでの一回りの数を、冊数から引く"""
    n = z.shape[1]
    out = []
    for row in z.tolist():
        seen = [False] * (n + 1)
        rings = 0
        for s in range(1, n + 1):
            if not seen[s]:
                rings += 1
                while not seen[s]:
                    seen[s] = True
                    s = row[s - 1]
        out.append(n - rings)
    return np.array(out)


def reversed_neighbours(z):
    """左の本の番号が右の本より大きい、隣どうしの所の数"""
    return (z[:, :-1] > z[:, 1:]).sum(axis=1)


def take_and_scatter(rng, runs, books=BOOKS, take=10):
    """番号の順に並んだ段から take 冊をでたらめに選んで抜き、1冊ずつ、でたらめなすき間へ戻す。
    抜く本は乱数の小さい順、戻すすき間はそのときの冊数＋1か所から同じ割合で選ぶ"""
    pick = rng.random((runs, books)).argsort(axis=1, kind="stable")[:, :take] + 1
    where = rng.random((runs, take))
    out = np.empty((runs, books), dtype=np.int64)
    for r in range(runs):
        gone = pick[r].tolist()
        away = set(gone)
        row = [x for x in range(1, books + 1) if x not in away]
        for x, u in zip(gone, where[r].tolist()):
            row.insert(int(u * (len(row) + 1)), x)
        out[r] = row
    return out


def weights(rng, runs, books=BOOKS, spread=0.5):
    """本の重さ（真ん中の値を1とした比）。右に長い形で、spread は対数で見た標準偏差"""
    return np.exp(spread * rng.standard_normal((runs, books)))


def left_insert_formula(books):
    """左から差し込む回数の平均（式）。入れかえの最少の平均も同じ値になる"""
    return books - sum(1.0 / k for k in range(1, books + 1))


def half_width(x):
    """平均の幅（±1.96×標準誤差）"""
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x))


def round_half_up(x, nd=4):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [f(v) for v in x] if isinstance(x, list) else f(x) for k, x in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）。場の種で、段を RUNS 段、次に10冊を戻した段を RUNS 段、次に重さを引く"""
    rng = np.random.default_rng(FIELD_SEED)
    z = shelves(rng)
    t = take_and_scatter(rng, RUNS)
    w = weights(rng, RUNS)
    few, left, swap = fewest_moves(z), insert_from_left(z), swaps_needed(z)
    ft, rt = fewest_moves(t), reversed_neighbours(t)
    return {
        "shelf1": [int(v) for v in z[0]],
        "shelf1_few_left_swap": [int(few[0]), int(left[0]), int(swap[0])],
        "mean_few_left_swap": [float(few.mean()), float(left.mean()), float(swap.mean())],
        "formula_left_and_swap": float(left_insert_formula(BOOKS)),
        "scattered1": [int(v) for v in t[0]],
        "scattered1_few_reversed": [int(ft[0]), int(rt[0])],
        "mean_scattered_few_reversed": [float(ft.mean()), float(rt.mean())],
        "weight_first3": [float(v) for v in w[0, :3]],
        "weight_mean": float(w.mean()),
    }


FIELD_EXPECTED = {
    "shelf1": [26, 20, 23, 3, 10, 24, 18, 13, 6, 28, 31, 36, 34, 9, 22, 21, 1, 37, 5, 16, 12, 40, 2, 39, 11, 33, 25, 15, 4, 30, 32, 29, 14, 38, 35, 19, 7, 8, 27, 17],
    "shelf1_few_left_swap": [32, 34, 35],
    "mean_few_left_swap": [30.0498, 35.72, 35.7093],
    "formula_left_and_swap": 35.7215,
    "scattered1": [1, 3, 21, 4, 5, 19, 6, 38, 22, 7, 8, 9, 10, 11, 12, 34, 13, 14, 15, 16, 35, 17, 18, 20, 23, 24, 25, 26, 28, 29, 31, 32, 27, 33, 2, 36, 37, 39, 30, 40],
    "scattered1_few_reversed": [9, 9],
    "mean_scattered_few_reversed": [9.6741, 8.605],
    "weight_first3": [0.6436, 0.9126, 1.1965],
    "weight_mean": 1.1322,
}
