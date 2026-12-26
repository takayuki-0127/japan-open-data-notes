"""共通：フォント・保存先・織り柄の糸の浮きの共通の場（場の種3705）"""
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


# ---------------- 共通の場（場の種3705） ----------------
# 縦糸40本・横40段の架空の布。縦糸は4つの枠のどれかに通し、1段ごとに2つの枠を上げる。
# 上がった縦糸は表に、下がった縦糸は裏に出る。通し方も踏み方も、隣と同じにならないようにでたらめに決める。
# 布は [布の番号, 段, 縦糸] の並びで、True は縦糸が表に出た目、False は横糸が表に出た目。
FIELD_SEED = 3705
RUNS = 10000                  # 布の枚数
ENDS = 40                     # 縦糸の本数
PICKS = 40                    # 横糸の段数
SHAFTS = 4                    # 枠の数
LIFT = 2                      # 1段に上げる枠の数
LONG = 5                      # 長い浮き：この目数以上
DRAW = 80                     # 1枚の布で、通し方と踏み方に引く乱数の数（それぞれ）
KINDS = ("warp_front", "warp_back", "weft_front", "weft_back")   # 縦糸の表・裏、横糸の表・裏

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "cloth1_threading_1_to_10": [2, 4, 1, 3, 2, 4, 2, 1, 4, 2],
    "cloth1_treadling_1_to_10": [2, 6, 5, 4, 3, 5, 3, 6, 2, 1],
    "cloth1_row1_first10": [0, 0, 1, 1, 0, 0, 0, 1, 0, 0],
    "cloth1_to_5_longest": [5, 6, 7, 7, 7],
    "cloth1_to_5_long_floats": [18, 19, 31, 24, 52],
    "all_warp_up": 8000489,
    "all_floats": 20554940,
    "all_long_floats": 347472,
    "mean_longest": 6.2831,
    "pct_longest_7up": 35.91,
    "mean_long_floats": 34.7472,
    "mean_floats_3up": 262.7354,
    "mean_longest_warp": 6.0143,
    "mean_longest_weft": 5.0039,
    "mean_long_warp_front": 11.2701,
    "mean_long_warp_back": 11.3226,
    "mean_long_weft_front": 6.0794,
    "mean_long_weft_back": 6.0751,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """布ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√枚数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """布ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の布を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 通し方と踏み方 ----
def draw_field(seed=FIELD_SEED, runs=RUNS):
    """乱数を1回で引く。返り値は（通し方の乱数、踏み方の乱数）で、どちらも [布, 80]。前から必要な数だけ使う"""
    r = np.random.default_rng(seed).random((runs, 2, DRAW))
    return r[:, 0], r[:, 1]


def pick_no_repeat(u, n):
    """n 通りから1つずつ選ぶ。1つ前と同じものは選ばない（残りの n−1 通りから同じ確率）"""
    out = np.empty(u.shape, np.int16)
    out[:, 0] = u[:, 0] * n
    for k in range(1, u.shape[1]):
        out[:, k] = (out[:, k - 1] + 1 + (u[:, k] * (n - 1)).astype(np.int16)) % n
    return out


def pick_free(u, n):
    """n 通りから1つずつ選ぶ。1つ前と同じでもよい"""
    return (u * n).astype(np.int16)


def pick_with_repeat(u, n, repeat):
    """repeat の割合で1つ前と同じものを続け、残りはほかの n−1 通りから同じ確率で選ぶ"""
    out = np.empty(u.shape, np.int16)
    out[:, 0] = u[:, 0] * n
    for k in range(1, u.shape[1]):
        step = 1 + np.floor((u[:, k] - repeat) / (1 - repeat) * (n - 1)).astype(np.int16)
        out[:, k] = np.where(u[:, k] < repeat, out[:, k - 1], (out[:, k - 1] + step) % n)
    return out


def lift_table(shafts=SHAFTS, sizes=(LIFT,)):
    """上げ方の表 [上げ方, 枠]。True の枠を上げる。枠の番号の小さい組から順に並べる"""
    from itertools import combinations
    rows = [c for m in sizes for c in combinations(range(shafts), m)]
    t = np.zeros((len(rows), shafts), bool)
    for i, c in enumerate(rows):
        t[i, list(c)] = True
    return t


def weave(threading, lifts):
    """threading：[布, 縦糸] の枠の番号、lifts：[布, 段, 枠] の上げ下げ。返り値は布 [布, 段, 縦糸]"""
    return np.take_along_axis(lifts, np.repeat(threading[:, None, :].astype(np.intp), lifts.shape[1], 1), 2)


def field_cloth(seed=FIELD_SEED, runs=RUNS, ends=ENDS, picks=PICKS, shafts=SHAFTS, sizes=(LIFT,),
                same_end=False, same_pick=False):
    """共通の場の布。same_end・same_pick を True にすると、隣の縦糸と同じ枠・1つ前と同じ踏み方も選べる"""
    u, v = draw_field(seed, runs)
    table = lift_table(shafts, sizes)
    th = (pick_free if same_end else pick_no_repeat)(u[:, :ends], shafts)
    tr = (pick_free if same_pick else pick_no_repeat)(v[:, :picks], len(table))
    return weave(th, table[tr])


def twill(ends=ENDS, picks=PICKS):
    """綾織り：枠に順に通し、隣り合う2つの枠を1つずつずらして上げる。どの糸も2目ずつ浮く"""
    i, j = np.arange(picks)[:, None], np.arange(ends)[None, :]
    return ((j - i) % 4 < 2)[None]


def plain(ends=ENDS, picks=PICKS):
    """平織り：1目ごとに上下が入れかわる"""
    i, j = np.arange(picks)[:, None], np.arange(ends)[None, :]
    return ((i + j) % 2 == 0)[None]


# ---- 浮きを数える ----
def run_hist(x, inner=False):
    """x：[布, 糸, 目]。糸ごとに同じ値が続く長さを数える。返り値は（True の続き、False の続き）で、
    どちらも [布, 長さ] の数。布の端で切れた続きは、布の中にある目の数だけ数える。inner が True なら端に触れた続きを除く"""
    n, _, m = x.shape
    out = np.zeros((2, n, m + 1), np.int64)
    base = np.arange(n)[:, None] * (m + 1)
    length = np.ones(x.shape[:2], np.int64)
    for k in range(m):
        if k:
            length = np.where(x[:, :, k] == x[:, :, k - 1], length + 1, 1)
        end = np.ones(x.shape[:2], bool) if k == m - 1 else x[:, :, k] != x[:, :, k + 1]
        if inner:
            end = end & (length <= k) & (k < m - 1)
        code = base + length
        for s, side in enumerate((x[:, :, k], ~x[:, :, k])):
            out[s] += np.bincount(code[end & side], minlength=n * (m + 1)).reshape(n, m + 1)
    return out[0], out[1]


def float_hist(cloth, inner=False):
    """浮きの長さごとの数。縦糸の表・裏、横糸の表・裏の4つ。どれも [布, 長さ]"""
    wf, wb = run_hist(cloth.transpose(0, 2, 1), inner)
    fb, ff = run_hist(cloth, inner)               # 縦糸が表の目では、横糸は裏
    return dict(zip(KINDS, (wf, wb, ff, fb)))


def count_long(hist, least=LONG, kinds=KINDS):
    """least 目以上の浮きの数（布ごと）"""
    return sum(hist[k][:, least:].sum(1) for k in kinds)


def longest(hist, kinds=KINDS):
    """いちばん長い浮きの目数（布ごと）"""
    best = 0
    for k in kinds:
        h = hist[k]
        best = np.maximum(best, np.where(h > 0, np.arange(h.shape[1]), 0).max(1))
    return best


# ---- 1枚の布につながるか ----
def holds_together(cloth):
    """どの糸からも「上に乗る糸から下の糸へ」をたどって全部の糸へ行けるか（布ごとに True・False）。
    離れる柄では、上に乗ったままの糸の組を、残りの糸から持ち上げられる"""
    c = np.asarray(cloth, bool)
    up = c.astype(np.int32); down = (~c).astype(np.int32)
    reach = np.einsum("nia,nib->nab", up, down) > 0          # 縦糸 a が横糸 i の上、横糸 i が縦糸 b の上
    steps = 1
    while steps < c.shape[2]:
        r = reach.astype(np.int32)
        reach = reach | (np.einsum("nab,nbc->nac", r, r) > 0)
        steps *= 2
    return reach.all((1, 2)) & c.any(2).all(1) & (~c).any(2).all(1)


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    u, v = draw_field()
    th = pick_no_repeat(u[:, :ENDS], SHAFTS); tr = pick_no_repeat(v[:, :PICKS], 6)
    cloth = weave(th, lift_table()[tr])
    h = float_hist(cloth)
    top, many = longest(h), count_long(h)
    got = {
        "cloth1_threading_1_to_10": [int(x) + 1 for x in th[0, :10]],
        "cloth1_treadling_1_to_10": [int(x) + 1 for x in tr[0, :10]],
        "cloth1_row1_first10": [int(x) for x in cloth[0, 0, :10]],
        "cloth1_to_5_longest": [int(x) for x in top[:5]],
        "cloth1_to_5_long_floats": [int(x) for x in many[:5]],
        "all_warp_up": int(cloth.sum()),
        "all_floats": int(sum(h[k].sum() for k in KINDS)),
        "all_long_floats": int(many.sum()),
        "mean_longest": float(top.mean()),
        "pct_longest_7up": float(100 * (top >= 7).mean()),
        "mean_long_floats": float(many.mean()),
        "mean_floats_3up": float(count_long(h, 3).mean()),
        "mean_longest_warp": float(longest(h, KINDS[:2]).mean()),
        "mean_longest_weft": float(longest(h, KINDS[2:]).mean()),
    }
    for k in KINDS:
        got["mean_long_" + k] = float(count_long(h, kinds=(k,)).mean())
    return got


def rounded(d, nd=4):
    return {k: (round_half_up(v, nd) if isinstance(v, float) else v) for k, v in d.items()}


if __name__ == "__main__":
    for k, v in field_check().items():
        print(k, v)
