"""共通：フォント・保存先・粘土のこね混ぜの共通の場（場の種3717）"""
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
PURPLE, BROWN = "#7a5bb5", "#8a5a34"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 粘土のこね混ぜの共通の場 ----------------
FIELD_SEED = 3717
RUNS = 200              # くり返し（粘土の数）
GRAINS = 100_000        # 色の付いた所にだけ置く粒の数
MAX_FOLDS = 60          # 1つの粘土に用意しておく、折る場所の乱数の数
LOW, HIGH = 0.4, 0.6    # 折る場所（左からの割合）の範囲
SIDE = 10               # 断面を縦横10ずつ＝100区画に分ける
MIXED = 0.05            # むらがこれを下回ったら「混ざった」
LEFT_HALF = (0.0, 0.5, 0.0, 1.0)   # 色の付いた所（左・右・下・上）

FIELD_EXPECTED = {   # 四捨五入した小数4桁
    "clay1_first3_places": [0.4025, 0.5991, 0.4261],
    "clay1_first3_x": [0.313, 0.3366, 0.4835],
    "clay1_first3_y": [0.5717, 0.8736, 0.1044],
    "clay1_grain1_after4_xy": [0.5591, 0.8076],
    "clay1_counts_after4_first3": [1201, 1233, 1242],
    "clay1_unevenness_after_4_6_8": [0.6872, 0.2141, 0.0248],
    "clay1_folds_to_mixed": 8,
    "mean_unevenness_after_1_to_10": [0.95, 0.927, 0.8538, 0.6595, 0.3075, 0.1991, 0.1176, 0.0617, 0.0331, 0.0182],
    "mean_folds_to_mixed": 8.755,
    "not_mixed_within_12": 0,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def draw_places(seed=FIELD_SEED, runs=RUNS, low=LOW, high=HIGH):
    """折る場所［粘土×回目］。同じ乱数から、範囲だけを変えられる"""
    return low + (high - low) * np.random.default_rng([seed, 0]).random((runs, MAX_FOLDS))


def draw_grains(run, seed=FIELD_SEED, grains=GRAINS, area=LEFT_HALF):
    """run 番目（0始まり）の粘土の、色の粒の位置（横 x・縦 y）。粒を増やすと、前の粒はそのままで後ろに足される"""
    g = np.random.default_rng([seed, 1, run]).random((grains, 2))
    return area[0] + (area[1] - area[0]) * g[:, 0], area[2] + (area[3] - area[2]) * g[:, 1]


def draw_sides(seed=FIELD_SEED, runs=RUNS):
    """こねる前に粘土を左右逆に置くか［粘土×回目］。どちらの側から折るかをでたらめにする確かめに使う"""
    return np.random.default_rng([seed, 2]).random((runs, MAX_FOLDS)) < 0.5


def fold(x, y, c, style="fold"):
    """1回こねる：左から c の所で分け、どちらも元の横幅までのばして重ねる（広さは変わらない）。
    左の側は下に厚さ c、右の側は上に厚さ 1−c。style "fold" は右の側を裏返して折り重ね、"cut" は切って向きのまま重ねる"""
    left = x < c
    d = 1 - c
    if style == "fold":
        nx = np.where(left, x / c, (1 - x) / d)
        ny = np.where(left, c * y, c + d * (1 - y))
    else:
        nx = np.where(left, x / c, (x - c) / d)
        ny = np.where(left, c * y, c + d * y)
    return nx, ny


def fold_stuck(x, y, c, edge, style="fold"):
    """左の端の幅 edge だけがのばされずに残り、残りの所だけを1回こねる"""
    stay = x < edge
    nx, ny = fold((x - edge) / (1 - edge), y, c, style)
    return np.where(stay, x, edge + (1 - edge) * nx), np.where(stay, y, ny)


def shift_half(x):
    """断面を左右に半分ずらす（右の半分を切って左の側へ付ける）"""
    return np.where(x < 0.5, x + 0.5, x - 0.5)


def quarter_turn(x, y):
    """粘土の向きを直角に変える"""
    return y, 1 - x


def counts(x, y, side=SIDE):
    """区画ごとの色の粒の数［縦×横］"""
    i = np.minimum((x * side).astype(np.int64), side - 1)
    j = np.minimum((y * side).astype(np.int64), side - 1)
    return np.bincount(j * side + i, minlength=side * side).reshape(side, side)


def unevenness(k):
    """むら＝区画の色の割合の標準偏差÷平均。粒の数え方から来る散らばり（区画の数−1）÷粒の数 を引く。引いて負になれば0"""
    n, m = k.sum(), k.size
    s = (np.mean((k * m / n - 1.0) ** 2) - (m - 1) / n) * n / (n - 1)
    return float(np.sqrt(max(s, 0.0)))


def knead(x, y, places, style="fold", side=SIDE):
    """places の順にこね、始め・1回・2回…のあとのむらを並べて返す。返り値：むら、x、y"""
    out = [unevenness(counts(x, y, side))]
    for c in places:
        x, y = fold(x, y, c, style)
        out.append(unevenness(counts(x, y, side)))
    return np.array(out), x, y


def first_below(u, line=MIXED):
    """むら［粘土×（始め・1回・…）］が、初めて line を下回る回数。下回らなければ -1"""
    b = np.atleast_2d(u) < line
    return np.where(b.any(1), b.argmax(1), -1)


def layer_shares(places, side=SIDE, edge=0.5):
    """粒を使わない別の数え方：左の edge に色のある断面を折り重ねたときの、区画ごとの色の割合を層の足し算で出す［縦×横］"""
    y0, h, b, s = np.array([0.0]), np.array([1.0]), np.array([edge]), np.array([True])
    for c in places:
        d = 1 - c
        y0, h, b, s = (np.concatenate([c * y0, c + d * (1 - y0 - h)]), np.concatenate([c * h, d * h]),
                       np.concatenate([b / c, (1 - b) / d]), np.concatenate([s, ~s]))
        b = np.clip(b, 0, 1)
    o = np.argsort(y0); h, b, s = h[o], b[o], s[o]
    cut = np.arange(side) / side
    wide = np.clip(b[:, None] - cut, 0, 1 / side)
    wide = np.where(s[:, None], wide, 1 / side - wide)
    top = np.concatenate([[0], np.cumsum(h)])
    total = np.vstack([np.zeros(side), np.cumsum(wide * h[:, None], 0)])
    at = np.linspace(0, 1, side + 1)
    return np.diff(np.column_stack([np.interp(at, top, total[:, i]) for i in range(side)]), axis=0) * side * side


def layer_unevenness(places, side=SIDE, edge=0.5):
    p = layer_shares(places, side, edge)
    return float(p.std() / p.mean())


def mean_band(a):
    """平均と、くり返しの散らばりから出した幅（平均±1.96×標準誤差）"""
    a = np.asarray(a, float); m = a.mean(); e = 1.96 * a.std(ddof=1) / np.sqrt(len(a))
    return float(m), float(m - e), float(m + e)


def ratio_band(a, b):
    """平均どうしの割り算 a÷b と、その幅（同じ粘土どうしの組で計算）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    e = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - e), float(r + e)


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def main_field(seed=FIELD_SEED, runs=RUNS, folds=12, grains=GRAINS, style="fold", side=SIDE, low=LOW, high=HIGH, area=LEFT_HALF):
    """共通の場：左半分に色のある粘土を folds 回折り重ねたときの、むら［粘土×（始め・1回・…）］"""
    c = draw_places(seed, runs, low, high)
    return np.array([knead(*draw_grains(r, seed, grains, area), c[r, :folds], style, side)[0] for r in range(runs)])


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    c = draw_places(); x, y = draw_grains(0); u = main_field(); n = first_below(u)
    x4, y4 = knead(x, y, c[0, :4])[1:]
    return {
        "clay1_first3_places": [float(t) for t in c[0, :3]],
        "clay1_first3_x": [float(t) for t in x[:3]],
        "clay1_first3_y": [float(t) for t in y[:3]],
        "clay1_grain1_after4_xy": [float(x4[0]), float(y4[0])],
        "clay1_counts_after4_first3": [int(t) for t in counts(x4, y4)[0, :3]],
        "clay1_unevenness_after_4_6_8": [float(u[0, k]) for k in (4, 6, 8)],
        "clay1_folds_to_mixed": int(n[0]),
        "mean_unevenness_after_1_to_10": [float(t) for t in u[:, 1:11].mean(0)],
        "mean_folds_to_mixed": float(n.mean()),
        "not_mixed_within_12": int((n < 0).sum()),
    }


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: ([f(t) for t in v] if isinstance(v, list) else f(v)) for k, v in d.items()}
