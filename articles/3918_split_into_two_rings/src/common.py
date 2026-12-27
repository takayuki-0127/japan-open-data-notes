"""共通：フォント・保存先・玉の輪の並べ方の共通の場（場の種3909）"""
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


# ---------------- 共通の場（場の種3909） ----------------
# 赤・白・青の玉を4個ずつ、12個をひもに通して輪にする。回しても裏返しても重なる輪は、同じ種類と数える。
# 並び＝場所0から順に読んだ色の列（赤0・白1・青2・黄3）。場所0と場所n-1はとなり。
# 「並び」は34,650通り、「種類」は1,493。でたらめな輪は、並びのどれも同じ割合で出る（種類ごとの出やすさは同じではない）。
FIELD_SEED = 3909
DRAWS = 100_000                # 数え上げと照らすための、でたらめな輪の数
COUNTS = (4, 4, 4)             # 赤・白・青の個数
NAMES = "赤白青黄"
BEADS = ("#d1495b", "#f7f5ef", BLUE, "#e0b13a")   # 玉の色（輪の絵だけに使う）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "rows": 34650, "kinds": 1493, "kinds_no_flip": 2896,
    "rows_per_kind": {6: 7, 12: 88, 24: 1398},
    "same_next_mean": 3.2727, "same_next_open_mean": 3.0,
    "no_same_rows": 804, "no_same_kinds": 41, "no_same_open_rows": 1092,
    "no_same_pct": 2.3203, "no_same_open_pct": 3.1515,
    "mirror_rows": 1044, "mirror_kinds": 90, "longest_run_mean": 2.488,
    "draw_first3": ["青青白赤赤赤赤白青白白青", "白青青白白赤白赤青青赤赤", "青赤青赤赤白白白青青赤白"],
    "draw_first10_same_next": [6, 4, 4, 5, 2, 2, 1, 4, 3, 5],
    "draw_same_next_mean": 3.2659, "draw_no_same": 2362,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と幅（平均±1.96×標準誤差）。割合は 0・1 の列を入れて100を掛ける"""
    x = np.asarray(x, float); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - e), float(x.mean() + e)


# ---- 並びを作る ----
def all_rows(counts=COUNTS):
    """決まった個数の並びを全部、色の番号の小さい順に並べて返す（1行＝1つの並び）"""
    n = sum(counts); rows = []

    def go(p, left):
        if len(p) == n:
            rows.append(tuple(p)); return
        for k in range(len(left)):
            if left[k]:
                left[k] -= 1; p.append(k); go(p, left); p.pop(); left[k] += 1
    go([], list(counts))
    return np.array(rows, dtype=np.int8)


def random_rows(rng, times, counts=COUNTS):
    """でたらめな並びを times 本。色の順に並べた玉を、1本ずつまぜる"""
    return rng.permuted(np.tile(np.repeat(np.arange(len(counts), dtype=np.int8), counts), (times, 1)), axis=1)


# ---- 同じ種類かどうか ----
def views(x, flip=True):
    """回した向き n 通り（flip なら裏返しも入れて 2n 通り）の並びを順に返す"""
    n = x.shape[1]
    for s in ((x, x[:, ::-1]) if flip else (x,)):
        for k in range(n):
            yield np.roll(s, k, axis=1)


def kind_key(x, flip=True):
    """種類の番号（2n 通りの向きを4進の数で読んだ、いちばん小さい数）。31個まで"""
    w = 4 ** np.arange(x.shape[1] - 1, -1, -1, dtype=np.int64); best = None
    for v in views(x, flip):
        q = v @ w; best = q if best is None else np.minimum(best, q)
    return best


def kinds(x, flip=True):
    """種類ごとの、代表の行の番号と、その種類の並びの数。x は並びの全部を入れる"""
    _, first, size = np.unique(kind_key(x, flip), return_index=True, return_counts=True)
    return first, size


def kinds_formula(n, colours, flip=True):
    """式：色を自由に選ぶ輪の種類（動かしても変わらない並びの数を、動かし方の全部で平均する）"""
    from math import gcd
    a = sum(colours ** gcd(i, n) for i in range(n))
    if not flip:
        return a // n
    b = n * colours ** ((n + 1) // 2) if n % 2 else n // 2 * (colours ** (n // 2) + colours ** (n // 2 + 1))
    return (a + b) // (2 * n)


def ways(counts):
    """式：決まった個数の並びの数"""
    from math import factorial
    r = factorial(sum(counts))
    for c in counts:
        r //= factorial(c)
    return r


def kinds_formula_fixed(counts, flip=True):
    """式：色の個数を決めた輪の種類"""
    from math import gcd
    n = sum(counts); a = 0
    for i in range(n):
        g = n // gcd(i, n)
        if all(c % g == 0 for c in counts):
            a += ways([c // g for c in counts])
    if not flip:
        return a // n
    odd = [k for k, c in enumerate(counts) if c % 2]; half = [c // 2 for c in counts]; b = 0
    if n % 2:                                        # 軸は必ず1個の玉を通る
        b = n * ways(half) if len(odd) == 1 else 0
    elif not odd:                                    # 玉の間を通る軸と、2個の玉を通る軸
        b = n // 2 * ways(half)
        b += n // 2 * sum(ways([h - (j == k) for j, h in enumerate(half)]) for k in range(len(counts)) if half[k])
    elif len(odd) == 2:
        b = n // 2 * 2 * ways(half)
    return (a + b) // (2 * n)


def mirror(x):
    """左右対称か（裏返して回すと、もとと重なる向きがあるか）"""
    z = np.zeros(len(x), bool); r = x[:, ::-1]
    for k in range(x.shape[1]):
        z |= (x == np.roll(r, k, axis=1)).all(1)
    return z


def repeats(x):
    """同じ柄のくり返しか（1周より短く回すと、もとと重なるか）"""
    z = np.zeros(len(x), bool)
    for k in range(1, x.shape[1]):
        z |= (x == np.roll(x, k, axis=1)).all(1)
    return z


# ---- 数える量 ----
def same_next(x):
    """輪で、同じ色が隣り合う所の数（つなぎ目も入れる）"""
    return (x == np.roll(x, 1, axis=1)).sum(1)


def same_next_open(x):
    """つながないひもで、同じ色が隣り合う所の数"""
    return (x[:, 1:] == x[:, :-1]).sum(1)


def longest_run(x, ring=True):
    """同じ色がいちばん長く続く所の個数。輪ならつなぎ目をまたぐ続きも数える（全部同じ色なら n）"""
    n = x.shape[1]; z = np.concatenate([x, x], axis=1) if ring else x
    now = np.ones(len(x), int); best = now.copy()
    for j in range(1, z.shape[1]):
        now = np.where(z[:, j] == z[:, j - 1], now + 1, 1); best = np.maximum(best, now)
    return np.minimum(best, n)


def swap(x, i, j):
    """場所 i と j の玉を入れ違えた並び（i・j は行ごと）"""
    y = x.copy(); t = np.arange(len(x)); y[t, i], y[t, j] = x[t, j], x[t, i]
    return y


# ---- 輪の絵 ----
def draw_ring(ax, row, title="", size=0.2, mark=()):
    """輪の絵。場所0は真上、右回り。mark の場所の玉は縁を太くする"""
    n = len(row); t = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRAY, lw=1.2))
    for k, c in enumerate(row):
        ax.add_patch(plt.Circle((np.cos(t[k]), np.sin(t[k])), size, facecolor=BEADS[c], edgecolor=INK, lw=2.6 if k in mark else 0.8, zorder=3))
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)


# ---- 場の確かめ ----
def field_check():
    """共通の場の確かめの値を出す"""
    a = all_rows(); first, size = kinds(a); b = same_next(a); o = same_next_open(a); m = mirror(a)
    d = a[np.random.default_rng([FIELD_SEED, 0]).integers(0, len(a), DRAWS)]; db = same_next(d)
    return {
        "rows": len(a), "kinds": len(first), "kinds_no_flip": len(kinds(a, False)[0]),
        "rows_per_kind": {int(s): int((size == s).sum()) for s in np.unique(size)},
        "same_next_mean": float(b.mean()), "same_next_open_mean": float(o.mean()),
        "no_same_rows": int((b == 0).sum()), "no_same_kinds": int((b[first] == 0).sum()), "no_same_open_rows": int((o == 0).sum()),
        "no_same_pct": float((b == 0).mean() * 100), "no_same_open_pct": float((o == 0).mean() * 100),
        "mirror_rows": int(m.sum()), "mirror_kinds": int(m[first].sum()), "longest_run_mean": float(longest_run(a).mean()),
        "draw_first3": ["".join(NAMES[c] for c in r) for r in d[:3]], "draw_first10_same_next": [int(v) for v in db[:10]],
        "draw_same_next_mean": float(db.mean()), "draw_no_same": int((db == 0).sum()),
    }


def rounded(got):
    """小数を四捨五入で4桁にする"""
    return {k: round_half_up(v, 4) if isinstance(v, float) else v for k, v in got.items()}
