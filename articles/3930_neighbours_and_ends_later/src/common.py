"""共通：フォント・保存先・組みひもの糸の道の共通の場（場の種3921）"""
from pathlib import Path
from itertools import permutations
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


# ---------------- 共通の場（場の種3921） ----------------
# 7本の糸を横に並べる。場所は左から0〜6、糸の番号は始めにいた場所の番号。line[場所]＝そこにいる糸。
# 決まりどおりの組み方：1手目（番号0）から、左端の糸を真ん中へ、右端の糸を真ん中へ、と交互に移す。
#   移した糸は途中の糸を順に越し、越された糸は端の側へ1つずつずれる。7本なら1手で3本を越す。
# でたらめな組み方：1手ごとに、となりどうしの場所6か所から同じ割合で1か所を選び、そこの2本を入れかえる。1手で越すのは1回。
# 2つの組み方は「1手」の中身が違う（越す回数が3回と1回）。手数でなく越す回数で比べるときは、そう書く。
FIELD_SEED = 3921
N = 7                    # 糸の本数
RUNS, MOVES = 20_000, 240   # でたらめな組み方のくり返しと、1本のひもの手数

FIELD_EXPECTED = {       # field_check() の値を四捨五入で小数4桁にしたもの
    "rule_move_1_to_3": [1, 2, 3, 0, 4, 5, 6, 1, 2, 3, 6, 0, 4, 5, 2, 3, 6, 1, 0, 4, 5],
    "rule_back_moves_3_5_7_9": [6, 10, 14, 18],
    "first12_spots": [1, 3, 5, 1, 2, 4, 4, 2, 3, 1, 5, 3],
    "first_line_after_60": [2, 1, 3, 5, 4, 6, 0],
    "first_line_after_240": [2, 0, 6, 1, 4, 5, 3],
    "mean_spot_all": 2.4994,
    "swaps_back_10_20_40_80": [4.5337, 6.3843, 8.4299, 9.9716],
    "one_ring_pct_60_61": 12.365,
    "home_pct_after_60": 16.2807,
    "exact_swaps_back_10_20_40": [4.5449, 6.4049, 8.4323],
    "exact_home_pct_after_60": 16.1967,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 決まりどおりの組み方 ----
def carry(n, side, to):
    """端の糸（side：0＝左、1＝右）を場所 to へ移す1手。返り値 g を使い、新しい並び＝前の並び[g]"""
    g = list(range(n))
    g.insert(to, g.pop(0 if side == 0 else n - 1))
    return np.array(g)


def goal(n, t, ahead=0):
    """t 手目（0始まり）に移す糸の側と、移す先。ahead＝1 なら1つ先まで、−1 なら1つ手前で止める"""
    if t % 2 == 0:
        return 0, int(np.clip(n // 2 + ahead, 0, n - 1))
    return 1, int(np.clip((n - 1) // 2 - ahead, 0, n - 1))


def rule_lines(n, moves, ahead=0, slips=None, skips=()):
    """決まりどおりに組んだ並びの記録（moves＋1 行）。slips は {手の番号: ずらす量}、skips は飛ばす手の番号（側の順はそのまま進む）"""
    line, out = np.arange(n), [np.arange(n)]
    for t in range(moves):
        if t not in skips:
            line = line[carry(n, *goal(n, t, ahead + (slips or {}).get(t, 0)))]
        out.append(line)
    return np.array(out)


def back_to_start(n, ahead=0, limit=100_000):
    """決まりどおりに組んで、始めの並びに初めて戻る手数。次に移す側も始めと同じ（偶数の手数）になる所で数える"""
    pair = carry(n, *goal(n, 0, ahead))[carry(n, *goal(n, 1, ahead))]
    line = np.arange(n)
    for k in range(1, limit):
        line = line[pair]
        if (line == np.arange(n)).all():
            return 2 * k
    raise RuntimeError("戻らない")


# ---- でたらめな組み方 ----
def draw_spots(rng, n, runs, moves, no_repeat=False):
    """1手ごとに入れかえる場所（0〜n−2。場所 i と i＋1 を入れかえる）。no_repeat なら前の手と同じ場所を選ばない"""
    if not no_repeat:
        return rng.integers(0, n - 1, size=(runs, moves), dtype=np.int8)
    out = np.empty((runs, moves), dtype=np.int8)
    out[:, 0] = rng.integers(0, n - 1, size=runs)
    for t in range(1, moves):
        k = rng.integers(0, n - 2, size=runs)
        out[:, t] = k + (k >= out[:, t - 1])
    return out


def weave(spots, n):
    """場所の表どおりに組んだ並びの記録：[ひも, 手（0〜手数）, 場所]＝糸の番号"""
    runs, moves = spots.shape
    out = np.empty((runs, moves + 1, n), dtype=np.int8)
    line = np.tile(np.arange(n, dtype=np.int8), (runs, 1)); out[:, 0] = line
    r = np.arange(runs)
    for t in range(moves):
        i = spots[:, t].astype(np.int64)
        a, b = line[r, i].copy(), line[r, i + 1].copy()
        line[r, i], line[r, i + 1] = b, a
        out[:, t + 1] = line
    return out


def make_field(seed=FIELD_SEED, n=N, runs=RUNS, moves=MOVES):
    """共通の場：場所の表と、並びの記録"""
    spots = draw_spots(np.random.default_rng(seed), n, runs, moves)
    return spots, weave(spots, n)


class AllLines:
    """n 本の並び n! 通りを全部持ち、でたらめな組み方で、手数ごとにどの並びにいる割合が何かを足し算だけで出す（乱数なし）"""

    def __init__(self, n):
        self.n = n
        self.lines = np.array(list(permutations(range(n))), dtype=np.int8)   # 0番が始めの並び
        self.key = 10 ** np.arange(n - 1, -1, -1, dtype=np.int64)
        self.code = self.lines.astype(np.int64) @ self.key                   # 小さい順に並んでいる
        self.after = [self.move(carry_swap(n, i)) for i in range(n - 1)]

    def move(self, g):
        """並び→並び[g] の移り先の番号"""
        return np.searchsorted(self.code, self.lines[:, g].astype(np.int64) @ self.key)

    def start(self):
        p = np.zeros(len(self.lines)); p[0] = 1.0
        return p

    def spread(self, moves):
        """でたらめに 0〜moves 手組んだあとの割合を順に返す"""
        p = self.start(); yield p
        for _ in range(moves):
            p = sum(p[a] for a in self.after) / (self.n - 1)   # 入れかえは2回で元に戻るので、移り先＝移り元
            yield p


def carry_swap(n, i):
    g = np.arange(n); g[i], g[i + 1] = i + 1, i
    return g


# ---- 数え方 ----
def rings(lines):
    """始めと終わりの端を同じ場所どうしでつないだときの輪の数（並びごと）"""
    lines = np.asarray(lines).astype(np.int64)
    n = lines.shape[1]
    at = np.tile(np.arange(n), (len(lines), 1)); low = at.copy()
    for _ in range(n):
        at = np.take_along_axis(lines, at, axis=1); low = np.minimum(low, at)
    return (low == np.arange(n)).sum(axis=1)


def swaps_back(lines):
    """となりどうしの入れかえで始めの並びに戻す最少の回数＝左右の順が逆の糸の組の数"""
    lines = np.asarray(lines); n = lines.shape[1]
    return sum((lines[:, i] > lines[:, j]).astype(np.int64) for i in range(n) for j in range(i + 1, n))


def places(lines):
    """並びの記録を、糸ごとの場所に直す（最後の軸：場所→糸 を 糸→場所 に）"""
    return np.argsort(lines, axis=-1).astype(np.int8)


def left_after_pull(spots, over):
    """引っぱったあとに残る重なりの数。同じ場所の上下が逆の重なりが、となりの場所の重なりをはさまずに続くと2つとも消える。
    離れた場所（2つ以上となり）の重なりは、はさまっていてもじゃまをしない。消えたあとに続いた組も消える"""
    out = []
    for i, s in zip(spots, over):
        k = len(out) - 1
        while k >= 0 and abs(out[k][0] - i) > 1:
            k -= 1
        if k >= 0 and out[k][0] == i and out[k][1] != s:
            out.pop(k)
        else:
            out.append((i, s))
    return len(out)


def field_check():
    """共通の場の確かめの値"""
    spots, h = make_field()
    end60 = h[:, 60]
    got = {
        "rule_move_1_to_3": rule_lines(N, 3)[1:].ravel().tolist(),
        "rule_back_moves_3_5_7_9": [back_to_start(n) for n in (3, 5, 7, 9)],
        "first12_spots": spots[0, :12].tolist(),
        "first_line_after_60": end60[0].tolist(),
        "first_line_after_240": h[0, 240].tolist(),
        "mean_spot_all": float(spots.mean()),
        "swaps_back_10_20_40_80": [float(swaps_back(h[:, t]).mean()) for t in (10, 20, 40, 80)],
        "one_ring_pct_60_61": float(100 * np.mean([(rings(h[:, t]) == 1).mean() for t in (60, 61)])),
        "home_pct_after_60": float(100 * (end60 == np.arange(N)).mean()),
    }
    p = list(AllLines(N).spread(60))
    a = AllLines(N)
    got["exact_swaps_back_10_20_40"] = [float(p[t] @ swaps_back(a.lines)) for t in (10, 20, 40)]
    got["exact_home_pct_after_60"] = float(100 * p[60] @ (a.lines == np.arange(N)).mean(axis=1))
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); print(raw); print(rounded(raw)); print("all_equal", rounded(raw) == FIELD_EXPECTED)
