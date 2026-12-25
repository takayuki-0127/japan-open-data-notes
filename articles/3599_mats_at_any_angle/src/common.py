"""共通：フォント・保存先・敷物の場所取りの共通の場（場の種3597）"""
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


# ---------------- 共通の場（場の種3597） ----------------
# 横30m・縦20mの架空の芝生に、2m角の敷物を1枚持った組が1組ずつ来る。置ける位置は10cm刻みで、向きは芝生のふちに平行。
# まだ入る位置の中から同じ確率で1つ選んで敷き、敷いた物は動かさない。どの位置にも入らなくなったら満員とする。
FIELD_SEED = 3597
RUNS = 1000                   # くり返しの数（1回ごとに空の芝生から始める）
DRAW = 400                    # 1回ごとに引く乱数の数（来た組1つに1つ使う）
WIDTH, DEPTH = 300, 200       # 芝生の横・縦（1マス10cm）
MAT = 20                      # 敷物の1辺（1マス10cm。2m）
TILES = 150                   # すき間なく敷いたときの枚数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_u_1_to_3": [0.7894, 0.2472, 0.6319],
    "run1_mats_1_to_5_x_y": [[250, 142], [112, 43], [267, 112], [214, 45], [32, 25]],
    "run1_full": 82, "run1_open_spots_after_20": 26938,
    "full_runs_1_to_10": [82, 81, 85, 78, 85, 83, 80, 82, 79, 79],
    "all_full": 82390, "mean_full": 82.39, "sd_full": 2.9412, "min_full": 74, "max_full": 92,
    "mean_gap_m2": 270.44, "mean_open_share_after_20_pct": 52.2869,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """回ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の回を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def draw_field(seed=FIELD_SEED, runs=RUNS, draw=DRAW):
    """乱数：u［回×来た順］。来た組1つに、0〜1の値を1つ"""
    return np.random.default_rng([seed, 0]).random((runs, draw))


class Lawn:
    """架空の芝生1枚。sizes は使う敷物の（横, 縦）の一覧、gap は敷物どうしの間にあける幅、
    wrap=True なら左右・上下の端をつないで、端のない芝生にする。長さはすべてマス（ふつうは10cm）。
    敷物の位置は左下の角のマス（x, y）で表す。cover[k][y, x] は、k 番目の大きさの敷物をそこに置くと重なる敷物の数"""

    def __init__(self, sizes=((MAT, MAT),), width=WIDTH, depth=DEPTH, gap=0, wrap=False):
        self.sizes, self.width, self.depth, self.gap, self.wrap = tuple(sizes), width, depth, gap, wrap
        self.cover = [np.zeros((depth, width) if wrap else (depth - b + 1, width - a + 1), np.int16) for a, b in self.sizes]
        self.mats = []                                        # 敷いてある敷物（x, y, 大きさの番号）

    def _change(self, x, y, k, d):
        a, b = self.sizes[k]; g = self.gap
        for (p, q), c in zip(self.sizes, self.cover):         # 左下の角が x−p−g より右、x+a+g より左なら重なる
            if self.wrap:
                c[np.ix_(np.arange(y - q - g + 1, y + b + g) % self.depth, np.arange(x - p - g + 1, x + a + g) % self.width)] += d
            else:
                c[max(0, y - q - g + 1):y + b + g, max(0, x - p - g + 1):x + a + g] += d

    def put(self, x, y, k=0):
        self._change(x, y, k, 1); self.mats.append((x, y, k))

    def take(self, i):
        """i 番目の敷物を片付ける"""
        self._change(*self.mats.pop(i), -1)

    def free(self, k=0):
        """k 番目の大きさの敷物を置ける位置の番号（下の行から、左から右へ数える）"""
        return np.flatnonzero(self.cover[k] == 0)

    def touching(self, k=0, sides=1):
        """置ける位置のうち、ふちかほかの敷物にぴったり付く位置の番号。
        sides=1 は横か縦のどちらか、sides=2 は横と縦の両方で付く位置（1マスずらすと置けなくなる位置を付くと見る）"""
        c = self.cover[k]; side = np.ones(c.shape, bool); updown = np.ones(c.shape, bool)
        side[:, 1:-1] = (c[:, :-2] > 0) | (c[:, 2:] > 0); updown[1:-1] = (c[:-2] > 0) | (c[2:] > 0)
        return np.flatnonzero((side | updown if sides == 1 else side & updown) & (c == 0))

    def pick(self, spots, u, k=0):
        """置ける位置の一覧 spots から、0〜1の値 u で1つ選んで敷く。置けたら True"""
        if len(spots) == 0:
            return False
        s = int(spots[int(u * len(spots))]); w = self.cover[k].shape[1]
        self.put(s % w, s // w, k)
        return True


def fill(u, k=0, lawn=None, start=0, **kw):
    """満員になるまで、来た順にでたらめに敷く。u は来た組ごとの0〜1の値（start 番目から使う）。返り値：芝生"""
    lawn = Lawn(**kw) if lawn is None else lawn
    for v in u[start:]:
        if not lawn.pick(lawn.free(k), v, k):
            return lawn
    raise RuntimeError("乱数が足りない")


def full_counts(u, **kw):
    """回ごとの、満員の枚数"""
    return np.array([len(fill(r, **kw).mats) for r in u])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    u = draw_field(); n, open20 = [], []
    for r in range(RUNS):
        lawn = Lawn(); m = 0
        while True:
            spots = lawn.free()
            if m == 20:
                open20.append(len(spots))
            if not lawn.pick(spots, u[r, m]):
                break
            m += 1
        n.append(m)
        if r == 0:
            first = lawn.mats
    n = np.array(n)
    return {"run1_u_1_to_3": [float(v) for v in u[0, :3]], "run1_mats_1_to_5_x_y": [[int(a), int(b)] for a, b, _ in first[:5]],
            "run1_full": int(n[0]), "run1_open_spots_after_20": int(open20[0]), "full_runs_1_to_10": n[:10].tolist(),
            "all_full": int(n.sum()), "mean_full": float(n.mean()), "sd_full": float(n.std(ddof=1)), "min_full": int(n.min()),
            "max_full": int(n.max()), "mean_gap_m2": float((WIDTH * DEPTH - n * MAT * MAT).mean() / 100),
            "mean_open_share_after_20_pct": float(np.mean(open20) / ((WIDTH - MAT + 1) * (DEPTH - MAT + 1)) * 100)}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
