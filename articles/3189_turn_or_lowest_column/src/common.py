"""共通：フォント・保存先・段違いに並べる画面の共通の場（場の種3189）"""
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


# ---------------- 共通の場（場の種3189） ----------------
# 高さの違う架空の枠を、幅の同じ列に上から積む画面を20,000通り作る。1通りは100枚で、枠の高さは100〜400の整数（どれも同じ割合）。
# 枠と枠の間は0。列の高さ＝その列の枠の高さの合計。画面の長さ＝いちばん高い列の高さ。列の差＝いちばん高い列−いちばん低い列。
FIELD_SEED = 3189
SETS = 20000                             # 並びの数（どの決まり・どの列の数でも同じ並びを使う）
FRAMES = 100                             # 1つの並びの枠の数
FRAMES_MAX = 200                         # 引いておく枠の数（100枚の並びは、200枚の並びの頭）
COLS = 3                                 # 主な列の数
LO, HI = 100, 400                        # 枠の高さのいちばん低い値と高い値
RULES = ("turn", "low", "small")         # 順番に入れる・いちばん低い列へ入れる・差を小さくする

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first8_height": [364, 315, 332, 275, 315, 381, 159, 201],
    "set1_sum": 24951,
    "mean_height": 250.04,
    "turn_set1_first12_col": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
    "turn_set1_columns": [8923, 8310, 7718],
    "turn_gap": 882.2205,
    "turn_length": 8777.3337,
    "turn_gap_10": 367.8898,
    "turn_gap_30": 467.644,
    "low_set1_first12_col": [1, 2, 3, 2, 3, 1, 2, 3, 1, 2, 3, 1],
    "low_set1_columns": [8378, 8371, 8202],
    "low_gap": 193.6953,
    "low_length": 8434.6898,
    "low_gap_10": 192.6383,
    "low_gap_30": 193.1981,
    "small_set1_first12_col": [1, 2, 3, 3, 1, 2, 1, 2, 3, 2, 1, 3],
    "small_set1_columns": [8287, 8286, 8378],
    "small_gap": 100.0056,
    "small_length": 8400.5053,
    "small_gap_10": 104.7475,
    "small_gap_30": 16.2379,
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


def ratio_band(a, b):
    """並びごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。並びを1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ並びでの2つの割合の差 a÷b − c÷d と幅。並びごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """並びごとの値の列 cols の平均から fn で出す値と、並びを選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def make_field(seed=FIELD_SEED, sets=SETS, frames=FRAMES, bend=1.0):
    """枠の高さ［並び×枠］。bend を2にすると、同じ乱数のまま低い枠が多くなる（確かめ用）"""
    u = np.random.default_rng([seed, 0]).random((sets, FRAMES_MAX))[:, :frames]
    return LO + np.floor((HI - LO + 1) * u ** bend).astype(np.int64)


# ---- 列の決め方（どれも「その枠がどの列に入るか」［並び×枠］を返す。列は左から0・1・2…） ----
def by_turn(H, c=COLS):
    """順番に入れる：1枚目から左の列、次の列…と1枚ずつ回す"""
    return np.broadcast_to(np.arange(H.shape[1]) % c, H.shape).copy()


def by_low(H, c=COLS):
    """いちばん低い列へ入れる：並びの順に、そのとき高さのいちばん低い列へ入れる（同じ高さなら左の列）"""
    N, n = H.shape; r = np.arange(N); s = np.zeros((N, c), H.dtype); col = np.empty((N, n), np.int64)
    for i in range(n):
        j = s.argmin(1); col[:, i] = j; s[r, j] += H[:, i]
    return col


def by_small(H, c=COLS):
    """差を小さくする：全部の枠を見て、高い枠から順に、いちばん低い列へ割り当てる（同じ高さなら並びで先の枠から）。
    列の中では並びの順に積む。差がいちばん小さい分け方とは限らない"""
    o = np.argsort(-H, axis=1, kind="stable"); col = np.empty(H.shape, np.int64)
    np.put_along_axis(col, o, by_low(np.take_along_axis(H, o, 1), c), 1)
    return col


PLACE = {"turn": by_turn, "low": by_low, "small": by_small}


# ---- 置いたあとの場所と列の高さ ----
def stack(H, col, c=COLS):
    """枠の上の端の位置［並び×枠］（画面の上が0、下へ行くほど大きい）と、列の高さ［並び×列］"""
    top = np.empty(H.shape, H.dtype); s = np.empty((len(H), c), H.dtype)
    for j in range(c):
        m = np.where(col == j, H, 0); cum = np.cumsum(m, 1)
        top = np.where(col == j, cum - m, top); s[:, j] = cum[:, -1]
    return top, s


def gap(s):
    """列の差（いちばん高い列−いちばん低い列）"""
    return s.max(1) - s.min(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    H = make_field(); g = {"first8_height": H[0, :8].tolist(), "set1_sum": int(H[0].sum()), "mean_height": float(H.mean())}
    for k in RULES:
        col = PLACE[k](H); top, s = stack(H, col)
        g[k + "_set1_first12_col"] = (col[0, :12] + 1).tolist(); g[k + "_set1_columns"] = s[0].tolist()
        g[k + "_gap"] = float(gap(s).mean()); g[k + "_length"] = float(s.max(1).mean())
        for n in (10, 30):
            g["%s_gap_%d" % (k, n)] = float(gap(stack(H[:, :n], PLACE[k](H[:, :n]))[1]).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
