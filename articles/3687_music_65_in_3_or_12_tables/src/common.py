"""共通：フォント・保存先・会場の話し声の共通の場（場の種3681）"""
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


# ---------------- 共通の場（場の種3681） ----------------
# 15m×10mの架空の部屋に4人の卓を12卓、でたらめに置く。どの卓でも1人が話す。
# まわりの声（ほかの卓の話し声の合計）が45デシベルを超えると、超えた分の半分だけ声を上げる。上げた声が、ほかの卓のまわりの声になる。
FIELD_SEED = 3681
ROOMS = 2000                  # 部屋の数（1つの部屋ごとに、卓の場所を引き直す）
SIZE = (15.0, 10.0)           # 部屋の横と縦（m）
WALL = 1.0                    # 卓の真ん中は、壁からこれ以上離す（m）
GAP = 1.5                     # 卓の真ん中どうしの、いちばん短い間（m）
TABLES = 12                   # 卓の数
MOST = 24                     # 場所を決めておく卓の数。n卓の部屋は、前からn卓を使う
TRIES = 600                   # 1つの部屋で引いておく、場所の候補の数
QUIET = 60.0                  # 静かなときの声（話し手から1mの所で、デシベル）
START = 45.0                  # まわりの声がこれを超えると、声を上げる（デシベル）
SLOPE = 0.5                   # 超えた分の何割だけ声を上げるか
CAP = 90.0                    # 出せる声の上限（1mの所で、デシベル）
EVEN_AT = 4.5                 # はね返って部屋全体に広がる分は、話し手からこの距離に直接届く分と同じ大きさ（m）
LISTEN = 0.6                  # 話し手から、向かいの聞く人まで（m）
LINE = 3.0                    # 相手の声がまわりの声よりこれ以上大きければ「聞こえる」（デシベル）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "room1_table_1_to_3_xy": [4.5975, 8.2621, 11.4492, 6.9167, 8.5594, 8.165],
    "room1_table24_xy": [6.756, 1.7158],
    "room1_around_1_to_5": [76.3983, 76.4524, 76.7019, 75.628, 75.1436],
    "room1_voice_1_to_5": [75.6991, 75.7262, 75.851, 75.314, 75.0718],
    "room1_heard": 12,
    "mean_around": 76.8889,
    "mean_voice": 75.9445,
    "mean_around_no_raise": 60.8508,
    "all_heard": 19412,
    "heard_percent": 80.8833,
    "limit_around": 77.8739,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """部屋ごとの値の列 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """部屋ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の部屋を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


def to_db(power):
    """音の強さ → デシベル"""
    return 10 * np.log10(power)


def to_power(db):
    """デシベル → 音の強さ"""
    return 10 ** (np.asarray(db, float) / 10)


# ---- 場を作る ----
def draw_field(seed=FIELD_SEED, rooms=ROOMS):
    """乱数：場所の候補［部屋×候補600×（横・縦）］、0〜1の値"""
    return np.random.default_rng([seed, 0]).random((rooms, TRIES, 2))


def place_tables(u, n=MOST, gap=GAP, size=SIZE, wall=WALL, half=False):
    """候補を前から順に見て、先に決めた卓の真ん中から gap 以上離れていれば、そこに卓を置く。n卓置けたら終わり。
    half=True なら、横を左半分（壁ぎわ wall から部屋の真ん中まで）に縮める。返り値：卓の場所［部屋×n×2］（m）"""
    span = np.array([(size[0] - 2 * wall) * (0.5 if half else 1.0), size[1] - 2 * wall])
    p = wall + u * span; rooms = len(u); xy = np.full((rooms, n, 2), 1e6); count = np.zeros(rooms, np.int64)
    for t in range(p.shape[1]):
        near = ((xy - p[:, t:t + 1]) ** 2).sum(2).min(1) < gap * gap
        r = np.flatnonzero(~near & (count < n))
        xy[r, count[r]] = p[r, t]; count[r] += 1
        if (count == n).all():
            return xy
    raise RuntimeError("候補が足りない")


def reach(to_xy, from_xy, even_at=EVEN_AT, same=True, floor=0.0):
    """声の届き方［部屋×聞く所×話す卓］：1mの所の声の強さの何倍で届くか＝1÷距離²＋はね返る分（1÷even_at²、部屋のどこでも同じ）。
    same=True なら聞く所と話す卓が同じ並びで、自分の卓は0にする。floor より近い距離は floor とみなす"""
    d2 = ((to_xy[:, :, None] - from_xy[:, None]) ** 2).sum(3)
    if same:
        i = np.arange(d2.shape[1]); d2[:, i, i] = 1.0
    g = 1 / np.maximum(d2, floor * floor) + 1 / even_at ** 2
    if same:
        g[:, i, i] = 0.0
    return g


# ---- 声の上げ合い ----
def settle(g, quiet=QUIET, slope=SLOPE, start=START, cap=CAP, music=None):
    """声の上げ合いが落ち着いた所を出す。どの卓も静かなときの声から始め、まわりの声を見て声を決め直すのを、
    動きが1兆分の1デシベルより小さくなるまでくり返す。quiet・slope は卓ごとの値［部屋×卓］でもよい。slope=0 なら声を上げない。
    music は、部屋のどこでも同じ大きさで鳴る曲（デシベル）。返り値：around（まわりの声）、voice（1mの所の話し声）［部屋×卓］"""
    shape = g.shape[:2]; quiet = np.broadcast_to(np.asarray(quiet, float), shape); extra = 0.0 if music is None else to_power(music)
    voice = quiet.copy()
    for _ in range(2000):
        around = to_db(np.maximum(np.einsum("rij,rj->ri", g, to_power(voice)) + extra, 1e-12))
        new = np.minimum(quiet + slope * np.maximum(around - start, 0), cap)
        move = np.abs(new - voice).max(); voice = new
        if move < 1e-12:
            return around, voice
    raise RuntimeError("落ち着かない")


def margin(around, voice, listen=LISTEN):
    """相手の声（話し手から listen の所に直接届く分）が、まわりの声より何デシベル大きいか"""
    return voice - 20 * np.log10(listen) - around


def heard(around, voice, line=LINE, listen=LISTEN):
    """聞こえる卓なら True"""
    return margin(around, voice, listen) >= line


def limit_around(line=LINE, listen=LISTEN, slope=SLOPE):
    """式：どの卓も同じ決まりで声を上げるとき、まわりの声がこれ以下の卓が「聞こえる」（上限の声に当たらないとき）"""
    return (QUIET - slope * START - 20 * np.log10(listen) - line) / (1 - slope)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    xy = place_tables(draw_field()); g = reach(xy[:, :TABLES], xy[:, :TABLES])
    a, v = settle(g); a0, _ = settle(g, slope=0.0); h = heard(a, v)
    return {
        "room1_table_1_to_3_xy": [float(x) for x in xy[0, :3].ravel()],
        "room1_table24_xy": [float(x) for x in xy[0, -1]],
        "room1_around_1_to_5": [float(x) for x in a[0, :5]],
        "room1_voice_1_to_5": [float(x) for x in v[0, :5]],
        "room1_heard": int(h[0].sum()),
        "mean_around": float(a.mean()), "mean_voice": float(v.mean()),
        "mean_around_no_raise": float(a0.mean()),
        "all_heard": int(h.sum()), "heard_percent": float(h.mean() * 100),
        "limit_around": float(limit_around()),
    }


def rounded(got, nd=4):
    """field_check() の値を四捨五入でそろえる（整数はそのまま）"""
    f = lambda x: x if isinstance(x, int) else round_half_up(x, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in got.items()}
