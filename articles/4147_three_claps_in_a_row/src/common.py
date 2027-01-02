"""共通：フォント・保存先・手拍子の重なりの共通の場（場の種4137）"""
from pathlib import Path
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


# ---------------- 手拍子の重なり 共通の場 ----------------
FIELD_SEED = 4137
BEATS = 16                     # 1周の拍の数
BEAT_SEC = .25                 # 1拍の秒
LAP_SEC = 2.0                  # 1周を5つ・7つなどに等しく分ける場面の、1周の秒
SHAKE = .020                   # 1人ずつの手のぶれ（標準偏差、秒）
TOGETHER = .030                # 打の間がこの秒より短ければ、1つに聞こえると決める


# ---- 型 ----
# 型は0〜65,535の整数で表す。いちばん下の桁から順に、1拍目・2拍目……16拍目を打つ（1）か打たない（0）か
def grid(beats=BEATS):
    """全部の型の、拍ごとに打つか打たないかの表（型×拍）"""
    return ((np.arange(1 << beats)[:, None] >> np.arange(beats)) & 1).astype(np.int8)


GRID = grid()
COUNT = GRID.sum(1).astype(np.int64)      # 型ごとの、打つ拍の数


def types(hits):
    """1周にちょうど hits 拍を打つ型の全部（小さい整数から順）"""
    return np.flatnonzero(COUNT == hits)


def draw(rng, hits, size):
    """hits 拍の型を、どれも同じ割合ででたらめに選ぶ（types の何番目かを rng.integers で引く）"""
    t = types(hits)
    return t[rng.integers(0, len(t), size)]


def turn(x, shift, beats=BEATS):
    """型の始まりを shift 拍遅らせる。周の終わりからはみ出した打は、周の始めに回る"""
    s = np.asarray(shift) % beats
    return ((x << s) | (x >> (beats - s))) & ((1 << beats) - 1)


def pattern(*beat_numbers):
    """拍の番号（1〜16）から型を作る"""
    return sum(1 << (b - 1) for b in beat_numbers)


def even(hits, beats=BEATS):
    """なるべく等しい間で並べた型（i 番目の打は i×拍の数÷打の数 の端数を切り捨てた拍）"""
    return sum(1 << (i * beats // hits) for i in range(hits))


def show(x, beats=BEATS):
    """型を ●（打つ）と ・（打たない）で書く"""
    return "".join("●" if int(x) >> i & 1 else "・" for i in range(beats))


def longest(value, table=GRID):
    """全部の型の、打つ（value=1）か打たない（value=0）拍がいちばん長く続く数。
    周の終わりと始めはつながっていると見る。1周全部なら拍の数"""
    beats = table.shape[1]
    run = np.zeros(len(table), dtype=np.int64); best = run.copy()
    for i in range(2 * beats):
        run = np.where(table[:, i % beats] == value, run + 1, 0)
        best = np.maximum(best, run)
    return np.minimum(best, beats)


CLAP_RUN = longest(1)          # 続けて打つ拍のいちばん長い数
QUIET_RUN = longest(0)         # だれも打たない拍のいちばん長い数


def repeats(x):
    """1周より短い拍ずらすと同じ型に重なるか（周の中でくり返す型）"""
    x = np.asarray(x)
    return np.any([turn(x, s) == x for s in (1, 2, 4, 8)], axis=0)


def shifted_fill(x, y=None, shifts=range(1, BEATS)):
    """x に、始まりをずらした y（省けば x 自身）を重ねたときの埋まる拍（型×ずらし方）"""
    y = x if y is None else y
    return np.stack([COUNT[x | turn(y, s)] for s in shifts], axis=1)


def union_weights(hits, groups):
    """hits 拍の型をでたらめに groups 組選んで重ねた形が、65,536通りのそれぞれになる割合（数え上げ）"""
    inside = np.array([math.comb(n, hits) for n in range(BEATS + 1)]) / math.comb(BEATS, hits)
    w = inside[COUNT] ** groups               # 重ねた形がその中に収まる割合
    for i in range(BEATS):                    # 小さい形の分を引いて、ちょうどその形になる割合に直す
        w = w.reshape(-1, 2, 1 << i)
        w[:, 1] -= w[:, 0]
        w = w.reshape(-1)
    return w


# ---- 時刻 ----
def split_times(parts, lap=LAP_SEC):
    """1周を parts 個に等しく分けたときの、打の時刻（秒）"""
    return np.arange(parts) * lap / parts


def sounds(times, lap=LAP_SEC, width=TOGETHER):
    """1周の打の時刻（回×打）から、別々に聞こえる打の数。時刻の順に並べ、前の打から width 秒以上あいたら
    新しい打と数える。周の終わりと始めはつながっていると見る"""
    t = np.sort(np.asarray(times) % lap, axis=1)
    gap = np.diff(np.concatenate([t, t[:, :1] + lap], axis=1), axis=1)
    return np.maximum((gap >= width).sum(1), 1)


def carried(rng, runs, claps, keep=0., shake=SHAKE):
    """手のぶれの列（回×打、秒）。前の打のぶれの keep 倍が次の打に残る。どの打もぶれの標準偏差は shake のまま"""
    z = rng.standard_normal((runs, claps))
    for i in range(1, claps):
        z[:, i] = keep * z[:, i - 1] + math.sqrt(1 - keep * keep) * z[:, i]
    return shake * z


# ---- まとめ ----
def half_width(values):
    """平均の、±1.96×標準誤差"""
    a = np.asarray(values, dtype=float)
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    rng = np.random.default_rng(FIELD_SEED)
    first = draw(rng, 8, 3)                   # 8拍の型を3つ
    many = draw(rng, 6, (20000, 2))           # 6拍の型を2つずつ、20,000組
    shake = SHAKE * rng.standard_normal(20000)
    x = types(8); f = shifted_fill(x)
    return {
        "number_4_5_6_8_10": [int(len(types(k))) for k in (4, 5, 6, 8, 10)],
        "repeat_4_5_6_8": [int(repeats(types(k)).sum()) for k in (4, 5, 6, 8)],
        "even_5_6_8": [int(even(k)) for k in (5, 6, 8)],
        "first_three_types": [int(v) for v in first],
        "first_three_hits_1": [i + 1 for i in range(BEATS) if first[0] >> i & 1],
        "first_three_best_worst": [int(v) for t in first for v in (shifted_fill(t[None]).max(), shifted_fill(t[None]).min())],
        "sum_two_groups_fill": int(COUNT[many[:, 0] | many[:, 1]].sum()),
        "mean_two_groups_fill": float(COUNT[many[:, 0] | many[:, 1]].mean()),
        "shake_first3_ms": [float(v) * 1000 for v in shake[:3]], "shake_sd_ms": float(shake.std(ddof=1)) * 1000,
        "mean_fill_8": float(f.mean()), "clap_run_mean_8": float(CLAP_RUN[x].mean()), "quiet_run_mean_5": float(QUIET_RUN[types(5)].mean()),
        "union_weight_sum": float(union_weights(6, 2).sum())}


FIELD_EXPECTED = {
    "number_4_5_6_8_10": [1820, 4368, 8008, 12870, 8008],
    "repeat_4_5_6_8": [28, 0, 56, 70],
    "even_5_6_8": [4681, 9509, 21845],
    "first_three_types": [46673, 22165, 48262],
    "first_three_hits_1": [1, 5, 7, 10, 11, 13, 14, 16],
    "first_three_best_worst": [14, 11, 15, 10, 14, 11],
    "sum_two_groups_fill": 194913,
    "mean_two_groups_fill": 9.7457,
    "shake_first3_ms": [44.1976, 6.7067, -5.2737],
    "shake_sd_ms": 19.9929,
    "mean_fill_8": 12.2667,
    "clap_run_mean_8": 3.4389,
    "quiet_run_mean_5": 5.6081,
    "union_weight_sum": 1.0,
}
