"""共通：フォント・保存先・注ぎ分けの濃さの共通の場（場の種4089）"""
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


# ---------------- 注ぎ分けの濃さ 共通の場 ----------------
FIELD_SEED = 4089
POT_ML = 400.0                 # 急須のお茶の量
CUPS = 5                       # 杯の数（1杯80ml）
ERR = 0.10                     # 1回の量のぶれ（標準偏差、見込みの量に対する割合）
LOW, HIGH = 0.6, 1.4           # 出始めと出終わりの濃さ（まっすぐな形の平均を1とする）
BEND = 2.2                     # 曲がった形の曲がりの強さ
RUNS = 20000                   # くり返しの基本
POURS = 80                     # 1回分として引く乱数の数（使うのは注ぐ回数の分だけ）
SHAPES = ("line", "late", "early")
SHAPE_NAMES = {"line": "まっすぐな形", "late": "終わりほど急な形", "early": "始めが急な形"}


def flow(v, shape="line", low=LOW, high=HIGH, bend=BEND):
    """注いだ割合 v（0〜1）までに出た色の量（全部で1になるようそろえる）。式で出すので刻みはない"""
    v = np.asarray(v, float)
    if shape == "line":
        rise = v * v / 2; whole = 0.5
    else:
        k = bend if shape == "late" else -bend
        g = lambda x: ((np.exp(k * x) - 1) / k - x) / (math.exp(k) - 1)
        rise = g(v); whole = float(g(1.0))
    return (low * v + (high - low) * rise) / (low + (high - low) * whole)


def dark(v, shape="line", low=LOW, high=HIGH, bend=BEND):
    """注いだ割合 v の瞬間に出るお茶の濃さ（全部の平均を1とする）"""
    v = np.asarray(v, float)
    if shape == "line":
        rise = v; whole = 0.5
    else:
        k = bend if shape == "late" else -bend
        rise = (np.exp(k * v) - 1) / (math.exp(k) - 1)
        whole = float((((math.exp(k) - 1) / k) - 1) / (math.exp(k) - 1))
    return (low + (high - low) * rise) / (low + (high - low) * whole)


def flow_drip(v, times=3.0, tail=0.05, shape="line"):
    """最後の tail の割合だけ、それまでの平均の times 倍の濃さで出る形。始めの (1−tail) はもとの形のまま"""
    v = np.asarray(v, float); cut = 1 - tail; body = float(flow(cut, shape))
    drip = times * body / cut
    y = np.where(v <= cut, flow(np.minimum(v, cut), shape), body + drip * (v - cut))
    return y / (body + drip * tail)


def repeat_order(rounds, cups=CUPS):
    """同じ順のくり返し：1・2・3・4・5・1・2・3・4・5…（番号は0から）"""
    return list(range(cups)) * rounds


def turn_order(rounds, cups=CUPS):
    """折り返し：1・2・3・4・5・5・4・3・2・1・1・2…（番号は0から）"""
    out = []
    for i in range(rounds):
        out += list(range(cups)) if i % 2 == 0 else list(range(cups))[::-1]
    return out


def draw(rng, runs=RUNS):
    """1回の量のぶれのもと。回ごとに POURS 個引き、注ぐ順に始めから使う"""
    return rng.standard_normal((runs, POURS))


def edges(z, plan, err=ERR, tea=1.0, keep=0.0, end="empty"):
    """注ぎ終わりごとの、急須から出た量の合計（400mlを1とする）。plan は1回ごとの見込みの量。
    end：empty＝最後の1回は残りを全部注ぐ、stop＝最後の1回も見込みの量で止める（余れば急須に残る）、
    watch＝毎回、残りを見て、残りの回の割合どおりに分ける。途中で空になったら、そのあとの回は0"""
    plan = np.asarray(plan, float); m = len(plan); top = tea - keep
    if end == "watch":
        left = np.full(len(z), top); e = np.empty((len(z), m)); rest = plan[::-1].cumsum()[::-1]
        for j in range(m):
            q = left * plan[j] / rest[j] * np.maximum(1 + err * z[:, j], 0)
            q = left if j == m - 1 else np.minimum(q, left)
            left = left - q; e[:, j] = top - left
        return e
    e = np.minimum(np.cumsum(plan * np.maximum(1 + err * z[:, :m], 0), 1), top)
    if end == "empty":
        e[:, -1] = top
    return e


def edges_mark(z, plan_body, plan_tail, tail=0.05, err=ERR):
    """残りが tail になった所の印でいったん止め、そこから最後の分を注ぐ。始めの分は印でぴったり終わる"""
    e = edges(z, np.asarray(plan_body, float), err, keep=tail)
    f = edges(z[:, len(plan_body):], np.asarray(plan_tail, float), err, tea=tail)
    return np.concatenate([e, 1 - tail + f], 1)


def add_up(e, y, order, cups=CUPS):
    """注ぎ終わりごとの量の合計 e と色の合計 y を、杯ごとの量と色に分ける"""
    q = np.diff(e, axis=1, prepend=0.0); c = np.diff(y, axis=1, prepend=0.0)
    amount = np.zeros((len(e), cups)); col = np.zeros((len(e), cups))
    for j, cup in enumerate(order):
        amount[:, cup] += q[:, j]; col[:, cup] += c[:, j]
    return amount, col


def pour(z, order, cups=CUPS, share=None, err=ERR, tea=1.0, keep=0.0, end="empty", color=None, **shape):
    """注ぎ分ける。返り値：杯ごとの量（400mlを1とする）と色の量（1つの急須の全部を1とする）。
    share は杯ごとの見込みの量（合計 1−keep。渡さなければ等分）。色は、本当にあるお茶 tea のうち何割を注いだかで決まる"""
    order = np.asarray(order); count = np.bincount(order, minlength=cups)
    share = np.full(cups, (1 - keep) / cups) if share is None else np.asarray(share, float)
    e = edges(z, share[order] / count[order], err, tea, keep, end)
    return add_up(e, (color or (lambda v: flow(v, **shape)))(e / tea) * tea, order, cups)


def gap(amount, col):
    """濃さの開き：いちばん濃い杯÷いちばん薄い杯（回ごと）"""
    c = col / amount
    return c.max(1) / c.min(1)


NO_ERR = np.zeros((1, POURS))


def plain(order, cups=CUPS, **kw):
    """ぶれなしの、杯ごとの濃さ（全部の平均を1とする）"""
    a, c = pour(NO_ERR, order, cups, err=0.0, **kw)
    return (c / a)[0]


# ---- 葉から色が出続ける場（4093）----
STEEP_S = 90.0                 # 葉に残る色が約37%に減るまでの秒（90秒で約63%が出る）
WAIT_S = 30.0                  # 湯を入れてから注ぎ始めるまでの秒
_GX, _GW = np.polynomial.legendre.leggauss(40)


def leaf_cups(times, wait=WAIT_S, steep=STEEP_S, order=None, cups=CUPS, shrink=False):
    """葉から色が出続ける急須を、times 秒で注ぎ切る。杯ごとの濃さを返す。
    注ぐ速さは一定、急須の中はいつも一様。shrink=True は、色の出る速さが残りの湯の割合に比例する決まり。
    刻まずに積分で出す（杯ごとの区切りの間を40点の足し合わせで積む）"""
    order = np.asarray(repeat_order(1, cups) if order is None else order); m = len(order)
    b = np.linspace(0, 1, m + 1); k = times / steep; l0 = math.exp(-wait / steep)
    if not shrink:
        rate = lambda u: l0 * k * np.exp(-k * u)                       # 急須に出てくる色（u＝注いだ割合）
        weight = lambda u: 1 / (1 - u)
    else:
        rate = lambda u: l0 * k * (1 - u) * np.exp(-k * (u - u * u / 2))
        weight = lambda u: 1 / (1 - u)
    def part(lo, hi, f):
        u = lo + (hi - lo) * (_GX + 1) / 2
        return float((f(u) * _GW).sum() * (hi - lo) / 2)
    got = np.empty(m)
    for i in range(m):
        v1, v2 = b[i], b[i + 1]
        s = (1 - l0) * (v2 - v1)
        for j in range(i):
            s += part(b[j], b[j + 1], lambda u: rate(u) * weight(u) * (v2 - v1))
        s += part(v1, v2, lambda u: rate(u) * weight(u) * (v2 - u))
        got[i] = s
    return np.bincount(order, got, cups) / np.bincount(order, np.full(m, 1 / m), cups)


def half_width(x, axis=0):
    """平均の幅（±1.96×標準誤差）"""
    x = np.asarray(x, float)
    return 1.96 * x.std(axis, ddof=1) / math.sqrt(x.shape[axis])


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    r = lambda v: [r(x) for x in v] if isinstance(v, (list, tuple)) else (v if isinstance(v, int) else round_half_up(v, nd))
    return {k: r(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）を出す"""
    z = draw(np.random.default_rng(FIELD_SEED)); got = {}
    got["z_first3"] = [float(v) for v in z[0, :3]]
    got["plain_once_line"] = [float(v) for v in plain(repeat_order(1))]
    for s in SHAPES:
        got["plain_once_gap_" + s] = float(np.ptp(plain(repeat_order(1), shape=s)) / plain(repeat_order(1), shape=s).min() + 1)
    a, c = pour(z, turn_order(2))
    got["run1_turn2_ml"] = [float(v) for v in a[0] * POT_ML]
    got["run1_turn2_dark"] = [float(v) for v in (c / a)[0]]
    got["run1_turn2_gap"] = float(gap(a, c)[0])
    got["mean_amount_gap_turn2"] = float((a.max(1) / a.min(1)).mean())
    for s in SHAPES:
        for name, o in (("once", repeat_order(1)), ("turn2", turn_order(2)), ("repeat4", repeat_order(4))):
            got["mean_gap_%s_%s" % (name, s)] = float(gap(*pour(z, o, shape=s)).mean())
    got["leaf_30s_10_40"] = [float(v[-1] / v[0]) for v in (leaf_cups(10), leaf_cups(40))]
    return got


FIELD_EXPECTED = {
    "z_first3": [-1.1047, -0.4258, 2.1542], "plain_once_line": [0.68, 0.84, 1.0, 1.16, 1.32],
    "plain_once_gap_line": 1.9412, "plain_once_gap_late": 1.9634, "plain_once_gap_early": 1.7808,
    "run1_turn2_ml": [74.0138, 78.2612, 95.6235, 78.515, 73.5865],
    "run1_turn2_dark": [1.0126, 1.0024, 0.9929, 0.9873, 1.0075], "run1_turn2_gap": 1.0256,
    "mean_amount_gap_turn2": 1.2684,
    "mean_gap_once_line": 1.9411, "mean_gap_turn2_line": 1.0797, "mean_gap_repeat4_line": 1.1758,
    "mean_gap_once_late": 1.9648, "mean_gap_turn2_late": 1.2021, "mean_gap_repeat4_late": 1.2058,
    "mean_gap_once_early": 1.7811, "mean_gap_turn2_early": 1.1694, "mean_gap_repeat4_early": 1.1519,
    "leaf_30s_10_40": [1.6328, 2.8706],
}
