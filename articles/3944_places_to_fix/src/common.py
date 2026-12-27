"""共通：フォント・保存先・お手玉の投げ方の共通の場（場の種3933）"""
from pathlib import Path
from itertools import product
from math import erf, gcd, sqrt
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


# ---------------- 共通の場（場の種3933） ----------------
# 1拍に1回、左右の手で交互に投げる。高さ h の玉は、h 拍あとにまた投げる番が来る（奇数なら反対の手、偶数なら同じ手）。
# 0 は、その拍に投げる玉がない手。高さの並びを何度もくり返す。長さ n の並びは、(拍の番号＋高さ) を n で割った余りが
# 全部違えば、同じ拍に2つの玉が落ちず、高さ0の拍には玉が来ず、続けられる。続けられる並びの高さの平均は、玉の数になる（決まりどおり）。
# 並び：始まりの拍を区別する。型：始まりをずらして重なる並びを1つに数え、短い並びのくり返し（4拍の 5151 など）を除く。
FIELD_SEED = 3933
BALLS, TOP = 3, 5              # 玉の数と、高さの上限
SPREAD = 0.12                  # 高さ3の投げの、落ちる時刻のずれの標準偏差（拍）
CATCH = 0.4                    # 受けられるずれの線（拍）
HAND = 0.04                    # 手が投げる時刻のずれの標準偏差（拍）
GAP = 0.5                      # 投げの間の乱れの線（拍）
FOUR = {"3": (3,), "441": (4, 4, 1), "531": (5, 3, 1), "51": (5, 1)}   # ずれの場面で比べる4つの型

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "rows_mean3_3": 25,
    "good_rows_3": 16,
    "types_3": 5,
    "rows_mean3_4": 125,
    "good_rows_4": 49,
    "types_4": 11,
    "rows_mean3_5": 651,
    "good_rows_5": 131,
    "types_5": 26,
    "rows_mean3_6": 3431,
    "good_rows_6": 302,
    "types_6": 47,
    "good_pct_4": 39.2,
    "first3_types_4": ['5520', '5511', '5340'],
    "last3_types_4": ['4440', '4413', '4233'],
    "types_no_top_3_4_5": [12, 42, 156],
    "forms": 10,
    "farthest_throws": 3,
    "colour_back_mean_4": 8.3636,
    "keep_formula_531_pct": 62.2343,
    "air_first3": [-0.3129, 0.554, 0.7479],
    "hand_first3": [1.008, 0.7828, -0.8127],
    "keep_count_531_pct": 62.21,
    "time_run1_throw4": -0.0176,
    "time_sd_throw100": 0.1744,
    "steady30_pct": 68.715,
    "steady100_pct": 19.795,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 並びと型 ----
def all_rows(n, top=TOP, low=0):
    """高さ low〜top を n 拍並べた全部の並び（行＝並び、辞書の順）"""
    return np.indices((top - low + 1,) * n).reshape(n, -1).T + low


def can_go_on(rows):
    """続けられるか（行ごとの真偽）"""
    rows = np.asarray(rows); n = rows.shape[1]
    land = np.sort((rows + np.arange(n)) % n, axis=1)
    return (land == np.arange(n)).all(axis=1)


def good_rows(n, balls=BALLS, top=TOP, low=0):
    """続けられる並びの全部。balls=None なら玉の数を問わない"""
    rows = all_rows(n, top, low)
    if balls is not None:
        rows = rows[rows.sum(axis=1) == n * balls]
    return rows[can_go_on(rows)]


def turns(s):
    return [s[i:] + s[:i] for i in range(len(s))]


def types(n, balls=BALLS, top=TOP, low=0):
    """型の一覧。始まりをずらした中で、数字の並びがいちばん大きいものを代表にし、大きい順に並べる"""
    out = set()
    for r in good_rows(n, balls, top, low).tolist():
        t = turns(tuple(r))
        if len(set(t)) == n:
            out.add(max(t))
    return sorted(out, reverse=True)


def types_by_formula(n, balls):
    """高さに上限がないときの型の数（式）：長さ d の並びが (balls+1)^d − balls^d 通りあることから、くり返しを引いて n で割る"""
    own = {}
    for d in range(1, n + 1):
        if n % d == 0:
            own[d] = (balls + 1) ** d - balls ** d - sum(v for e, v in own.items() if d % e == 0)
    return own[n] // n


# ---- これから落ちる拍 ----
def coming(s):
    """並び s を始める直前の、これから落ちる拍。k 拍あとに落ちる玉があれば k 番目のビットを立てる（始める拍が0番目）"""
    n = len(s); back = max(s) + n
    return sum(1 << (k + s[k % n]) for k in range(-back, 0) if k + s[k % n] >= 0)


def next_throws(st, top=TOP):
    """いまの「これから落ちる拍」で投げられる高さと、投げたあとの「これから落ちる拍」。玉が来ない拍は高さ0だけ"""
    if not st & 1:
        return [(0, st >> 1)]
    return [(h, st >> 1 | 1 << (h - 1)) for h in range(1, top + 1) if not (st >> h) & 1]


def basic(balls=BALLS):
    """基本の形：同じ高さを続けているときの「これから落ちる拍」（3個なら、次の3拍に1つずつ）"""
    return (1 << balls) - 1


def throws_from(st0, top=TOP):
    """st0 から始めて、それぞれの形に着くまでの、いちばん少ない投げの数"""
    far, line = {st0: 0}, [st0]
    for st in line:
        for _, to in next_throws(st, top):
            if to not in far:
                far[to] = far[st] + 1; line.append(to)
    return far


# ---- 玉の道 ----
def paths(s):
    """玉がたどる道ごとの玉の数。道＝同じ玉が投げられる、型の中の拍の集まり。高さ0の拍は入れない"""
    n = len(s); seen, out = set(), []
    for i in range(n):
        if s[i] == 0 or i in seen:
            continue
        total, x = 0, i
        while x not in seen:
            seen.add(x); total += s[x]; x = (x + s[x]) % n
        out.append(total // n)
    return sorted(out, reverse=True)


def colour_back(s):
    """玉の色が全部違うとき、これから落ちる玉の色の並びまで初めてもとに戻る拍"""
    k = 1
    for a in paths(s):
        k = k * a // gcd(k, a)
    return len(s) * k


# ---- ずれ ----
def spread_of(h, power=1.0, spread=SPREAD):
    """高さ h の投げのずれの標準偏差。power=1 は高さに比例、0 は高さによらず同じ。どちらも高さ3で spread"""
    return spread * (np.asarray(h, dtype=float) / 3) ** power


def inside(line, sd):
    """左右対称の山の形（正規分布）で、ずれが線の内側に入る割合（式）"""
    return erf(line / sd / sqrt(2))


def keep_by_formula(s, throws=30, power=1.0, line=CATCH, spread=SPREAD):
    """throws 回投げて、一度も受けそこなわない割合（式。1回ごとのずれが互いに関わらないとき）"""
    p = 1.0
    for i in range(throws):
        h = s[i % len(s)]
        if h:
            p *= inside(line, float(spread_of(h, power, spread)))
    return p


def keep_by_count(s, z, power=1.0, line=CATCH, spread=SPREAD):
    """同じものを乱数で数える。z は（回, 投げ）の標準正規の表。回ごとの真偽を返す"""
    h = np.array([s[i % len(s)] for i in range(z.shape[1])])
    return (np.abs(z * spread_of(h, power, spread)) < line).all(axis=1)


def hand_times(s, follow, air, hand, power=1.0, spread=SPREAD, hand_sd=HAND):
    """投げる時刻の、拍からのずれ（拍）。投げる時刻＝follow×落ちてきた玉のずれ＋手のずれ、落ちる時刻のずれ＝投げた時刻のずれ＋空中のずれ。
    air・hand は（回, 投げ）の標準正規の表。はじめに手に持っている玉のずれは0。高さ0の拍は、手のずれだけを入れる"""
    runs, n = air.shape
    t, land = np.zeros((runs, n)), np.zeros((runs, n + max(s) + 1))
    for i in range(n):
        h = s[i % len(s)]
        t[:, i] = follow * land[:, i] + hand_sd * hand[:, i]
        if h:
            land[:, i + h] = t[:, i] + float(spread_of(h, power, spread)) * air[:, i]
    return t


def steady(t, throws, line=GAP):
    """始めの throws 回で、となりの投げの間が1拍から line を超えて外れた所が一度もないか（回ごとの真偽）"""
    return (np.abs(np.diff(t[:, :throws], axis=1)) <= line).all(axis=1)


# ---- 図 ----
def draw_beats(ax, s, beats, colour=BLUE):
    """拍を横に並べ、投げた拍から落ちる拍へ弧を描く。同じ拍に2つ落ちる所は BROWN の×、高さ0の拍は白い丸"""
    n = len(s); land = {}
    for i in range(beats):
        h = s[i % n]
        if h:
            a = np.linspace(0, np.pi, 40)
            ax.plot(i + h / 2 - np.cos(a) * h / 2, np.sin(a) * h / 2, color=colour, lw=1.6)
            land[i + h] = land.get(i + h, 0) + 1
        ax.text(i, -0.55, str(h), ha="center", va="center", color=INK)
        ax.plot(i, 0, "o", ms=7, color=INK, mfc=INK if h else "white", zorder=3)
    for x, k in land.items():
        if k > 1:
            ax.plot(x, 0, "x", ms=13, mew=3, color=BROWN, zorder=4)
    ax.set_ylim(-0.9, max(s) / 2 + 0.3); ax.set_yticks([]); ax.spines["left"].set_visible(False)


# ---- 確かめの値 ----
def field_check():
    """共通の場の確かめの値（丸める前）"""
    got = {}
    for n in (3, 4, 5, 6):
        rows = all_rows(n); rows = rows[rows.sum(axis=1) == n * BALLS]
        got[f"rows_mean3_{n}"] = int(len(rows)); got[f"good_rows_{n}"] = int(can_go_on(rows).sum())
        got[f"types_{n}"] = len(types(n))
    got["good_pct_4"] = 100 * got["good_rows_4"] / got["rows_mean3_4"]
    got["first3_types_4"] = ["".join(map(str, s)) for s in types(4)[:3]]
    got["last3_types_4"] = ["".join(map(str, s)) for s in types(4)[-3:]]
    got["types_no_top_3_4_5"] = [types_by_formula(n, BALLS) for n in (3, 4, 5)]
    far = throws_from(basic())
    got["forms"] = len(far); got["farthest_throws"] = max(far.values())
    got["colour_back_mean_4"] = float(np.mean([colour_back(s) for s in types(4)]))
    got["keep_formula_531_pct"] = 100 * keep_by_formula(FOUR["531"])
    rng = np.random.default_rng(FIELD_SEED)
    air = rng.standard_normal((20_000, 100)); hand = rng.standard_normal((20_000, 100))
    got["air_first3"] = [float(v) for v in air[0, :3]]; got["hand_first3"] = [float(v) for v in hand[0, :3]]
    got["keep_count_531_pct"] = 100 * float(keep_by_count(FOUR["531"], air[:, :30]).mean())
    t = hand_times(FOUR["3"], 0.8, air, hand)
    got["time_run1_throw4"] = float(t[0, 3]); got["time_sd_throw100"] = float(t[:, 99].std())
    got["steady30_pct"] = 100 * float(steady(t, 30).mean()); got["steady100_pct"] = 100 * float(steady(t, 100).mean())
    return got


def rounded(got, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in got.items()}


if __name__ == "__main__":
    raw = field_check(); now = rounded(raw)
    for k in raw:
        print(k, now[k], raw[k], "" if now[k] == FIELD_EXPECTED.get(k) else "← 確かめの値と違う")
    print("全部一致", now == FIELD_EXPECTED)
