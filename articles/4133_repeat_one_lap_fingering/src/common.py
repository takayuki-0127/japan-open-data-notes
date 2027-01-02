"""共通：フォント・保存先・鍵盤の指使いの共通の場（場の種4125）"""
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


# ---------------- 鍵盤の指使い 共通の場 ----------------
FIELD_SEED = 4125
KEYS = 22                      # 旋律が動く範囲（白い鍵の数）。鍵盤はこの外にも続く
NOTES = 64                     # 1曲の音の数
TUNES = 4000                   # 曲の数
WIDTH = 5                      # 1か所に置いた手が届く、隣り合う鍵の数
STEP = (.15, .50, .35)         # とばないときの、同じ音・隣・2つ隣の割合
LEAP = .10                     # 3〜7鍵とぶ割合
FAR = 9999                     # 置けない場所の印


# ---- 旋律 ----
def melody(rng, tunes=TUNES, notes=NOTES, leap=LEAP, step=STEP, keep=.5, center=0.):
    """旋律（曲×音の表。鍵の番号は0〜21で、大きいほど高い）。
    乱数の順：始めの音（7〜14のどれか）を曲の数だけ、次に 曲×（音−1）×3 個の 0〜1 の数。
    3つの数は、とぶかどうか・何鍵動くか・上か下か に使う。22鍵の外へ出るときは逆へ動く。
    keep は、前に動いた向きをそのまま続ける割合（0.5なら前の向きに関係しない）。
    center は、真ん中の高さから1鍵離れるごとに、戻る向きへ動く割合をどれだけ増やすか"""
    x = rng.integers(7, 15, tunes)
    u = rng.random((tunes, notes - 1, 3))
    size = np.where(u[..., 1] < step[0], 0, np.where(u[..., 1] < step[0] + step[1], 1, 2))
    size = np.where(u[..., 0] < leap, 3 + np.floor(u[..., 1] * 5).astype(int), size)
    out = np.empty((tunes, notes), dtype=np.int64)
    out[:, 0] = x
    way = np.zeros(tunes, dtype=np.int64)          # 前に動いた向き（まだ動いていなければ0）
    for i in range(1, notes):
        up = np.where(way > 0, keep, np.where(way < 0, 1 - keep, .5)) - center * (x - (KEYS - 1) / 2)
        s = np.where(u[:, i - 1, 2] < up, 1, -1)
        d = size[:, i - 1]
        y = x + s * d
        s = np.where((y < 0) | (y >= KEYS), -s, s)
        y = x + s * d
        way = np.where(d > 0, s, way)
        out[:, i] = x = y
    return out


WALKS = {                      # 歩き方を変えた確かめ
    "この場": {},
    "細かい（隣70%・とぶ5%）": dict(step=(.15, .70, .15), leap=.05),
    "大きい（2つ隣60%・とぶ20%）": dict(step=(.10, .30, .60), leap=.20),
    "向きを続ける（7割は前と同じ向き）": dict(keep=.7),
    "行き来する（3割だけ前と同じ向き）": dict(keep=.3),
    "真ん中へ戻る": dict(center=.04),
}


# ---- 最少の置き直し ----
def places(tunes, width=WIDTH, below=0):
    """続けて弾ける所まで弾いてから置き直す。返り値：各音で新しく手を置いたか（始めの1回も True）。
    below は、その音と一緒に弾く下の鍵が何鍵下か（1つの数か、曲×音の表。0なら1音だけ）"""
    m = np.asarray(tunes)
    under = m - np.broadcast_to(below, m.shape)
    new = np.zeros(m.shape, dtype=bool)
    new[:, 0] = True
    lo, hi = under[:, 0].copy(), m[:, 0].copy()
    for i in range(1, m.shape[1]):
        a, b = np.minimum(lo, under[:, i]), np.maximum(hi, m[:, i])
        cut = b - a > width - 1
        lo, hi = np.where(cut, under[:, i], a), np.where(cut, m[:, i], b)
        new[:, i] = cut
    return new


def fewest(tunes, width=WIDTH, below=0):
    """1曲ごとの最少の置き直し（始めに手を置くのは数えない）"""
    return places(tunes, width, below).sum(1) - 1


# ---- 決まりどおりに置く ----
def follow(tunes, rule="middle", look=0, width=WIDTH, pick="middle"):
    """1音ずつ進み、手の外の音が来たときだけ、決まりで置き直す。返り値：置き直しの回数。
    middle：その音を真ん中の指で取る　edge：外れた音に端の指が届く所まで動かす
    cross：上へ外れたら親指、下へ外れたら小指で取る（その先へいちばん長く届く側）
    ahead：先の look 音まで見て、続けて入る音がいちばん多い所に置く。
    置ける所がいくつもあれば、pick で真ん中（middle）・いちばん低い所（low）・いちばん高い所（high）・前の場所に近い所（near）"""
    m = np.asarray(tunes); n, t = m.shape
    p = np.full(n, FAR); count = np.zeros(n, dtype=np.int64)
    for i in range(t):
        x = m[:, i]
        out = (p > x) | (x >= p + width)
        first = p == FAR
        if rule == "middle" or (rule in ("edge", "cross") and i == 0):
            q = x - width // 2
        elif rule == "edge":
            q = np.where(x < p, x, x - width + 1)
        elif rule == "cross":
            q = np.where(x < p, x - width + 1, x)
        else:
            lo, hi, live = x.copy(), x.copy(), np.ones(n, dtype=bool)
            for j in range(i + 1, min(i + look, t - 1) + 1):
                a, b = np.minimum(lo, m[:, j]), np.maximum(hi, m[:, j])
                live &= b - a <= width - 1
                lo, hi = np.where(live, a, lo), np.where(live, b, hi)
            low, high = hi - width + 1, lo
            q = {"middle": (low + high) // 2, "low": low, "high": high,
                 "near": np.where(first, (low + high) // 2, np.clip(p, low, high))}[pick]
        count += out & ~first
        p = np.where(out, q, p)
    return count


# ---- 手の場所を全部並べて調べる ----
def spots(width=WIDTH):
    """手の場所の候補（いちばん低い指の鍵の番号）。鍵盤は旋律の範囲の外にも続く"""
    return np.arange(-width + 1, KEYS)


def search(tunes, width=WIDTH, extra=None, allowed=None, unit=1000):
    """全部の置き方の中の（置き直しの最少, その中での extra の合計の最少）。
    extra(音の列, 場所の列) は1音ごとに足す数の表、allowed(音の列, 場所の列) は置いてよいかの表"""
    m = np.asarray(tunes); s = spots(width)[None, :]
    cost = None
    for i in range(m.shape[1]):
        x = m[:, i][:, None]
        ok = (s <= x) & (x < s + width)
        if allowed is not None:
            ok = ok & allowed(x, s)
        add = 0 if extra is None else extra(x, s)
        if cost is None:
            cost = np.where(ok, add, FAR * unit)
        else:
            cost = np.where(ok, np.minimum(cost, cost.min(1, keepdims=True) + unit) + add, FAR * unit)
    best = cost.min(1)
    shift = np.floor((best + unit // 2) / unit).astype(np.int64)
    return shift, best - shift * unit


def ways(tunes, width=WIDTH, inside=False):
    """置き直しが最少になる手の場所の決め方が何通りあるか（1音でも場所が違えば別と数える）。
    inside が True なら、手を旋律の22鍵の中だけに置く"""
    m = np.asarray(tunes); s = spots(width)[None, :]
    c = k = None
    for i in range(m.shape[1]):
        x = m[:, i][:, None]
        ok = (s <= x) & (x < s + width)
        if inside:
            ok = ok & (s >= 0) & (s <= KEYS - width)
        if c is None:
            c, k = np.where(ok, 0, FAR), ok.astype(float)
        else:
            low = c.min(1, keepdims=True)
            jump = np.where(c == low, k, 0).sum(1, keepdims=True)      # 最少の場所からの通り数
            stay = c
            new = np.minimum(stay, low + 1)
            other = jump - np.where(c == low, k, 0)                    # 自分自身は「置き直し」にならない
            k = np.where(stay == new, k, 0) + np.where(new == low + 1, other, 0)
            c, k = np.where(ok, new, FAR), np.where(ok, k, 0)
    low = c.min(1, keepdims=True)
    return np.where(c == low, k, 0).sum(1)


# ---- 黒い鍵 ----
SCALE = np.array([0, 2, 4, 5, 7, 9, 11])
BLACK = np.isin(np.arange(12), (1, 3, 6, 8, 10))


def black_table(up):
    """白い鍵だけの調を、半音で up 個だけ高い所へ移した調で、音階の何番目の音が黒い鍵か（−7〜35番目。先頭が−7番目）"""
    i = np.arange(-7, 36)
    return BLACK[(SCALE[i % 7] + up) % 12]


def black_count(up):
    """その調の1オクターブ（7つの音）に黒い鍵がいくつあるか"""
    return int(black_table(up)[:7].sum())


# ---- まとめ ----
def lengths(new):
    """1か所に手を置いたまま弾く音の数（全部の曲をつないで1列に）"""
    at = np.flatnonzero(np.asarray(new).ravel())
    return np.diff(np.append(at, new.size))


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


def field():
    """共通の場：種4125の旋律4,000曲（64音）。16音の場面は、この始めの16音を使う"""
    return melody(np.random.default_rng(FIELD_SEED))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    m = field(); move = np.abs(np.diff(m, axis=1)); s = fewest(m)
    return {
        "first_tune_16": [int(x) for x in m[0, :16]], "first_tune_places": [int(i) + 1 for i in np.flatnonzero(places(m)[0])],
        "fewest_first5": [int(x) for x in s[:5]], "sum_keys": int(m.sum()), "mean_key": float(m.mean()),
        "share_same": float((move == 0).mean()), "share_next": float((move == 1).mean()),
        "share_two": float((move == 2).mean()), "share_leap": float((move >= 3).mean()),
        "sum_fewest": int(s.sum()), "mean_fewest": float(s.mean()), "sd_fewest": float(s.std(ddof=1)),
        "min_fewest": int(s.min()), "max_fewest": int(s.max()),
        "search_same": int((search(m)[0] == s).sum()),
        "mean_middle": float(follow(m, "middle").mean()), "mean_fewest_16": float(fewest(m[:, :16]).mean())}


FIELD_EXPECTED = {
    "first_tune_16": [9, 10, 8, 7, 8, 10, 9, 10, 12, 11, 10, 5, 6, 4, 4, 3],
    "first_tune_places": [1, 9, 12, 25, 28, 29, 37, 43, 55, 59, 64], "fewest_first5": [10, 9, 8, 9, 8],
    "sum_keys": 2690233, "mean_key": 10.5087, "share_same": 0.1359, "share_next": 0.4514, "share_two": 0.3135,
    "share_leap": 0.0992, "sum_fewest": 37512, "mean_fewest": 9.378, "sd_fewest": 2.0427, "min_fewest": 3,
    "max_fewest": 17, "search_same": 4000, "mean_middle": 14.4965, "mean_fewest_16": 2.1018}
