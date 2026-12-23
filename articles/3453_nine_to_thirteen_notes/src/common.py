"""共通：フォント・保存先・旋律の探し方の共通の場（場の種3453）"""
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


# ================ 1. 架空の曲の作り方 ================
# 音は12の高さ（0〜11の番号。0がいちばん低い）。次の音は、直前の1音だけで決まる割合の表から引く。
# 表の重み＝（その音の出やすさ NOTE_W）×（直前の音との幅の出やすさ STEP_W）。行ごとに足して1にする。
# 偏りの強さ bias は、この重みを bias 乗してから割合にする。大きいほど、次の音の候補が少ない音に集まる。
FIELD_SEED = 3453
NOTES = 12
NOTE_W = (15, 1, 10, 1, 12, 6, 1, 14, 1, 8, 1, 4)        # 音0〜11の出やすさ（よく出る音7つ、めったに出ない音5つ）
STEP_W = (8, 15, 25, 10, 6, 4, 1, 1, 1, 1, 1, 1)          # 直前の音との幅0〜11の出やすさ（上がるのも下がるのも同じ）
WEAK, MAIN, STRONG = 0.6, 1.0, 1.4                        # 偏りの強さ：弱い・主・強い


def first_share(bias=MAIN):
    """曲の1音目の割合［12］：音の出やすさ NOTE_W だけで決める"""
    w = np.array(NOTE_W, float) ** bias
    return w / w.sum()


def next_share(bias=MAIN):
    """直前の音（行）ごとの、次の音（列）の割合［12×12］"""
    a = np.arange(NOTES); w = np.array(NOTE_W, float)[None, :] * np.array(STEP_W, float)[np.abs(a[:, None] - a[None, :])]
    w = w ** bias
    return w / w.sum(1, keepdims=True)


def note_share(length, bias=MAIN):
    """長さ length の曲で、何音目かごとの音の割合［length×12］（表から計算した値）"""
    P = next_share(bias); r = [first_share(bias)]
    for _ in range(length - 1):
        r.append(r[-1] @ P)
    return np.array(r)


def make_songs(u, bias=MAIN):
    """0〜1の乱数 u［…×曲の長さ］から曲（音の番号）を作る。1音に乱数を1つ使う"""
    cut = np.cumsum(next_share(bias), 1); c0 = np.cumsum(first_share(bias)); x = np.zeros(u.shape, np.int8)
    x[..., 0] = np.minimum(np.searchsorted(c0, u[..., 0], side="right"), NOTES - 1)
    for j in range(1, u.shape[-1]):
        v, b = u[..., j], x[..., j - 1]; y = np.zeros(v.shape, np.int8)
        for a in range(NOTES):
            m = b == a; y[m] = np.minimum(np.searchsorted(cut[a], v[m], side="right"), NOTES - 1)
        x[..., j] = y
    return x


def spread_of_next(bias=MAIN, length=200):
    """次の音の候補がいくつに集まるか：1÷（次の音の割合の2乗の合計）を、直前の音の出る割合で平均した数"""
    P = next_share(bias); f = note_share(length, bias)[:-1].mean(0)
    return float((f / (P ** 2).sum(1)).sum())


# ================ 2. この場の目録と、口ずさむ人 ================
# 目録は200音の曲が5,000曲（20,000曲まで引いておき、主はその頭の5,000曲）。
# 1回ごとに、目録の1曲をでたらめに選び、途中のでたらめな所から続けて n 音を口ずさむ。
# 高さそのものは使わず、となりの音との動きだけを書く。n 音なら動きは n−1 個。
SONGS_MAX, SONGS, LEN = 20000, 5000, 200
ASKS, SING_MAX = 4000, 20                                 # 調べる回数、口ずさむ音のいちばん長い数（始まりの所はこの長さが入る範囲から選ぶ）
SLIP = np.array([-2, -1, 1, 2])                           # 間違えた音のずれ（同じ割合で1つ）

# 書き方：動き d（−REACH〜REACH）を番号にする表。後ろの数は番号の種類の数
REACH = 25
_d = np.arange(-REACH, REACH + 1)
THREE = (np.sign(_d) + 1, 3)                              # 上がる・下がる・同じ の3通り
FIVE = (np.sign(_d) * (1 + (np.abs(_d) >= 3)) + 2, 5)     # 上下を、小さい（幅1・2）と大きい（幅3以上）に分けた5通り
WIDTH = (np.clip(_d, -12, 12) + 12, 25)                   # 音の幅（向きも含む）。目録には−11〜11しかない

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "next_after_note0_pct": [23.0769, 2.8846, 48.0769, 1.9231, 13.8462, 4.6154, 0.1923, 2.6923, 0.1923, 1.5385, 0.1923, 0.7692],
    "spread_weak": 6.6798,
    "spread_main": 4.2319,
    "spread_strong": 3.0923,
    "song1_first12": [0, 7, 9, 11, 7, 9, 7, 4, 5, 8, 7, 5],
    "song5000_first12": [11, 9, 9, 11, 9, 11, 9, 11, 9, 7, 0, 2],
    "note_share_pct": [15.2144, 1.1532, 17.9312, 1.5136, 17.7702, 9.9188, 1.6231, 19.3869, 1.1477, 10.4249, 0.8326, 3.0834],
    "width_share_pct": [12.2916, 10.1318, 50.6307, 11.2555, 7.6632, 5.302, 0.3218, 1.323, 0.1481, 0.6245, 0.0759, 0.232],
    "who_first5": [4839, 3366, 3747, 1068, 2394],
    "at_first5": [37, 152, 59, 56, 128],
    "ask1_9notes": [2, 0, 0, 4, 7, 7, 6, 7, 9],
    "ask1_wide_moves": [-2, 0, 4, 3, 0, -1, 1, 2],
    "e_first3": [0.1755, 0.4334, 0.3472],
    "wrong_notes_per_ask_10pct": 0.9005,
    "three_9_left": 779.248,
    "three_9_one_pct": 0.0,
    "three_13_left": 30.9513,
    "three_13_one_pct": 7.725,
    "three_9_slip10_lost_pct": 29.0,
    "five_9_left": 18.2095,
    "five_9_one_pct": 6.3,
    "five_13_left": 1.091,
    "five_13_one_pct": 93.025,
    "five_9_slip10_lost_pct": 51.775,
    "width_9_left": 4.701,
    "width_9_one_pct": 64.575,
    "width_13_left": 1.0125,
    "width_13_one_pct": 99.15,
    "width_9_slip10_lost_pct": 61.2,
    "width_9_slip5_near_left": 42.4095,
    "width_9_slip5_near_has_pct": 69.525,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """1回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """1回ごとの値の列 cols の平均から fn で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def make_field(seed=FIELD_SEED, bias=MAIN):
    """目録 songs［20,000曲×200音］、選んだ曲の番号 who［回］、始まりの所 at［回］、間違いに使う乱数 e［回×20音×2］。
    乱数は [種,0]・[種,1]・[種,2] の順の3つの流れ。偏りの強さを替えても乱数は同じ"""
    songs = make_songs(np.random.default_rng([seed, 0]).random((SONGS_MAX, LEN)), bias)
    v = np.random.default_rng([seed, 1]).random((ASKS, 2))
    who = (v[:, 0] * SONGS).astype(np.int64); at = (v[:, 1] * (LEN - SING_MAX + 1)).astype(np.int64)
    return songs, who, at, np.random.default_rng([seed, 2]).random((ASKS, SING_MAX, 2))


def sing(songs, who, at, n):
    """曲 who の at 番目（0から）の音から、続けて n 音［回×n］"""
    return songs[who[:, None], at[:, None] + np.arange(n)].astype(np.int64)


def slip(x, e, rate):
    """1音ごとに rate の割合で高さを間違える。ずれは −2・−1・1・2 から同じ割合で1つ"""
    n = x.shape[1]; return x + np.where(e[:, :n, 0] < rate, SLIP[(e[:, :n, 1] * 4).astype(np.int64)], 0)


def moves(x, way):
    """音の並び［…×n］を、書き方 way の番号の並び［…×(n−1)］にする"""
    return way[0][np.diff(np.asarray(x, np.int64), axis=-1) + REACH]


def pack(m, base, skip=()):
    """番号の並びを1つの数にする。skip の所は見ない"""
    c = np.zeros(m.shape[:-1], np.int64)
    for i in range(m.shape[-1]):
        if i not in skip:
            c = c * base + m[..., i]
    return c


def shelf(songs, n, way, skip=(), start=None):
    """目録の棚：すべての続く n 音の番号と、その曲。番号順に並べ、同じ曲の同じ番号は1つにする。
    start=0 なら曲の始めの n 音だけを載せる"""
    m = moves(songs, way).astype(np.int8); k = n - 1; w = m.shape[1] - k + 1 if start is None else 1
    c = np.zeros((len(songs), w), np.int64)
    for i in range(k):
        if i not in skip:
            c = c * way[1] + m[:, i:i + w]
    s = np.repeat(np.arange(len(songs)), w); c = c.ravel(); o = np.argsort(c, kind="stable"); c, s = c[o], s[o]
    keep = np.r_[True, (c[1:] != c[:-1]) | (s[1:] != s[:-1])]
    return c[keep], s[keep]


def find(songs, x, way, who=None, start=None):
    """口ずさんだ x［回×n］と動きが全部同じ続きを持つ曲の数［回］と、曲 who がその中にあるか［回］"""
    c, s = shelf(songs, x.shape[1], way, start=start); q = pack(moves(x, way), way[1])
    lo, hi = np.searchsorted(c, q, "left"), np.searchsorted(c, q, "right")
    if who is None:
        return hi - lo, None
    return hi - lo, np.array([(lambda t, i: i < len(t) and t[i] == w)(s[a:b], np.searchsorted(s[a:b], w)) for a, b, w in zip(lo, hi, who)])


def find_near(songs, x, way, who=None, wrong=1, block=500):
    """動きの違う所が wrong か所までの続きを持つ曲の数［回］と、曲 who がその中にあるか［回］。
    見ない所を順に替えて棚を作り、どれかで当たった曲を集める"""
    from itertools import combinations
    k = x.shape[1] - 1; m = moves(x, way); Q = len(x); hit = np.zeros((Q, len(songs)), bool)
    for skip in combinations(range(k), wrong):
        c, s = shelf(songs, k + 1, way, skip); q = pack(m, way[1], skip)
        lo, hi = np.searchsorted(c, q, "left"), np.searchsorted(c, q, "right")
        for i in range(Q):
            hit[i, s[lo[i]:hi[i]]] = True
    return hit.sum(1), None if who is None else hit[np.arange(Q), who]


def one(n, has):
    """本当の1曲に決まる＝残る曲がちょうど1曲で、それが口ずさんだ曲"""
    return (n == 1) & has


def chance(x, way, bias=MAIN, length=LEN):
    """式：でたらめな曲のでたらめな1か所が、x［回×n］と同じ動きになる割合［回］（割合の表から計算）"""
    P = next_share(bias); a = np.arange(NOTES); cls = way[0][(a[None, :] - a[:, None]) + REACH]; m = moves(x, way)
    v = np.repeat(note_share(length, bias)[:length - x.shape[1] + 1].mean(0)[None], len(x), 0)
    for i in range(m.shape[1]):
        v = np.einsum("qa,ab,qab->qb", v, P, cls[None] == m[:, i, None, None])
    return v.sum(1)


def expect_left(x, way, songs=SONGS, places=None, bias=MAIN, length=LEN):
    """式：残る曲の数の見込み＝本当の1曲＋ほかの曲の数×（どこか1か所でも同じになる割合）。曲の中の続きどうしの関係は見ていない"""
    w = places or length - x.shape[1] + 1
    return 1 + (songs - 1) * (1 - (1 - chance(x, way, bias, length)) ** w)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    songs, who, at, e = make_field(); c = songs[:SONGS]; d = np.abs(np.diff(c.astype(int), axis=1)); x9 = sing(songs, who, at, 9)
    g = {"next_after_note0_pct": (100 * next_share()[0]).tolist(), "spread_weak": spread_of_next(WEAK), "spread_main": spread_of_next(),
         "spread_strong": spread_of_next(STRONG), "song1_first12": c[0, :12].tolist(), "song5000_first12": c[-1, :12].tolist(),
         "note_share_pct": (100 * np.bincount(c.ravel(), minlength=NOTES) / c.size).tolist(),
         "width_share_pct": (100 * np.bincount(d.ravel(), minlength=NOTES) / d.size).tolist(),
         "who_first5": (who[:5] + 1).tolist(), "at_first5": (at[:5] + 1).tolist(), "ask1_9notes": x9[0].tolist(),
         "ask1_wide_moves": np.diff(x9[0]).tolist(), "e_first3": e[0, :3, 0].tolist(),
         "wrong_notes_per_ask_10pct": float((slip(x9, e, .1) != x9).sum(1).mean())}
    for nm, way in (("three", THREE), ("five", FIVE), ("width", WIDTH)):
        for n in (9, 13):
            r, has = find(c, sing(songs, who, at, n), way, who)
            g["%s_%d_left" % (nm, n)] = float(r.mean()); g["%s_%d_one_pct" % (nm, n)] = float(100 * one(r, has).mean())
        r, has = find(c, slip(x9, e, .1), way, who); g["%s_9_slip10_lost_pct" % nm] = float(100 * (~has).mean())
    r, has = find_near(c, slip(x9, e, .05), WIDTH, who); g["width_9_slip5_near_left"] = float(r.mean()); g["width_9_slip5_near_has_pct"] = float(100 * has.mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
