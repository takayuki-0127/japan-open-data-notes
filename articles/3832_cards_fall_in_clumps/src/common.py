"""共通：フォント・保存先・札の切り混ぜの共通の場（場の種3825）"""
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


# ---------------- 共通の場（場の種3825） ----------------
# 12種類の絵が4枚ずつ、合わせて48枚の絵札。始めは上から0〜47の番号順で、番号を4で割った商が絵の種類。
# 山は［回×札］の表で持つ。左の列がいちばん上の札。
FIELD_SEED = 3825
CARDS = 48                     # 札の枚数
KIND = 4                       # 同じ絵の枚数
PACK = 6.0                     # 重ね切りの束（どの切れ目も6分の1で切れる）
RUNS = 20_000                  # くり返し
RIFFLES, OVERS = 10, 40        # 共通の場で切る回数（差しこみ切り・重ね切り）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "riffle1_deck1_top8": [0, 26, 1, 2, 3, 27, 4, 5],
    "riffle1_neighbours": 23.5066, "riffle1_same_picture": 17.9892, "riffle1_top12_pct": 99.975,
    "riffle3_deck1_neighbours": 9,
    "riffle3_neighbours": 5.9114, "riffle3_same_picture": 4.7235, "riffle3_top12_pct": 79.985,
    "riffle5_neighbours": 2.2991, "riffle5_same_picture": 3.0881, "riffle5_top12_pct": 40.415,
    "riffle7_neighbours": 1.9791, "riffle7_same_picture": 3.0157, "riffle7_top12_pct": 28.17,
    "over1_deck1_top8": [47, 30, 31, 32, 33, 34, 35, 36],
    "over1_neighbours": 39.4283, "over1_same_picture": 30.6867, "over1_top12_pct": 0.14,
    "over5_neighbours": 20.2004, "over5_same_picture": 16.9163, "over5_top12_pct": 4.085,
    "over10_deck1_neighbours": 4,
    "over10_neighbours": 9.5237, "over10_same_picture": 8.9687, "over10_top12_pct": 38.86,
    "over20_neighbours": 3.3083, "over20_same_picture": 4.1108, "over20_top12_pct": 29.01,
    "over40_neighbours": 1.997, "over40_same_picture": 3.0348, "over40_top12_pct": 25.31,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rng_of(number, part=0):
    """乱数：番号（場の種か記事の番号）と、その中の何番目の条件か"""
    return np.random.default_rng([number, part])


# ---- 幅 ----
def mean_band(x):
    """平均と幅（±1.96×標準誤差。1回の山を1つの単位にする）"""
    x = np.asarray(x, float); m = x.mean(); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - e), float(m + e)


def share_band(hit):
    """当てはまる割合（%）と幅（割合±1.96×標準誤差）"""
    h = np.asarray(hit, float); p = h.mean(); e = 1.96 * np.sqrt(p * (1 - p) / len(h))
    return float(p * 100), float((p - e) * 100), float((p + e) * 100)


def diff_band(x, y):
    """別々に数えた2つの平均の差 x−y と幅"""
    x, y = np.asarray(x, float), np.asarray(y, float); m = x.mean() - y.mean()
    e = 1.96 * np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    return float(m), float(m - e), float(m + e)


def ratio_band(x, y):
    """別々に数えた2つの平均の比 x÷y と幅（小さいずれの式）"""
    x, y = np.asarray(x, float), np.asarray(y, float); r = x.mean() / y.mean()
    e = 1.96 * r * np.sqrt(x.var(ddof=1) / len(x) / x.mean() ** 2 + y.var(ddof=1) / len(y) / y.mean() ** 2)
    return float(r), float(r - e), float(r + e)


# ---- 山と切り方 ----
def new_decks(runs=RUNS, n=CARDS):
    """番号順の山を runs 個"""
    return np.tile(np.arange(n, dtype=np.int16), (runs, 1))


def _merge(d, upper):
    """upper［回×場所］＝その場所に、上の山の札が来るか。2つの山の中の順は変えない"""
    from_up = np.cumsum(upper, 1); c = from_up[:, -1:]
    idx = np.where(upper, from_up - 1, c + np.cumsum(~upper, 1) - 1)
    return np.take_along_axis(d, idx, 1)


def riffle(d, rng, half=0.5, clump=1.0, neat=0.0):
    """差しこみ切り1回。枚数を half ずつの割り振りで2つの山に分け、残りの枚数に比例した割合で1枚ずつ落とす。
    clump＞1：落とした山から、1−1÷clump の割合でもう1枚続けて落ちる（1回に落ちるかたまりが平均 clump 枚）。
    neat＞0：その割合で、前と違う山から落とす（きれいに交互に近づく）。
    ふつうの形（clump 1・neat 0）は「どの場所も half の割合で上の山から来る」と決めるのと同じなので、乱数は random((回, 枚数)) を1回だけ引く"""
    t, n = d.shape
    if clump == 1 and neat == 0:
        return _merge(d, rng.random((t, n)) < half)
    a = rng.binomial(n, half, t); b = n - a
    pick, keep = rng.random((t, n)), rng.random((t, n))
    upper = np.empty((t, n), bool); last = np.zeros(t, bool)
    for p in range(n):
        up = pick[:, p] * (a + b) < a
        if p:
            if clump > 1:
                up = np.where(keep[:, p] < 1 - 1 / clump, last, up)
            if neat > 0:
                up = np.where(keep[:, p] < neat, ~last, up)
        up = np.where(a == 0, False, np.where(b == 0, True, up))
        a = a - up; b = b - ~up; upper[:, p] = up; last = up
    return _merge(d, upper)


def _reverse_packs(d, cut):
    """cut［回×(枚数−1)］＝その切れ目で切るか。束の順を逆にする（束の中の順はそのまま）"""
    t, n = d.shape; pos = np.arange(n)
    start = np.zeros((t, n), int); start[:, 1:] = np.where(cut, pos[1:], 0); start = np.maximum.accumulate(start, 1)
    end = np.full((t, n), n); end[:, :-1] = np.where(cut, pos[1:], n)
    end = np.minimum.accumulate(end[:, ::-1], 1)[:, ::-1]
    out = np.empty_like(d); np.put_along_axis(out, n - end + pos - start, d, 1)
    return out


def overhand(d, rng, pack=PACK, even=False):
    """重ね切り1回。どの切れ目も 1÷pack の割合で切り、上から取った束を順に重ねて、束の順を逆にする。
    even：束の枚数を1〜(2×pack−1)枚の同じ出やすさにする（切れ目の決め方を変えた確かめ）"""
    t, n = d.shape
    if not even:
        return _reverse_packs(d, rng.random((t, n - 1)) < 1 / pack)
    ends = np.cumsum(rng.integers(1, int(2 * pack), (t, n)), 1); cut = np.zeros((t, n + 1), bool)
    np.put_along_axis(cut, np.minimum(ends, n), True, 1)
    return _reverse_packs(d, cut[:, 1:n])


def cut_many(d, rng, how, times, **kw):
    """how（riffle か overhand）で times 回切る"""
    for _ in range(times):
        d = how(d, rng, **kw)
    return d


def deal_and_stack(d, rng, piles, shuffled=True):
    """上から1枚ずつ piles 個の山へ順に配り（先に配った札が下になる）、山を重ねて1つに戻す。
    shuffled：重ねる順をでたらめにする。False なら1つ目の山がいちばん上"""
    t, n = d.shape; pos = np.arange(n)
    block = [pos[i::piles][::-1] for i in range(piles)]
    if not shuffled:
        return d[:, np.concatenate(block)]
    order = np.argsort(rng.random((t, piles)), 1); rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(piles)[None], 1)
    pile = pos % piles
    return np.take_along_axis(d, np.argsort(rank[:, pile] * n - pos, 1), 1)


# ---- 数える量 ----
def left_neighbours(d):
    """残る隣：番号が1違いの2枚が隣にいる組の数（上下どちらの順も数える）"""
    return (np.abs(np.diff(d.astype(np.int32), axis=1)) == 1).sum(1)


def left_in_order(d):
    """残る隣のうち、始めと同じ向き（上が小さい番号）の組の数"""
    return (np.diff(d.astype(np.int32), axis=1) == 1).sum(1)


def same_picture(d, kind=KIND):
    """同じ絵どうしの隣の組の数"""
    return (np.diff(d // kind, axis=1) == 0).sum(1)


def top_place(d, card=0):
    """その札が上から何枚目か（いちばん上が0）"""
    return np.argmax(d == card, 1)


def rising_runs(d):
    """上がり列の数：番号の順に札をたどって、上へ戻るたびに1つ増やした数（始めは1）"""
    return 1 + (np.diff(np.argsort(d, 1), axis=1) < 0).sum(1)


def times_until(rng, cut, reached, runs=RUNS, n=CARDS, most=2000):
    """cut(d, rng) をくり返し、reached(d) が初めて真になった回数［回］。届いた山は、そこで切るのをやめる"""
    out = np.zeros(runs, int); live = np.arange(runs); d = new_decks(runs, n)
    for k in range(1, most + 1):
        d = cut(d, rng); ok = reached(d); out[live[ok]] = k; live, d = live[~ok], d[~ok]
        if not len(live):
            return out
    raise RuntimeError("決めた回数の中で届かない")


# ---- 式で出る値 ----
def random_neighbours(n=CARDS):
    """でたらめな山の、残る隣の平均：2×(n−1)÷n"""
    return 2 * (n - 1) / n


def riffle_neighbours(k, n=CARDS):
    """差しこみ切り k 回のあとの残る隣の平均。k 回切るのは、どの場所にも 2^k 個の山のどれかを同じ割合で当てるのと同じ。
    返り値：（一度も離れなかった組, 離れたあと、または山の境で隣になった組）"""
    a = 2 ** k; i = np.arange(1, a)
    return (n - 1) / a, 2 * (n - 1) / a * float(((i / a) ** (n - 1)).sum())


def riffle_top_share(k, top=12, n=CARDS):
    """差しこみ切り k 回のあと、始めにいちばん上の札が上の top 枚にいる割合（%）"""
    a = 2 ** k; x = np.arange(a); p = np.arange(top)[:, None]
    return float(((1 / a) * ((a - x - 1) / a) ** p * ((a - x) / a) ** (n - 1 - p)).sum() * 100)


def overhand_top_share(k, top=12, n=CARDS, pack=PACK):
    """重ね切り k 回のあと、始めにいちばん上の札が上の top 枚にいる割合（%）。札1枚の場所の移り方の表を k 回かける"""
    q = 1 / pack; m = np.zeros((n, n))
    for p in range(n):
        for s in range(p + 1):
            ps = (1 - q) ** p if s == 0 else q * (1 - q) ** (p - s)
            for e in range(p + 1, n + 1):
                m[p, n - e + p - s] += ps * ((1 - q) ** (n - 1 - p) if e == n else q * (1 - q) ** (e - p - 1))
    v = np.zeros(n); v[0] = 1
    for _ in range(k):
        v = v @ m
    return float(v[:top].sum() * 100)


def runs_table(most, n=CARDS):
    """差しこみ切り 1〜most 回の山で、上がり列が r 本になる割合［回数×r（1〜n）］（整数で数えた正確な値）"""
    from math import comb
    from fractions import Fraction
    e = [1]
    for m in range(2, n + 1):
        e = [(r + 1) * (e[r] if r < len(e) else 0) + (m - r) * (e[r - 1] if r else 0) for r in range(m)]
    return np.array([[float(Fraction(comb(2 ** k + n - r, n) * e[r - 1], 2 ** (k * n))) if 2 ** k >= r else 0.0
                      for r in range(1, n + 1)] for k in range(1, most + 1)])


# ---- 共通の場と確かめ ----
def field(seed=FIELD_SEED, runs=RUNS):
    """差しこみ切り1〜10回（条件1）と重ね切り1〜40回（条件2）の山を、1回切るごとに (切り方, 回数, 山) で返す"""
    for part, how, most in ((1, riffle, RIFFLES), (2, overhand, OVERS)):
        rng = rng_of(seed, part); d = new_decks(runs)
        for k in range(1, most + 1):
            d = how(d, rng)
            yield how.__name__, k, d


def field_check():
    """共通の場の確かめの値（丸める前）"""
    g = {}
    for how, k, d in field():
        s = "riffle" if how == "riffle" else "over"
        if k == 1:
            g[s + "1_deck1_top8"] = [int(v) for v in d[0, :8]]
        if (s, k) in (("riffle", 3), ("over", 10)):
            g[f"{s}{k}_deck1_neighbours"] = int(left_neighbours(d)[0])
        if k in ((1, 3, 5, 7) if s == "riffle" else (1, 5, 10, 20, 40)):
            g[f"{s}{k}_neighbours"] = float(left_neighbours(d).mean())
            g[f"{s}{k}_same_picture"] = float(same_picture(d).mean())
            g[f"{s}{k}_top12_pct"] = float((top_place(d) < 12).mean() * 100)
    return g


def rounded(g):
    """確かめの値を四捨五入で小数4桁にする"""
    r = lambda v: v if isinstance(v, int) else round_half_up(v, 4)
    return {k: [r(x) for x in v] if isinstance(v, list) else r(v) for k, v in g.items()}
