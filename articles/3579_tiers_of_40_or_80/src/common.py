"""共通：フォント・保存先・棚の空きの残し方の共通の場（場の種3573）"""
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


# ---------------- 共通の場（場の種3573） ----------------
# 100段の架空の棚に、番号順の本が2,800冊並んでいる。そこへ800冊を1冊ずつ、番号の場所に入れていく。
# 入れる段がいっぱいなら、空きのあるいちばん近い段まで、段の境目ごとに1冊ずつ送る。段から段へ移した本の数を数える。
FIELD_SEED = 3573
SHELVES = 1000                # 棚の数（1つの棚ごとに、増える番号を引き直す）
TIERS = 100                   # 段の数
CAP = 40                      # 1段に入る本の数
START = 2800                  # 始めの本の数（棚全体の70%）
ADD = 800                     # 足す本の数（終わりは3,600冊で90%）
DRAW = 1200                   # 引いておく、増える本の数（場面で800冊より多く足すときに使う）
FIELDS = 20                   # 番号の分野の数（1つの分野は始めの本の5%、続いた番号）
HOT = 4                       # よく増える分野の数
HOT_SHARE = 0.5               # よく増える分野に入る本の割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "shelf1_hot_fields": [1, 12, 14, 17],
    "shelf1_place_1_to_5": [0.9695, 0.827, 0.5856, 0.3405, 0.7276],
    "shelf1_rank_1_to_5": [2714, 2315, 1639, 953, 2039],
    "shelf1_first_full_uneven": 306,
    "shelf1_moved_uneven": 407,
    "shelf1_end_tier_1_to_10": [40, 40, 40, 40, 40, 40, 40, 36, 35, 31],
    "mean_first_full_uneven": 290.732,
    "mean_moved_uneven": 692.42,
    "all_moved_uneven": 692420,
    "shelf1_first_full_even": 607,
    "shelf1_moved_even": 13,
    "mean_first_full_even": 577.209,
    "mean_moved_even": 13.36,
    "all_moved_even": 13360,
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
    """棚ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の棚を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def draw_field(seed=FIELD_SEED, draw=DRAW, shelves=SHELVES):
    """乱数：hot_order（棚ごとの、分野をでたらめに並べた順）と u（増える本1冊に1つの0〜1の値）"""
    order = np.random.default_rng([seed, 0]).random((shelves, FIELDS)).argsort(1)
    u = np.random.default_rng([seed, 1]).random((shelves, draw))
    return order, u


def field_weight(order, hot=HOT, share=HOT_SHARE, skip=0):
    """分野ごとの、増える本の割合［棚×分野20］。order の skip 番目から hot 個が、よく増える分野"""
    w = np.full(order.shape, (1 - share) / (FIELDS - hot))
    np.put_along_axis(w, order[:, skip:skip + hot], share / hot, 1)
    return w


def number_place(u, weight):
    """増える本の番号の場所（0〜1。始めの本の並びの、前から何割の所か）。weight［棚×区間］の割合で区間を選び、区間の中は同じ確率"""
    k = weight.shape[1]; cum = np.concatenate([np.zeros((len(weight), 1)), np.cumsum(weight, 1)], 1); cum[:, -1] = 1
    b = np.zeros(u.shape, np.int64)
    for j in range(1, k):
        b += u >= cum[:, j:j + 1]
    lo = np.take_along_axis(cum, b, 1); w = np.take_along_axis(weight, b, 1)
    return np.minimum((b + (u - lo) / w) / k, 1 - 1e-12)


def insert_rank(x, start=START):
    """入れる場所：その本より番号の小さい本が、入れるときに棚に何冊あるか［棚×冊目］。
    始めの本は、番号の場所 1/start, 2/start, … にあると見なす"""
    n = x.shape[1]; before = np.zeros(x.shape, np.int64)
    for i in range(1, n):
        before[:, i] = (x[:, :i] <= x[:, i:i + 1]).sum(1)
    return np.floor(x * start).astype(np.int64) + before


def even_start(start=START, tiers=TIERS, empty=()):
    """どの段も同じ空き：段ごとの始めの冊数。empty の段は空にする。割り切れない分は前から等しい間隔で1冊ずつ配る"""
    use = np.setdiff1d(np.arange(tiers), empty); m = len(use)
    n = np.zeros(tiers, np.int64); edge = start * np.arange(m + 1) // m; n[use] = np.diff(edge)
    return n


def planned_start(weight, start=START, tiers=TIERS, cap=CAP):
    """増える見込みに合わせた空き：棚全体の空きを、見込んだ分野の割合で分けたときの、段ごとの始めの冊数［棚×段］"""
    f = weight.shape[1]; per = start / f; room = tiers * cap - start
    top = np.concatenate([np.zeros((len(weight), 1)), np.cumsum(per + room * weight, 1)], 1)   # 分野の終わりの、棚の上の場所
    edge = np.arange(tiers + 1) * cap; out = np.zeros((len(weight), tiers), np.int64)
    for r in range(len(weight)):
        out[r] = np.diff(np.round(np.interp(edge, top[r], np.arange(f + 1) * per)).astype(np.int64))
    return out


# ---- 本を入れる ----
def put_books(rank, first, cap=CAP, side="near", level_at=None):
    """1冊ずつ入れる。rank［棚×冊目］は入れる場所、first は段ごとの始めの冊数。
    番号の場所が段と段の境目なら、入れてよい段のうち空きのある前の段に入れる。
    入れてよい段が全部いっぱいなら、空きのあるいちばん近い段まで送る（同じ近さなら後ろ）。side="back" なら後ろの段へだけ送り、
    後ろに空きがないときだけ前へ送る。level_at 冊を入れたところで、棚全体を同じ冊数ずつに並べ直す。
    返り値：moved［棚×冊目］（1冊入れるために段から段へ移した本の数）、level（並べ直しで段の変わった本の数［棚］）、n（終わりの冊数）"""
    R, N = rank.shape; n = np.array(np.broadcast_to(first, (R, np.shape(first)[-1])), np.int32); T = n.shape[1]
    t = np.arange(T, dtype=np.int32); far = 10 * T; rows = np.arange(R); moved = np.zeros((R, N), np.int32); level = np.zeros(R, np.int64)
    cum = np.cumsum(n, 1, dtype=np.int32); rank = rank.astype(np.int32)
    for i in range(N):
        if level_at is not None and i == level_at:
            level, n = level_books(n); cum = np.cumsum(n, 1, dtype=np.int32)
        p = rank[:, i:i + 1]
        a = np.count_nonzero(cum < p, 1); b = np.minimum(np.count_nonzero(cum <= p, 1), T - 1)   # 前の本のある段と、後ろの本のある段
        # 境目なら a から b まで（間の段は空）のどれに入れてもよい。空きのある前の段を選ぶ
        put = np.where(n[rows, a] < cap, a, np.minimum(a + 1, b)); full = np.flatnonzero(n[rows, put] >= cap)
        if len(full):
            room = n[full] < cap; a, b = a[full], b[full]
            back = np.where(room & (t > b[:, None]), t, far).min(1); front = np.where(room & (t < a[:, None]), t, -far).max(1)
            go = (back - b <= a - front) if side == "near" else (back < far)
            put[full] = np.where(go, back, front); moved[full, i] = np.where(go, back - b, a - front)
        n[rows, put] += 1; cum += t >= put[:, None]
    return moved, level, n


def level_books(n):
    """棚全体を同じ冊数ずつに並べ直す。返り値：段の変わった本の数と、並べ直した後の冊数"""
    R, T = n.shape; tot = n.sum(1, dtype=np.int64)[:, None]; new_edge = tot * np.arange(T + 1) // T
    old_edge = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(n, 1)], 1)
    stay = np.minimum(old_edge[:, 1:], new_edge[:, 1:]) - np.maximum(old_edge[:, :-1], new_edge[:, :-1])
    return tot[:, 0] - np.maximum(stay, 0).sum(1), np.diff(new_edge, axis=1).astype(np.int32)


# ---- 数える ----
def first_full(moved):
    """最初に段があふれたのは何冊目か（1から数える）。最後まであふれなければ、足した冊数＋1"""
    hit = moved > 0
    return np.where(hit.any(1), hit.argmax(1) + 1, moved.shape[1] + 1)


def total_moved(moved, upto=ADD):
    """upto 冊を足すまでにずらした本の合計［棚］"""
    return moved[:, :upto].sum(1)


def formula_first(tier_share, room):
    """最初にあふれる冊目の平均を、段ごとの割合から計算した値。tier_share は段ごとの増える割合、room は段ごとの空き。
    平均で t 冊が来るまでにどの段もあふれない割合を、t について細かい刻みで足す（段の境目に来た本の決まりは入れない）"""
    s = np.asarray(tier_share, float); room = np.broadcast_to(room, s.shape); step = 0.5
    t = np.arange(step / 2, 3 * room.sum(), step); keep = np.ones(len(t))
    for v, c in set(zip(s.tolist(), room.tolist())):
        lam = v * t; term = np.exp(-lam); acc = term.copy()
        for k in range(1, int(c) + 1):
            term = term * lam / k; acc += term
        keep *= acc ** int(((s == v) & (room == c)).sum())
    return float(keep.sum() * step)


def make_ranks(seed=FIELD_SEED, hot=HOT, share=HOT_SHARE, start=START, draw=DRAW):
    """共通の場：入れる場所 rank［棚×冊目］と、よく増える分野の並び order"""
    order, u = draw_field(seed, draw)
    return insert_rank(number_place(u, field_weight(order, hot, share)), start), order


def field_check():
    """共通の場の確かめの値（丸める前）"""
    order, u = draw_field(); x = number_place(u, field_weight(order)); rank = insert_rank(x[:, :ADD])
    flat = insert_rank(u[:, :ADD])
    out = {"shelf1_hot_fields": sorted((order[0, :HOT] + 1).tolist()), "shelf1_place_1_to_5": [float(v) for v in x[0, :5]],
           "shelf1_rank_1_to_5": rank[0, :5].tolist()}
    for name, r in (("uneven", rank), ("even", flat)):
        m, _, n = put_books(r, even_start()); f = first_full(m); s = total_moved(m)
        out[f"shelf1_first_full_{name}"] = int(f[0]); out[f"shelf1_moved_{name}"] = int(s[0])
        if name == "uneven":
            out["shelf1_end_tier_1_to_10"] = n[0, :10].tolist()
        out[f"mean_first_full_{name}"] = float(f.mean()); out[f"mean_moved_{name}"] = float(s.mean()); out[f"all_moved_{name}"] = int(s.sum())
    return out


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
