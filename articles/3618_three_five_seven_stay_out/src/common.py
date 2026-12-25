"""共通：フォント・保存先・芝生の近道の共通の場（場の種3609）"""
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
# ---------------- 共通の場（場の種3609） ----------------
# 30m角の架空の芝生を、1m刻みの点31×31で表す。いちばん外の1列は舗装路、内側の29×29＝841マスは草。
# ふちの6か所の出入り口から人が入り、別の1か所へ、いちばん楽な道で抜ける。踏まれた草は歩きやすくなり、休むと戻る。
FIELD_SEED = 3609
RUNS = 60                     # くり返し（芝生の数）
SIDE = 31                     # 1辺の点の数（1m刻みで30m）
GROUP = 10                    # 同じ感じ方で歩く人の数（10人ごとに感じ方を引き直す）
GROUPS = 300                  # 10人組の数（3,000人）
HARD = 1.8                    # 踏まれていない草の歩きにくさ（舗装が1）
FEEL = 0.15                   # 草の場所ごとの感じ方のぶれ（標準偏差。±3倍までに切る）
TREAD = 0.05                  # 1人が通ると、残りの草のうち踏まれる割合
BACK = 0.0015                 # 1人分の時間ごとに、踏み跡の戻る割合
LINE = 0.5                    # 踏み跡とみる線（半分以上踏まれたマス）
GATES = ((5, 0), (22, 0), (30, 10), (26, 30), (10, 30), (0, 18))    # 出入り口（右へ何m、上へ何m）。A〜F
GATES_B = ((14, 0), (30, 4), (30, 24), (17, 30), (0, 27), (0, 7))   # 確かめに使う別の6か所
GRASS = np.zeros((SIDE, SIDE), bool); GRASS[1:-1, 1:-1] = True
FENCE_COST = 20000            # 柵のマスの歩きにくさ（舗装が1000。通れば必ず損になる大きさ）
FAR = 1_000_000_000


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
    """芝生ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の芝生を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- いちばん楽な道 ----
# 歩きにくさは1000倍して整数にし、足し算の端数で結果が変わらないようにする。
# 点から点への手間＝（両端の歩きにくさの和）×長さ（縦横1000、斜め1414）。本当の手間の200万倍。
STEP = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))   # 上下左右、斜め（同じ手間なら前のものを選ぶ）
STEP_LEN = (1000,) * 4 + (1414,) * 4
# 確かめ（16方向）で足す動き：2マス先の1マス横。間の2マスの歩きにくさも入れ、手間＝（両端と間の2マスの和）×1118（長さ√5）
KNIGHT = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))


def _along(row, cum):
    """1列の中を左右に伝える"""
    row -= cum; np.minimum.accumulate(row, axis=-1, out=row); row += cum
    rev = row[..., ::-1]; c = cum[..., ::-1]
    rev += c; np.minimum.accumulate(rev, axis=-1, out=rev); rev -= c


def _between(a, b):
    """2マス先の1マス横へ動くときの、間の2マス"""
    return ((a // 2, 0), (a // 2, b)) if abs(a) == 2 else ((0, b // 2), (a, b // 2))


def _slices(shift):
    """横に shift 動くときの、出る側と着く側の列"""
    return (slice(None, -shift), slice(shift, None)) if shift > 0 else (slice(-shift, None), slice(None, shift)) if shift < 0 else (slice(None), slice(None))


def easiest(cost, src, ways=8):
    """出発の点 src［(行, 列), …］から全部の点までの、いちばん小さい手間。cost［芝生×行×列］は整数。
    返り値［行×芝生×出発×列］。上から下、下から上へ1列ずつ伝え、どの1歩でも小さくならなくなるまでくり返す"""
    R = len(cost); c = cost.astype(np.int32).transpose(1, 0, 2)[:, :, None, :]
    cum = np.zeros_like(c); np.cumsum((c[..., 1:] + c[..., :-1]) * 1000, axis=-1, out=cum[..., 1:])
    moves = []                                  # 下の行へ進む動き（何行下か、出る側の列、着く側の列、手間）
    for down, side in ((1, 0), (1, 1), (1, -1)) + (((1, 2), (1, -2), (2, 1), (2, -1)) if ways == 16 else ()):
        a, b = _slices(side); w = c[:-down][..., a] + c[down:][..., b]
        if abs(down) + abs(side) == 3:
            for p, q in _between(down, side):
                t = np.zeros((SIDE - down,) + c.shape[1:], np.int32); x0, x1 = _slices(q)
                t[..., x0] = c[p:p + SIDE - down][..., x1]; w = w + t[..., a]          # 間のマス（p 行下、q 横）
        moves.append((down, a, b, w * (1118 if abs(side) + down == 3 else 1414 if side else 1000)))
    d = np.full((SIDE, R, len(src), SIDE), FAR, np.int32)
    for g, (r, k) in enumerate(src):
        d[r, :, g, k] = 0
    left = np.arange(R); x = d                  # left はまだ小さくなる所のある芝生
    while True:
        for r in range(SIDE):
            for down, a, b, w in moves:
                if r >= down:
                    t = x[r][..., b]; np.minimum(t, x[r - down][..., a] + w[r - down], out=t)
            _along(x[r], cum[r])
        for r in range(SIDE - 2, -1, -1):
            for down, a, b, w in moves:
                if r + down < SIDE:
                    t = x[r][..., a]; np.minimum(t, x[r + down][..., b] + w[r], out=t)
            _along(x[r], cum[r])
        if x is not d:
            d[:, left] = x
        more = np.zeros(len(left), bool)
        for down, a, b, w in moves:
            lo, hi = x[:-down][..., a], x[down:][..., b]; gap = np.abs(hi - lo) > w; more |= gap.any((0, 2, 3))
        if not more.any():
            return d
        left = left[more]; x = d[:, left]; cum = cum[:, more]; moves = [(down, a, b, w[:, more]) for down, a, b, w in moves]


_ALL = STEP + KNIGHT
_STEP_R, _STEP_C, _LEN = np.array([v[0] for v in _ALL]), np.array([v[1] for v in _ALL]), np.array(STEP_LEN + (1118,) * 8)
_MID = np.array([_between(*v) for v in KNIGHT])
_TRUE = np.array([1.0] * 4 + [np.sqrt(2.0)] * 4 + [np.sqrt(5.0)] * 8)


def walk(cost, d, run, src, start, goal, ways=8):
    """点 start から goal（出発の点の番号 src の場所）まで、手間の表 d をたどって歩く。
    返り値：通った点の run・行・列を全部つないだ列、人ごとの長さ（m）、人ごとの草のマスの数。
    16方向のときは、間の2マスのうち歩きやすいほうも通ったとみる"""
    R = len(cost); wall = 40 * FENCE_COST; pad = np.full((R, SIDE + 4, SIDE + 4), wall, np.int64); pad[:, 2:-2, 2:-2] = cost
    dp = np.full((SIDE + 4, R, d.shape[2], SIDE + 4), FAR, np.int64); dp[2:-2, ..., 2:-2] = d
    who = np.arange(len(run)); r, k = start[:, 0] + 2, start[:, 1] + 2; gr, gk = goal[:, 0] + 2, goal[:, 1] + 2
    length = np.zeros(len(run)); out = [[], [], [], []]; sr, sc, ln = _STEP_R[:ways], _STEP_C[:ways], _LEN[:ways]

    def note(*v):
        for o, x in zip(out, v):
            o.append(x)
    note(run, r, k, who)
    while len(who):
        nr, nk = r[:, None] + sr, k[:, None] + sc; run1 = run[:, None]
        w = pad[run1, nr, nk] + pad[run, r, k][:, None]
        if ways == 16:
            mr, mk = r[:, None, None] + _MID[..., 0], k[:, None, None] + _MID[..., 1]; m2 = pad[run[:, None, None], mr, mk]
            w[:, 8:] += m2.sum(2)
        j = (dp[nr, run1, src[:, None], nk] + w * ln).argmin(1); i = np.arange(len(j))
        if ways == 16:
            f = np.flatnonzero(j >= 8); q = m2[f, j[f] - 8].argmin(1)
            note(run[f], mr[f, j[f] - 8, q], mk[f, j[f] - 8, q], who[f])
        r, k = nr[i, j], nk[i, j]; length[who] += _TRUE[j]
        note(run, r, k, who)
        m = (r != gr) | (k != gk)
        run, src, who, r, k, gr, gk = (v[m] for v in (run, src, who, r, k, gr, gk))
    run, r, k, who = (np.concatenate(o) for o in out); r, k = r - 2, k - 2
    grass = np.bincount(who[GRASS[r, k]], minlength=len(length))
    return run, r, k, length, grass


PAIRS = [(a, b) for a in range(6) for b in range(a + 1, 6)]      # 出入り口の15組（AB, AC, …, EF）


# ---- 人を歩かせる ----
def generators(runs=RUNS, seed=FIELD_SEED):
    """芝生ごとの乱数。[種, 芝生の番号（0から）, 0] は行き先、[種, 芝生の番号, 1] は感じ方"""
    return ([np.random.default_rng([seed, i, 0]) for i in range(runs)], [np.random.default_rng([seed, i, 1]) for i in range(runs)])


def grass_cost(trod, z, hard=HARD, feel=FEEL, paved=None, fence=None):
    """点ごとの歩きにくさ（舗装が1000の整数）。草は（1＋（hard−1）×残りの草）×（1＋feel×z）"""
    c = (1 + (hard - 1) * (1 - trod)) * (1 + feel * z)
    c = np.where(GRASS, np.floor(c * 1000 + 0.5), 1000).astype(np.int64)
    if paved is not None:
        c[np.broadcast_to(paved, c.shape)] = 1000
    if fence is not None:
        c[np.broadcast_to(fence, c.shape)] = FENCE_COST
    return c


def simulate(runs=RUNS, groups=GROUPS, seed=FIELD_SEED, gens=None, gates=GATES, hard=HARD, feel=FEEL, tread=TREAD, back=BACK,
             trod=None, paved=None, fence=None, pair_p=None, stay_out=0.0, keep_at=(), swap_first=None, grow=True, ways=8):
    """10人組を groups 回歩かせる。1組につき、行き先を決める0〜1の値を10、入らない人を決める値を10、感じ方 z を29×29、この順に引く。
    trod［芝生×31×31］は始めの踏まれた割合。paved は草の中の舗装、fence は柵（どちらも行×列か芝生×行×列）。
    pair_p は15組の選ばれる割合。stay_out は芝生に入らず、ふちの舗装路を回る人の割合。
    swap_first=(組の数, 別の乱数) なら、始めのその組数だけ別の乱数で歩かせる（元の乱数も同じだけ進める）。
    grow=False なら、踏まれも戻りもしない。ways=16 なら16方向に動く（確かめ用）。
    返り値：trod（終わり）、passes（点を通った回数）、length［芝生×組×10］、grass［芝生×組×10］（草のマスの数）、keep（途中の trod）"""
    g_to, g_feel = gens or generators(runs, seed)
    src = [(y, x) for x, y in gates]; pt = np.array(src); pairs = np.array(PAIRS)
    cum = np.cumsum(np.full(15, 1 / 15) if pair_p is None else pair_p); cum[-1] = 1.0
    trod = np.zeros((runs, SIDE, SIDE)) if trod is None else trod.copy()
    if paved is not None:
        trod = np.where(paved, 0.0, trod)
    if fence is not None:
        trod = np.where(fence, 0.0, trod)
    soft = np.broadcast_to(GRASS, trod.shape) if paved is None else GRASS & ~np.broadcast_to(paved, trod.shape)
    passes = np.zeros((runs, SIDE, SIDE), np.int64); keep = {}
    length = np.zeros((runs, groups, GROUP)); grass = np.zeros((runs, groups, GROUP), np.int64)
    run_no = np.repeat(np.arange(runs), GROUP); z = np.zeros((runs, SIDE, SIDE)); stay = (1 - back) ** GROUP
    for t in range(groups):
        u = np.empty((runs, GROUP)); v = np.empty((runs, GROUP))
        for i in range(runs):
            u[i] = g_to[i].random(GROUP); v[i] = g_to[i].random(GROUP); z[i, 1:-1, 1:-1] = g_feel[i].standard_normal((SIDE - 2, SIDE - 2))
        if swap_first is not None and t < swap_first[0]:
            for i in range(runs):
                u[i] = swap_first[1][0][i].random(GROUP); v[i] = swap_first[1][0][i].random(GROUP)
                z[i, 1:-1, 1:-1] = swap_first[1][1][i].standard_normal((SIDE - 2, SIDE - 2))
        cost = grass_cost(trod, np.clip(z, -3, 3), hard, feel, paved, fence)
        p = pairs[np.searchsorted(cum, u.ravel(), side="right")]; d = easiest(cost, src[:5], ways)
        go = v.ravel() >= stay_out; L = np.zeros(runs * GROUP); G = np.zeros(runs * GROUP, np.int64)
        r_, y, x, L[go], G[go] = walk(cost, d, run_no[go], p[go, 0], pt[p[go, 1]], pt[p[go, 0]], ways)
        if not go.all():
            L[~go] = rim_length(gates)[p[~go, 0], p[~go, 1]]
        n = np.bincount((r_ * SIDE + y) * SIDE + x, minlength=runs * SIDE * SIDE).reshape(runs, SIDE, SIDE)
        passes += n; length[:, t] = L.reshape(runs, GROUP); grass[:, t] = G.reshape(runs, GROUP)
        if grow:
            trod = np.where(soft, 1 - (1 - trod) * (1 - tread) ** n, 0.0) * stay
        if t + 1 in keep_at:
            keep[t + 1] = trod.copy()
    return {"trod": trod, "passes": passes, "length": length, "grass": grass, "keep": keep}


def rim_length(gates=GATES):
    """ふちの舗装路だけを通るときの、出入り口どうしの長さ（短いほうの回り）"""
    s = SIDE - 1
    pos = np.array([x if y == 0 else s + y if x == s else 3 * s - x if y == s else 4 * s - y for x, y in gates])
    d = np.abs(pos[:, None] - pos); return np.minimum(d, 4 * s - d).astype(float)


def straight_length(gates=GATES):
    g = np.array(gates, float); return np.sqrt(((g[:, None] - g) ** 2).sum(-1))


# ---- 数える ----
def trail(trod, line=LINE):
    """踏み跡：踏まれた割合が線以上のマス"""
    return (trod >= line) & GRASS


def cells(mask):
    return mask.reshape(len(mask), -1).sum(1)


def pieces(mask, diagonal):
    """1枚の図の中で、つながったかたまりの数。diagonal なら斜めの隣もつながりとみる"""
    lab = np.where(mask, np.arange(1, mask.size + 1).reshape(mask.shape), 0)
    while True:
        p = np.pad(lab, 1); new = lab.copy()
        for a, b in STEP[:8 if diagonal else 4]:
            new = np.maximum(new, p[1 + a:SIDE + 1 + a, 1 + b:SIDE + 1 + b])
        new = np.where(mask, new, 0)
        if np.array_equal(new, lab):
            return len(np.unique(lab[mask]))
        lab = new


def trail_length(mask):
    """踏み跡をつないだ長さ（m）：隣り合う踏み跡のマスを、輪を作らずにいちばん短くつなぐ線の合計（縦横1、斜め√2）"""
    c4, c8 = pieces(mask, False), pieces(mask, True)
    return float((mask.sum() - c4) + (c4 - c8) * np.sqrt(2))


def overlap(a, b):
    """重なり（芝生ごと）：両方の踏み跡のマス÷どちらかの踏み跡のマス。どちらもなければ nan"""
    n = cells(a | b).astype(float)
    return np.where(n > 0, cells(a & b) / np.where(n > 0, n, 1), np.nan)


# ---- 共通の場の確かめの値 ----
FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "straight_sum_15": 373.4338,
    "rim_mean_15": 35.6667,
    "lawn1_pairs_first10": ["CE", "AE", "DF", "AE", "CD", "BF", "BC", "CD", "BF", "DE"],
    "lawn1_feel_first3": [0.9919, 0.9956, -0.6275],
    "lawn1_length_first5": [39.4142, 43.8284, 37.4142, 43.8284, 23.4142],
    "lawn1_trail_300_1000_3000": [7, 62, 56],
    "lawn1_top_cell_xy_count": [28, 1, 737],
    "lawn1_grass_passes": 16930,
    "mean_trail_300_1000_3000": [6.9167, 58.3833, 62.7667],
    "all_trail_3000": 3766,
    "mean_length_first300_last300": [31.6313, 31.0333],
    "mean_trail_length": 63.7541,
    "all_grass_passes": 922315,
}


def field_check(s=None):
    """共通の場の確かめの値（丸める前）。s に simulate(keep_at=(30, 100)) の結果を渡すと、歩かせ直さない"""
    s = s or simulate(keep_at=(30, 100)); m = trail(s["trod"]); up = np.triu_indices(6, 1)
    to, feel = generators(1); u = to[0].random(GROUP); z = feel[0].standard_normal((SIDE - 2, SIDE - 2)); p = np.where(GRASS, s["passes"][0], -1); y, x = np.unravel_index(p.argmax(), p.shape)
    return {"straight_sum_15": float(straight_length()[up].sum()), "rim_mean_15": float(rim_length()[up].mean()),
            "lawn1_pairs_first10": ["ABCDEF"[a] + "ABCDEF"[b] for a, b in (PAIRS[int(v * 15)] for v in u)], "lawn1_feel_first3": [float(v) for v in z[0, :3]],
            "lawn1_length_first5": [float(v) for v in s["length"][0, 0, :5]], "lawn1_trail_300_1000_3000": [int(cells(trail(s["keep"][k]))[0]) for k in (30, 100)] + [int(cells(m)[0])],
            "lawn1_top_cell_xy_count": [int(x), int(y), int(p.max())], "lawn1_grass_passes": int(s["grass"][0].sum()),
            "mean_trail_300_1000_3000": [float(cells(trail(s["keep"][k])).mean()) for k in (30, 100)] + [float(cells(m).mean())], "all_trail_3000": int(cells(m).sum()),
            "mean_length_first300_last300": [float(s["length"][:, :30].mean()), float(s["length"][:, -30:].mean())],
            "mean_trail_length": float(np.mean([trail_length(v) for v in m])), "all_grass_passes": int(s["grass"].sum())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
