"""共通：フォント・保存先・板の敷き詰めの共通の場（場の種3897）

縦1マス×横2マスの板（向きは縦にも横にもできる）を、マス目の枠に重ねず、はみ出さずに敷く。
3つの集まりを使う。
  全部の敷き方 … すき間なく埋めた敷き方を全部並べ、どれも同じ重みで数える（乱数なし）
  順に置く     … 左上のマスから右へ、次の行へと進み、空いたマスに板を横か縦かを半々で置く。片方しか置けなければその向き、
                 どちらも置けなければ、そのマスを空けて進む
  でたらめに置く … 板を置ける空いた2マスの組の全部から同じ割合で1つ選んで置くことを、置けなくなるまで続ける
敷き方は［通り×行×列］の配列で持つ。0＝横の板の左、1＝横の板の右、2＝縦の板の上、3＝縦の板の下、4＝空き
"""
from functools import lru_cache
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
PURPLE = "#7a5bb5"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場 ----------------
FIELD_SEED = 3897
FIELD_RUNS = 20000
BATCH = 20000                  # まとめて計算する回数（メモリを抑えるため）
LEFT, RIGHT, TOP, BOTTOM, EMPTY = 0, 1, 2, 3, 4


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と幅（平均±1.96×標準誤差）。1回（1つの枠）を1つの単位にする"""
    x = np.asarray(x, float); m = x.mean(); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - e), float(m + e)


# ---- 1行ずつ数える ----
@lru_cache(None)
def row_moves(w):
    """幅 w の1行の埋め方の全部。s＝上の行から出ている縦の板のマス、v＝この行から下へ出す縦の板のマス（いちばん右のマスを1の位とした2進の桁で表す）。
    残りのマスは横の板で埋まる（続くマスの数がどれも偶数）。s の小さい順、同じ s なら v の小さい順に並べる。
    返り値：s、v、始まりの番号［2^w＋1］、行の中身［埋め方×w］"""
    full = (1 << w) - 1; r = np.arange(1 << w); even = np.ones(1 << w, bool)
    for m in r:
        run = 0
        for x in range(w):
            if m >> x & 1:
                run += 1
            else:
                even[m] &= run % 2 == 0; run = 0
        even[m] &= run % 2 == 0
    vs = [r[((r & a) == 0) & even[full ^ (r | a)]] for a in r]
    s, v = np.repeat(r, [len(q) for q in vs]), np.concatenate(vs)
    kind = np.zeros((len(s), w), np.uint8); prev = np.zeros(len(s), np.uint8)   # prev：左のマスが横の板の左か
    for x in range(w):
        b = w - 1 - x; up = (s >> b & 1) == 1; dn = (v >> b & 1) == 1
        k = np.where(up, BOTTOM, np.where(dn, TOP, np.where(prev == 1, RIGHT, LEFT)))
        kind[:, x] = k; prev = (k == LEFT).astype(np.uint8)
    return s, v, np.searchsorted(s, np.arange((1 << w) + 1)), kind


def rows_left(h, w, holes=()):
    """返り値 B：B[k][s]＝上から s が出ているとき、k 行目から下を埋める通りの数（大きな数でもあふれない整数）。
    holes は使わないマス（行・列）"""
    s, v, _, _ = row_moves(w); hole = [0] * h
    for y, x in holes:
        hole[y] |= 1 << (w - 1 - x)
    big = object if h * w > 140 else np.int64
    B = [None] * (h + 1); B[h] = np.zeros(1 << w, big); B[h][0] = 1; r = np.arange(1 << w)
    for k in range(h - 1, -1, -1):
        t = np.zeros(1 << w, big); np.add.at(t, s, B[k + 1][v])
        if hole[k]:                       # 使わないマスは「上から出ている」と同じに見なし、そこへ本当に出ている形は0にする
            t = np.where(r & hole[k], 0, t[r | hole[k]])
        B[k] = t
    return B


def count(h, w, holes=()):
    """敷き方の数（回す・裏返すと重なるものも別に数える）。狭い方を幅にして数える"""
    if w > h:
        h, w, holes = w, h, [(x, y) for y, x in holes]
    return int(rows_left(h, w, holes)[0][0])


def all_ways(h, w):
    """全部の敷き方［通り×h×w］。上の行から、row_moves の並びの順に枝分かれさせた順"""
    s, v, at, kind = row_moves(w); B = rows_left(h, w)
    ids = np.zeros((1, 0), np.int32); state = np.zeros(1, np.int64)
    for k in range(h):
        n = at[state + 1] - at[state]; back = np.repeat(np.arange(len(state)), n)
        first = np.repeat(at[state] - np.concatenate([[0], np.cumsum(n)[:-1]]), n); j = first + np.arange(len(back))
        ok = B[k + 1][v[j]] > 0; back, j = back[ok], j[ok]
        ids = np.column_stack([ids[back], j.astype(np.int32)]); state = v[j]
    return kind[ids]


def count_long(h, w, size):
    """縦1マス×横 size マスの板での敷き方の数。マスを左上から順に見て、空いたマスに横か縦かで置く（埋まったマスの形ごとにまとめて足す）"""
    if w > h:
        h, w = w, h
    now = {0: 1}; tall = sum(1 << (w * k) for k in range(size)); flat = (1 << size) - 1
    for i in range(h * w):
        y, x = divmod(i, w); nxt = {}
        for m, c in now.items():          # m の1の位＝いま見ているマス
            for b in ([0] if m & 1 else ([flat] if x + size <= w and not m & flat else []) + ([tall] if y + size <= h else [])):
                q = (m | b) >> 1; nxt[q] = nxt.get(q, 0) + c
        now = nxt
    return now.get(0, 0)


def pick_ways(h, w, n, rng):
    """全部の敷き方から、どれも同じ割合で n 通りを引く（重なりあり）。乱数は random((n, h)) を1回だけ引き、上の行から使う"""
    s, v, at, kind = row_moves(w); B = rows_left(h, w); u = rng.random((n, h))
    ids = np.zeros((n, h), np.int32); state = np.zeros(n, np.int64)
    for k in range(h):
        c = np.concatenate([[0.0], np.cumsum(B[k + 1][v].astype(float))])
        t = c[at[state]] + u[:, k] * (c[at[state + 1]] - c[at[state]])
        ids[:, k] = np.searchsorted(c, t, side="right") - 1; state = v[ids[:, k]]
    return kind[ids]


# ---- 置いていく ----
def in_order(h, w, runs, rng, p_flat=0.5):
    """順に置く。乱数は random((runs, h×w)) を1回だけ引き、マスの番号で使う（p_flat より小さければ横）"""
    if runs > BATCH:                      # 分けて引いても、乱数の並びは同じ
        return np.concatenate([in_order(h, w, min(BATCH, runs - i), rng, p_flat) for i in range(0, runs, BATCH)])
    u = rng.random((runs, h * w)); K = np.full((runs, h, w), 9, np.uint8)
    for i in range(h * w):
        y, x = divmod(i, w); free = K[:, y, x] == 9
        flat = free & (K[:, y, x + 1] == 9) if x + 1 < w else np.zeros(runs, bool)
        down = free if y + 1 < h else np.zeros(runs, bool)
        a = flat & (~down | (u[:, i] < p_flat)); b = down & ~a
        K[free & ~a & ~b, y, x] = EMPTY
        if x + 1 < w:
            K[a, y, x] = LEFT; K[a, y, x + 1] = RIGHT
        if y + 1 < h:
            K[b, y, x] = TOP; K[b, y + 1, x] = BOTTOM
    return K


def order_weight(K, p_flat=0.5):
    """すき間なく埋めた敷き方の1つずつが、順に置いたときにできる確率（合計＝全部埋まる割合）"""
    n, h, w = K.shape; W = np.ones(n)
    for y in range(h - 1):                # いちばん下の行には、選べる所がない
        for x in range(w - 1):
            both = K[:, y, x + 1] != BOTTOM
            W *= np.where(both & (K[:, y, x] == LEFT), p_flat, np.where(both & (K[:, y, x] == TOP), 1 - p_flat, 1.0))
    return W


def places(h, w, size=2):
    """板を置ける所の全部［所×size］（マスの番号）。横を上の行から、次に縦を上の行から"""
    flat = [[y * w + x + k for k in range(size)] for y in range(h) for x in range(w - size + 1)]
    tall = [[(y + k) * w + x for k in range(size)] for y in range(h - size + 1) for x in range(w)]
    return np.array(flat + tall), len(flat)


def at_random(h, w, runs, rng, size=2):
    """でたらめに置く。乱数は random((runs, 所の数)) を1回だけ引き、小さい順に試して、空いていれば置く
    （空いた所から同じ割合で1つずつ選ぶのと同じ）。size＝2 なら敷き方の配列、ほかは 4＝空き・0＝板 の配列"""
    if runs > BATCH:                      # 分けて引いても、乱数の並びは同じ
        return np.concatenate([at_random(h, w, min(BATCH, runs - i), rng, size) for i in range(0, runs, BATCH)])
    P, flats = places(h, w, size); order = np.argsort(rng.random((runs, len(P))), axis=1); K = np.full((runs, h * w), EMPTY, np.uint8)
    r = np.arange(runs)
    for k in range(len(P)):
        i = order[:, k]; c = P[i]; ok = (K[r[:, None], c] == EMPTY).all(1)
        for m in range(size):
            K[r[ok], c[ok, m]] = np.where(i[ok] < flats, LEFT, TOP) + m if size == 2 else 0
    return K.reshape(runs, h, w)


# ---- 数える ----
def left_over(K):
    """空いたマスの数"""
    return (K == EMPTY).sum((1, 2))


def along_edge(K):
    """ふちのマス（角の4マスを除く）のうち、板がふちに沿って寝ているマスの割合"""
    flat = K < TOP; n, h, w = K.shape
    a = flat[:, [0, -1], 1:-1].sum((1, 2)) + (~flat[:, 1:-1, :][:, :, [0, -1]]).sum((1, 2))
    return a / (2 * (h - 2) + 2 * (w - 2))


def four_corners(K):
    """4枚の別の板の角が1点に集まる所の数"""
    a, b, c = K[:, :-1, :-1], K[:, :-1, 1:], K[:, 1:, :-1]
    return ((a != LEFT) & (c != LEFT) & (a != TOP) & (b != TOP)).sum((1, 2))


def cut_lines(K):
    """枠の端から端まで、板を切らずに通るまっすぐの線の数（縦の線、横の線）。枠のふちは数えない"""
    return (~(K[:, :, :-1] == LEFT).any(1)).sum(1), (~(K[:, :-1, :] == TOP).any(2)).sum(1)


def tall_minus_flat(K):
    """縦の板の数−横の板の数"""
    return (K == TOP).sum((1, 2)).astype(int) - (K == LEFT).sum((1, 2)).astype(int)


def pairs(K):
    """2枚の板が並んで正方形になっている所の数（1枚の板が2か所に入ってもよい）"""
    return ((K[:, :-1] == LEFT) & (K[:, 1:] == LEFT)).sum((1, 2)) + ((K[:, :, :-1] == TOP) & (K[:, :, 1:] == TOP)).sum((1, 2))


def pairs_apart(K):
    """同じ板を2回使わないとき、正方形をいちばん多く取れる数（続いた板の列ごとに、2枚で1か所）"""
    n = np.zeros(len(K), int)
    for M in ((K == LEFT), (K == TOP).transpose(0, 2, 1)):
        used = np.zeros((len(K), M.shape[2]), bool)
        for y in range(M.shape[1] - 1):
            hit = M[:, y] & M[:, y + 1] & ~used; n += hit.sum(1); used = hit
    return n


def over_middle(h, w, row=None):
    """上から row 行目の下の線（既定はまん中）をまたぐ板の数の分かれ方：［0枚, 1枚, …］の通り数（全部の敷き方）"""
    row = h // 2 if row is None else row
    a, b = rows_left(row, w), rows_left(h - row, w)
    s, v, _, _ = row_moves(w); f = np.zeros(1 << w, np.int64); f[0] = 1      # 上から row 行を埋め、下へ出す形ごとの数
    for _ in range(row):
        t = np.zeros(1 << w, np.int64); np.add.at(t, v, f[s]); f = t
    out = [0] * (w + 1)
    for m in np.nonzero(f)[0]:
        out[bin(m).count("1")] += int(f[m]) * int(b[0][m])
    return out


def moves_to_fill(k):
    """2マスだけ空いた枠［行×列］を全部埋めるのに、動かす板のいちばん少ない枚数。
    空きのとなりの板を1枚ずらすと空きが1つ動く。もう片方の空きに届くまでを、少ない枚数から順に探す"""
    h, w = k.shape; k = k.ravel(); step = {LEFT: 1, RIGHT: -1, TOP: w, BOTTOM: -w}
    a, b = np.nonzero(k == EMPTY)[0]; seen = {int(a)}; now = [int(a)]; n = 0
    while now:
        nxt = []
        for i in now:
            y, x = divmod(i, w)
            for j in (i - 1 if x else -1, i + 1 if x + 1 < w else -1, i - w, i + w if y + 1 < h else -1):
                if j < 0:
                    continue
                if j == b:
                    return n
                if k[j] == EMPTY:
                    continue
                z = j + step[int(k[j])]
                if z not in seen:
                    seen.add(z); nxt.append(z)
        now = nxt; n += 1
    return -1


# ---- 絵 ----
def draw_ways(ax, k, moved=()):
    """敷き方1つの絵。横の板＝LIGHT、縦の板＝白、空き＝斜線。moved（左上のマスの行・列）の板は PURPLE の縁"""
    h, w = k.shape
    for y in range(h):
        for x in range(w):
            if k[y, x] in (LEFT, TOP, EMPTY):
                a, b = (2, 1) if k[y, x] == LEFT else (1, 2) if k[y, x] == TOP else (1, 1); m = (y, x) in moved
                ax.add_patch(plt.Rectangle((x + .04, y + .04), a - .08, b - .08, fc=LIGHT if k[y, x] == LEFT else "white", ec=PURPLE if m else INK,
                                           lw=2.5 if m else 1, hatch="////" if k[y, x] == EMPTY else None, zorder=3 if m else 2))
    ax.set_xlim(-.05, w + .05); ax.set_ylim(h + .05, -.05); ax.set_aspect("equal"); ax.axis("off")


# ---- 確かめの値 ----
def field_check():
    A = all_ways(6, 6); W = order_weight(A)
    R = at_random(6, 6, FIELD_RUNS, np.random.default_rng([FIELD_SEED, 0])); O = in_order(6, 6, FIELD_RUNS, np.random.default_rng([FIELD_SEED, 1]))
    r, o = left_over(R), left_over(O); a, b = cut_lines(A)
    return {"ways_5x6": len(all_ways(5, 6)), "ways_6x6": len(A), "ways_6x8": count(6, 8), "ways_8x8": count(8, 8), "ways_4x12_long3": count_long(4, 12, 3),
            "first_way_rows": ["".join(map(str, q)) for q in A[0]], "way_1001_rows": ["".join(map(str, q)) for q in A[1000]],
            "sum_four_corners": int(four_corners(A).sum()), "sum_cut_lines": int((a + b).sum()), "sum_pairs": int(pairs(A).sum()),
            "sum_along_edge_cells": int(np.rint(along_edge(A) * 16).sum()), "sum_abs_tall_minus_flat": int(np.abs(tall_minus_flat(A)).sum()),
            "order_full_pct": float(W.sum() * 100),
            "random_first10": [int(q) for q in r[:10]], "random_sum_left": int(r.sum()), "random_full": int((r == 0).sum()), "random_two_left": int((r == 2).sum()),
            "order_first10": [int(q) for q in o[:10]], "order_sum_left": int(o.sum()), "order_full": int((o == 0).sum())}


FIELD_EXPECTED = {
    "ways_5x6": 1183, "ways_6x6": 6728, "ways_6x8": 167089, "ways_8x8": 12988816, "ways_4x12_long3": 249,
    "first_way_rows": ["010101"] * 6, "way_1001_rows": ["010101", "220122", "330133", "220122", "332233", "013301"],
    "sum_four_corners": 34272, "sum_cut_lines": 22706, "sum_pairs": 59560, "sum_along_edge_cells": 70528, "sum_abs_tall_minus_flat": 27216,
    "order_full_pct": 88.0737,
    "random_first10": [2, 2, 6, 4, 4, 4, 4, 2, 4, 4], "random_sum_left": 70804, "random_full": 782, "random_two_left": 6719,
    "order_first10": [0] * 10, "order_sum_left": 4698, "order_full": 17651,
}


def rounded(got, nd=4):
    return {k: round_half_up(v, nd) if isinstance(v, float) else v for k, v in got.items()}
