"""共通：フォント・保存先・一筆書きの図の共通の場（場の種3885）"""
from pathlib import Path
from itertools import combinations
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


# ---------------- 共通の場（場の種3885） ----------------
# 縦3・横4に並んだ12個の点と、となりどうしを結ぶ17本の線。そこから14本を選び、全部の点がつながった図だけを使う。
# 図は選び方を全部並べ上げる。1枚の図は、使う線の番号のビットを立てた整数1つで持つ。
# 点の番号は左上から右へ0〜11。線の番号は、点の番号の順に「右へ」「下へ」（三角の網目では「右下へ」も）と付ける。
# 1本の線は1回だけなぞる。ペンの居る点に残った線がなくなったら止まる。全部なぞって止まれば「描き切れた」。
# 奇数の点：集まる線の数が奇数の点。0か2つなら一筆で描け、それより多ければ画数は奇数の点の数÷2（決まりどおり）。
FIELD_SEED = 3885
ROWS, COLS, USE = 3, 4, 14     # 点の並び（縦・横）と、選ぶ線の数
SAMPLE_RUNS = 200_000          # 場の確かめで、でたらめになぞる回数

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "lines": 17,
    "connected_figures": 603,
    "first3_figures": [131050, 131034, 131002],
    "figures_by_strokes_1_to_5": [10, 151, 316, 124, 2],
    "mean_strokes": 2.9287,
    "one_stroke_pct": 1.6584,
    "one_stroke_first3": [98297, 98235, 129915],
    "first3_ends": [0, 7, 3, 4, 7, 10],
    "finish_pct_from_first_end": 71.1111,
    "finish_pct_from_last_end": 71.1111,
    "left_mean_from_first_end": 1.4667,
    "sample_first12_left": [0, 0, 0, 0, 0, 4, 0, 0, 4, 4, 0, 0],
    "sample_finish_pct": 71.15,
    "sample_left_mean": 1.4634,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 点と線の土台 ----
class Board:
    """点の数 n と、引いてよい線の一覧 lines（両はしの点の番号）。
    slot[点] はその点に集まる線の番号、goal は線の先の点、ahead[点, 線] は、その線で来てまっすぐ進む先の線（なければ−1）"""

    def __init__(self, n, lines, xy=None):
        self.n, self.lines, self.size, self.xy = n, np.array(lines), len(lines), xy
        at = [[] for _ in range(n)]
        for i, (a, b) in enumerate(lines):
            at[a].append((i, b)); at[b].append((i, a))
        self.width = max(len(v) for v in at)
        self.slot = np.full((n, self.width), -1); self.goal = np.zeros((n, self.width), dtype=np.int64)
        for v, row in enumerate(at):
            for j, (i, w) in enumerate(row):
                self.slot[v, j], self.goal[v, j] = i, w
        self.ahead = np.full((n, self.size), -1)
        if xy is not None:
            for v, row in enumerate(at):
                for i, w in row:
                    for k, u in row:
                        if np.allclose(np.add(xy[w], xy[u]), np.multiply(2, xy[v])):
                            self.ahead[v, i] = k
        # 点ごとの、集まる線のビット（線が63本以上の土台では作らない。そのときは draw_tables と table_degrees を使う）
        self.touch = np.array([sum(1 << i for i, _ in row) for row in at], dtype=np.int64) if self.size < 63 else None


def grid_board(rows, cols, kind="square"):
    """縦 rows・横 cols の点。square は四角、triangle は右下への斜めも、hexagon は下への線を1つおきにした六角の網目"""
    lines = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                lines.append((v, v + 1))
            if r + 1 < rows and (kind != "hexagon" or (r + c) % 2 == 0):
                lines.append((v, v + cols))
            if kind == "triangle" and r + 1 < rows and c + 1 < cols:
                lines.append((v, v + cols + 1))
    return Board(rows * cols, lines, [(c, -r) for r in range(rows) for c in range(cols)])


def full_board(n):
    """n 個の点を全部結んだ図の土台"""
    return Board(n, list(combinations(range(n), 2)))


def ones(x):
    return np.bitwise_count(np.asarray(x, dtype=np.int64)).astype(np.int64)


def degrees(board, figs):
    """図ごと・点ごとの、集まる線の数"""
    return ones(np.asarray(figs, dtype=np.int64)[:, None] & board.touch[None, :])


def connected(board, figs):
    """全部の点がつながっているか"""
    figs = np.asarray(figs, dtype=np.int64)
    near = np.zeros((len(figs), board.n), dtype=np.int64)
    for i, (a, b) in enumerate(board.lines):
        on = figs >> i & 1
        near[:, a] |= on << b; near[:, b] |= on << a
    seen = np.ones(len(figs), dtype=np.int64)
    while True:
        new = seen.copy()
        for v in range(board.n):
            new |= np.where(new >> v & 1, near[:, v], 0)
        if (new == seen).all():
            return seen == (1 << board.n) - 1
        seen = new


def all_figures(board, use):
    """use 本を選ぶ選び方を全部並べ、つながった図だけを返す（消す線の組の、番号の若い順）"""
    drop = board.size - use
    if drop == 0:
        return np.array([(1 << board.size) - 1], dtype=np.int64)
    sets = np.fromiter((v for c in combinations(range(board.size), drop) for v in c), dtype=np.int64).reshape(-1, drop)
    figs = ((1 << board.size) - 1) - (1 << sets).sum(axis=1)
    lonely = np.zeros(len(figs), dtype=bool)
    for t in board.touch:
        lonely |= (figs & t) == 0
    figs = figs[~lonely]
    return figs[connected(board, figs)]


def draw_figures(board, use, count, rng, batch=20_000):
    """使う線をでたらめに選び、つながった図だけを引けた順に count 枚取る（同じ図が何度出てもよい）"""
    got, have = [], 0
    while have < count:
        pick = np.argsort(rng.random((batch, board.size)), axis=1, kind="stable")[:, :use]
        figs = (np.int64(1) << pick).sum(axis=1)
        figs = figs[connected(board, figs)]
        got.append(figs); have += len(figs)
    return np.concatenate(got)[:count]


def draw_tables(board, use, count, rng, batch=2_000):
    """draw_figures と同じ決まりで、線が63本以上の土台でも使える形。使う線の真偽の表と、引いた図の合計（つながらない図も含む）を返す"""
    got, have, tried = [], 0, 0
    a, b = board.lines.T
    while have < count:
        pick = np.argsort(rng.random((batch, board.size)), axis=1, kind="stable")[:, :use]
        on = np.zeros((batch, board.size), dtype=bool); np.put_along_axis(on, pick, True, axis=1)
        mark = np.tile(np.arange(board.n), (batch, 1))          # つながった点どうしの印を、小さいほうにそろえていく
        while True:
            old = mark.copy()
            for i in range(board.size):
                low = np.where(on[:, i], np.minimum(mark[:, a[i]], mark[:, b[i]]), 0)
                mark[on[:, i], a[i]] = low[on[:, i]]; mark[on[:, i], b[i]] = low[on[:, i]]
            if (mark == old).all():
                break
        ok = (mark == 0).all(axis=1); got.append(on[ok]); have += int(ok.sum()); tried += batch
    return np.concatenate(got)[:count], tried, have


def table_degrees(board, on):
    """真偽の表で持った図の、点ごとの集まる線の数"""
    d = np.zeros((len(on), board.n), dtype=np.int64)
    for i, (a, b) in enumerate(board.lines):
        d[:, a] += on[:, i]; d[:, b] += on[:, i]
    return d


def odd_points(board, figs):
    """図ごと・点ごとに、奇数の点かどうか"""
    return degrees(board, figs) % 2 == 1


def strokes_needed(board, figs):
    """最少の画数（つながった図で。奇数の点の数÷2、0なら1）"""
    return np.maximum(1, odd_points(board, figs).sum(axis=1) // 2)


# ---- なぞり方 ----
# rule："random" は残った線から同じ割合で選ぶ。"later" は、その先に続きの線がない点を後回しにする（全部そうなら同じ割合）。
#       "ahead" は、来た向きのまっすぐ先に線が残っていれば必ずそれを選ぶ（なければ同じ割合）。
#       "straight" は、図で4本集まる点に来たら、まっすぐ先の線だけを選ぶ（なければ止まる）。
#       "turn" は、図で4本集まる点に来たら、まっすぐ先の線を後回しにする。どちらも、ほかの点では random と同じ。
def choices(board, rest, at, came, rule, figs):
    """いまの点から選べる線（真偽の表）。rest は残った線、came は来た線の番号（始めは−1）"""
    slot = board.slot[at]
    ok = (slot >= 0) & ((rest[:, None] >> np.maximum(slot, 0) & 1) == 1)
    if rule == "later":
        go_on = ok & (ones(rest[:, None] & board.touch[board.goal[at]]) > 1)
        ok = np.where(go_on.any(axis=1)[:, None], go_on, ok)
    elif rule == "ahead":
        front = ok & (came >= 0)[:, None] & (slot == board.ahead[at, np.maximum(came, 0)][:, None])
        ok = np.where(front.any(axis=1)[:, None], front, ok)
    elif rule in ("straight", "turn"):
        cross = (came >= 0) & (ones(figs & board.touch[at]) == 4)
        front = slot == board.ahead[at, np.maximum(came, 0)][:, None]
        if rule == "turn":
            cross &= (ok & ~front).any(axis=1); front = ~front
        ok = np.where(cross[:, None], ok & front, ok)
    return ok


def trace_random(board, figs, start, rng, rule="random"):
    """1枚につき1回、でたらめになぞる。1歩ごとに、まだ動ける回の数だけ一様な乱数を引く。残った線のビットを返す"""
    figs = np.asarray(figs, dtype=np.int64)
    rest, at, came = figs.copy(), np.array(start, dtype=np.int64), np.full(len(figs), -1)
    live = np.arange(len(figs))
    while len(live):
        ok = choices(board, rest[live], at[live], came[live], rule, figs[live])
        n = ok.sum(axis=1); live, ok, n = live[n > 0], ok[n > 0], n[n > 0]
        if not len(live):
            break
        nth = np.floor(rng.random(len(live)) * n).astype(np.int64)
        j = (np.cumsum(ok, axis=1) > nth[:, None]).argmax(axis=1)
        line = board.slot[at[live], j]
        rest[live] ^= np.int64(1) << line
        at[live], came[live] = board.goal[at[live], j], line
    return rest


def trace_all(board, figs, start, rule="random", count=False):
    """なぞり方を全部たどる。図ごとに、残る線の数（0〜）の起きる割合の表を返す。
    count=True のときは、割合のかわりに、なぞり方の数を返す。同じ場面（図・点・残った線）は1つにまとめる"""
    figs = np.asarray(figs, dtype=np.int64); size = board.size
    out = np.zeros((len(figs), int(ones(figs).max()) + 1))
    who, at, rest = np.arange(len(figs)), np.array(start, dtype=np.int64), figs.copy()
    came, weight = np.full(len(figs), -1), np.ones(len(figs))
    keep = rule in ("straight", "turn", "ahead")
    while len(who):
        ok = choices(board, rest, at, came, rule, figs[who]); n = ok.sum(axis=1); end = n == 0
        np.add.at(out, (who[end], ones(rest[end])), weight[end])
        i, j = np.nonzero(ok)
        if not len(i):
            break
        line = board.slot[at[i], j]
        who, w, rest = who[i], weight[i] / (1 if count else n[i]), rest[i] ^ (np.int64(1) << line)
        at = board.goal[at[i], j]; came = line if keep else np.full(len(i), -1)
        key = ((who * board.n + at) * (size + 1) + came + 1) << size | rest
        key, first, back = np.unique(key, return_index=True, return_inverse=True)
        weight = np.bincount(back, weights=w, minlength=len(key))
        who, at, rest, came = who[first], at[first], rest[first], came[first]
    return out


def left_mean(table):
    """残る線の平均（図ごと）"""
    return table @ np.arange(table.shape[1])


def two_ends(board, figs):
    """奇数の点がちょうど2つの図だけを選び、（図、番号の若い端、もう片方の端）を返す"""
    figs = np.asarray(figs, dtype=np.int64); odd = odd_points(board, figs); two = odd.sum(axis=1) == 2
    return figs[two], odd[two].argmax(axis=1), board.n - 1 - odd[two][:, ::-1].argmax(axis=1)


def same_shape(rows, cols, figs):
    """回す・裏返すと重なる図をまとめた番号（四角い並びの square だけ）"""
    board = grid_board(rows, cols); name = {frozenset(map(int, e)): i for i, e in enumerate(board.lines)}
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    moves = [lambda r, c: (r, c), lambda r, c: (rows - 1 - r, c), lambda r, c: (r, cols - 1 - c),
             lambda r, c: (rows - 1 - r, cols - 1 - c)]
    if rows == cols:
        moves += [lambda r, c, f=f: f(r, c)[::-1] for f in moves[:4]]
    best = None
    for f in moves:
        to = [f(r, c)[0] * cols + f(r, c)[1] for r, c in cells]
        img = np.zeros(len(figs), dtype=np.int64)
        for i, (a, b) in enumerate(board.lines):
            img |= (np.asarray(figs) >> i & 1) << name[frozenset((to[a], to[b]))]
        best = img if best is None else np.minimum(best, img)
    return np.unique(best, return_inverse=True)[1]


# ---- 確かめの値 ----
def field_check():
    b = grid_board(ROWS, COLS); figs = all_figures(b, USE); need = strokes_needed(b, figs)
    one, first, last = two_ends(b, figs)
    t = trace_all(b, one, first); u = trace_all(b, one, last)
    rng = np.random.default_rng(FIELD_SEED)
    pick = rng.integers(0, len(one), SAMPLE_RUNS)
    rest = ones(trace_random(b, one[pick], first[pick], rng))
    return {"lines": b.size, "connected_figures": len(figs), "first3_figures": [int(v) for v in figs[:3]],
            "figures_by_strokes_1_to_5": [int((need == k).sum()) for k in range(1, 6)],
            "mean_strokes": float(need.mean()), "one_stroke_pct": float(100 * (need == 1).mean()),
            "one_stroke_first3": [int(v) for v in one[:3]], "first3_ends": [int(v) for p in zip(first[:3], last[:3]) for v in p],
            "finish_pct_from_first_end": float(100 * t[:, 0].mean()), "finish_pct_from_last_end": float(100 * u[:, 0].mean()),
            "left_mean_from_first_end": float(left_mean(t).mean()),
            "sample_first12_left": [int(v) for v in rest[:12]],
            "sample_finish_pct": float(100 * (rest == 0).mean()), "sample_left_mean": float(rest.mean())}


def rounded(d, nd=4):
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}
