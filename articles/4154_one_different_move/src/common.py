"""共通：フォント・保存先・鐘を鳴らす順番の共通の場（場の種4149）"""
from pathlib import Path
import itertools, logging, math, warnings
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


# ---------------- 鐘を鳴らす順番 共通の場 ----------------
FIELD_SEED = 4149
BELLS = 6                      # 鐘の数
FACT = [math.factorial(i) for i in range(10)]


# ---- 1行ごとの動き ----
def moves_of(n):
    """n個の鐘の、1行ごとの動きの全部。1つの動きは、入れかえる組の左の場所（0から数える）を並べた組。
    組どうしは重ならず、1組以上。左の場所から「入れかえない→入れかえる」の順にたどって並べる"""
    out = []

    def go(i, picked):
        if i >= n - 1:
            out.append(tuple(picked)); return
        go(i + 1, picked)
        go(i + 2, picked + [i])
    go(0, [])
    return [m for m in out if m]


def number_of(rows):
    """並び（行ごとに0〜n-1が1回ずつ）の番号。始めの並び 0,1,…,n-1 が0番"""
    rows = np.asarray(rows)
    n = rows.shape[1]
    num = np.zeros(len(rows), dtype=np.int64)
    for i in range(n):
        num += (rows[:, i + 1:] < rows[:, i:i + 1]).sum(1) * FACT[n - 1 - i]
    return num


_made = {}


def field(n=BELLS):
    """返り値：並びの表 P（番号→場所ごとの鐘）、動きの一覧 C、つなぎの表 T（並びの番号×動きの番号→次の並びの番号）"""
    if n not in _made:
        P = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
        C = moves_of(n)
        T = np.empty((len(P), len(C)), dtype=np.int64)
        for j, m in enumerate(C):
            q = P.copy()
            for a in m:
                q[:, [a, a + 1]] = q[:, [a + 1, a]]
            T[:, j] = number_of(q)
        _made[n] = (P, C, T)
    return _made[n]


def move_set(n=BELLS, rule="all"):
    """使ってよい動きの番号。all＝全部、two＝2組以上、one＝1組だけ"""
    k = np.array([len(m) for m in field(n)[1]])
    return np.flatnonzero({"all": k >= 1, "two": k >= 2, "one": k == 1}[rule])


# ---- でたらめに行をつなぐ ----
def walk(rng, runs, rows, n=BELLS, rule="all"):
    """始めの並び（0行目）から、動きをでたらめに選んで rows 行つなぐ。
    乱数は、1行ごとに runs 個の整数（使ってよい動きの何番目か）。返り値：runs×(rows+1) の並びの番号"""
    T, J = field(n)[2], move_set(n, rule)
    x = np.zeros(runs, dtype=np.int64)
    out = np.empty((runs, rows + 1), dtype=np.int64)
    out[:, 0] = 0
    for r in range(1, rows + 1):
        x = T[x, J[rng.integers(len(J), size=runs)]]
        out[:, r] = x
    return out


def first_repeat(W):
    """前に出た並びが初めて出る行（0行目から数える）。出なければ -1"""
    out = np.full(len(W), -1)
    for i, w in enumerate(W):
        seen = set()
        for r, v in enumerate(w.tolist()):
            if v in seen:
                out[i] = r; break
            seen.add(v)
    return out


def step_share(p, n=BELLS, rule="all"):
    """並びごとの割合 p を、でたらめな動き1行ぶん進める"""
    T, J = field(n)[2], move_set(n, rule)
    return p[T[:, J]].mean(1)      # どの動きも、2回続けると元に戻る


def unused_walk(rng, runs, n=BELLS, rule="all", pick="any", rows=None):
    """同じ並びを2度使わないで進む。次に行ける、まだ使っていない並びから選ぶ。
    pick：any＝同じ割合で選ぶ、fewest＝その先に残る行き先がいちばん少ない並び（同じ数なら同じ割合で）、most＝いちばん多い並び。
    rows を書けば、その行で止める。乱数は、1行ごとに runs×動きの数 の0〜1の数（行ける先のうち、数の最も大きい所を選ぶ）。
    返り値：鳴らした行の数（0行目も数える）、rows を書いたときは runs×(rows+1) の番号も（行き止まりの後は -1）"""
    P, C, T = field(n)
    J = move_set(n, rule)
    TJ = T[:, J]
    used = np.zeros((runs, len(P)), dtype=bool)
    used[:, 0] = True
    x, alive, count = np.zeros(runs, dtype=np.int64), np.arange(runs), np.ones(runs, dtype=np.int64)
    path = None if rows is None else np.full((runs, rows + 1), -1)
    if path is not None:
        path[:, 0] = 0
    r = 0
    while len(alive) and (rows is None or r < rows):
        r += 1
        y = TJ[x[alive]]
        free = ~used[alive[:, None], y]
        go = free.any(1)
        alive, y, free = alive[go], y[go], free[go]
        if not len(alive):
            break
        key = rng.random(free.shape)
        if pick != "any":
            left = (~used[alive[:, None, None], TJ[y]]).sum(2)
            key = key + (-left if pick == "fewest" else left)
        key[~free] = -np.inf
        nx = y[np.arange(len(alive)), key.argmax(1)]
        x[alive] = nx
        used[alive, nx] = True
        count[alive] += 1
        if path is not None:
            path[alive, r] = nx
    return count if path is None else (count, path)


def rows_between(n=BELLS, rule="all"):
    """始めの並びから、それぞれの並びまでの最少の行数。行けなければ -1"""
    P, C, T = field(n)
    J = move_set(n, rule)
    d = np.full(len(P), -1); d[0] = 0
    now, k = np.array([0]), 0
    while len(now):
        k += 1
        y = np.unique(T[now][:, J]); y = y[d[y] < 0]
        d[y] = k; now = y
    return d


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
    P, C, T = field()
    W = walk(np.random.default_rng(FIELD_SEED), 4000, 60)
    lead = P[W[:, 1:]][:, :, 0]
    cnt = np.stack([(lead == b).sum(1) for b in range(BELLS)], 1)
    rep = first_repeat(W)
    d = rows_between()
    return {
        "kinds_4_to_8": [len(moves_of(n)) for n in (4, 5, 6, 7, 8)],
        "moving_bells_5_6_7": [float(np.mean([2 * len(m) for m in moves_of(n)])) for n in (5, 6, 7)],
        "orders": int(len(P)), "table_sum_first_10": int(T[:10].sum()),
        "first_run_rows_1_to_8": [int(v) for v in W[0, 1:9]],
        "first_run_row_1": [int(v) + 1 for v in P[W[0, 1]]], "first_run_row_60": [int(v) + 1 for v in P[W[0, 60]]],
        "row_60_number_mean": float(W[:, 60].mean()),
        "runs_with_repeat_by_60": int((rep > 0).sum()), "first_repeat_mean": float(rep[rep > 0].mean()),
        "lead_gap_mean": float((cnt.max(1) - cnt.min(1)).mean()),
        "rows_between_mean": float(d.mean()), "rows_between_max": int(d.max())}


FIELD_EXPECTED = {
    "kinds_4_to_8": [4, 7, 12, 20, 33], "moving_bells_5_6_7": [2.8571, 3.3333, 3.8],
    "orders": 720, "table_sum_first_10": 7731,
    "first_run_rows_1_to_8": [2, 24, 240, 25, 241, 31, 240, 25],
    "first_run_row_1": [1, 2, 3, 5, 4, 6], "first_run_row_60": [5, 1, 6, 4, 2, 3],
    "row_60_number_mean": 353.7538, "runs_with_repeat_by_60": 4000, "first_repeat_mean": 8.094,
    "lead_gap_mean": 22.9725, "rows_between_mean": 4.2208, "rows_between_max": 6}
