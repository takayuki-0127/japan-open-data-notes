"""共通：フォント・保存先・線の交差の共通の場（場の種3141）"""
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


# ---------------- 共通の場（場の種3141） ----------------
# 架空のつながりを、丸と、丸と丸を結ぶまっすぐな線で描く図1,000枚。どの線も違う2つの丸を結び、同じ組は2度結ばない。
# 丸を置く場所（円の上・格子・2列）は先に決めておき、どの丸をどの場所に置くかだけを変える。
FIELD_SEED = 3141
FIGS = 1000                              # 図の枚数
NODES = 20                               # 1枚の丸の数
LINES = 40                               # 1枚の主な線の数
MOVES = 1500                             # 入れかえを試す回数
MARKS = (100, 1500)                      # 並びを残す回数
GROUPS = 4                               # 組の数（1組5個）
INSIDE = 32                              # 組の中の線の数（40本の8割）
UNIT = 1_000_000                         # 場所の座標は、1をこの整数で表す（交わるかどうかは整数で決める）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "fig1_first3_lines": [2, 17, 2, 9, 8, 17],
    "fig1_places": [9, 2, 19, 15, 0, 14, 7, 13, 10, 17, 1, 6, 4, 3, 18, 5, 11, 16, 8, 12],
    "first3_tries_fig1": [3, 6, 3, 19, 19, 7],
    "circle_20_first5": [38, 43, 70, 30, 64],
    "circle_20_mean": 51.329,
    "circle_40_first5": [188, 213, 254, 139, 202],
    "circle_40_mean": 211.336,
    "circle_60_first5": [452, 452, 486, 399, 435],
    "circle_60_mean": 477.716,
    "grid_40_mean": 122.02,
    "grid_40_over_mean": 17.634,
    "grid_40_lap_mean": 9.786,
    "columns_40_mean": 317.937,
    "groups_40_mean": 215.145,
    "center_40_mean": 173.765,
    "moved_100_first5": [102, 75, 89, 108, 83],
    "moved_100_mean": 89.043,
    "moved_1500_first5": [66, 55, 60, 60, 61],
    "moved_1500_mean": 55.068,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """図ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。1枚の図を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ図での2つの割合の差 a÷b − c÷d と幅。図ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


# ---- つながり（どの線がどの丸とどの丸を結ぶか） ----
def pairs_of(n):
    """丸 n 個の、すべての2つの組［組×2］。(0,1),(0,2),…,(1,2),… の順"""
    return np.stack(np.triu_indices(n, 1), 1)


def pick_lines(rng, figs, pool, m):
    """組の一覧 pool から m 組を選ぶ。1枚ごとに0〜1の値を組の数だけ引き、小さい順に m 組"""
    return pool[np.argsort(rng.random((figs, len(pool))), axis=1, kind="stable")[:, :m]]


def links_random(m=LINES, n=NODES, seed=FIELD_SEED, figs=FIGS):
    """でたらめ：全部の組から同じ見込みで m 組。同じ種なら、20本は40本の頭、40本は60本の頭"""
    return pick_lines(np.random.default_rng([seed, 0, n]), figs, pairs_of(n), m)


def links_groups(inside=INSIDE, m=LINES, groups=GROUPS, n=NODES, seed=FIELD_SEED, figs=FIGS):
    """組に分かれる：丸を番号の順に同じ大きさの組に分け、組の中から inside 本、組をまたぐ所から残りを選ぶ"""
    P = pairs_of(n); g = P // (n // groups); same = g[:, 0] == g[:, 1]; rng = np.random.default_rng([seed, 1, n])
    a = pick_lines(rng, figs, P[same], inside); b = pick_lines(rng, figs, P[~same], m - inside)
    return np.concatenate([a, b], 1)


def links_center(hub=NODES - 1, m=LINES, n=NODES, seed=FIELD_SEED, figs=FIGS):
    """1つの中心に集まる：丸0から hub 本、丸0につながらない組から残りを選ぶ"""
    P = pairs_of(n); c = P[:, 0] == 0; rng = np.random.default_rng([seed, 2, n])
    a = pick_lines(rng, figs, P[c], hub); b = pick_lines(rng, figs, P[~c], m - hub)
    return np.concatenate([a, b], 1)


def links_columns(m=LINES, k=NODES // 2, seed=FIELD_SEED, figs=FIGS):
    """2列：左の丸 0〜k−1 と右の丸 k〜2k−1 を結ぶ組だけから m 組"""
    P = pairs_of(2 * k); P = P[(P[:, 0] < k) & (P[:, 1] >= k)]
    return pick_lines(np.random.default_rng([seed, 3, 2 * k]), figs, P, m)


# ---- 始めの並びと、入れかえを試す2つの丸 ----
def start_places(n=NODES, seed=FIELD_SEED, figs=FIGS):
    """でたらめな始めの並び：place[図, 丸]＝その丸を置く場所の番号"""
    return np.argsort(np.random.default_rng([seed, 4, n]).random((figs, n)), axis=1, kind="stable")


def start_columns(k=NODES // 2, seed=FIELD_SEED, figs=FIGS):
    """2列の始めの並び：左の丸は場所 0〜k−1、右の丸は場所 k〜2k−1 の中ででたらめ"""
    u = np.random.default_rng([seed, 5, 2 * k]).random((figs, 2, k))
    p = np.argsort(u, axis=2, kind="stable"); p[:, 1] += k
    return p.reshape(figs, 2 * k)


def tries(n=NODES, moves=MOVES, seed=FIELD_SEED, figs=FIGS, columns=False):
    """入れかえを試す2つの丸 a・b［回×図］。columns=True なら同じ列の2つ"""
    u = np.random.default_rng([seed, 6]).random((moves, figs, 2))
    a = (u[..., 0] * n).astype(np.int64); k = n // 2 if columns else n
    b = (a % k + 1 + (u[..., 1] * (k - 1)).astype(np.int64)) % k + a // k * k
    return a, b


# ---- 丸を置く場所と、場所の組どうしの表 ----
def spots_circle(n=NODES):
    """半径1の円の上に等しい間で n 個（座標は UNIT 倍の整数）"""
    t = 2 * np.pi * np.arange(n) / n
    return np.rint(np.stack([np.cos(t), np.sin(t)], 1) * UNIT).astype(np.int64)


def spots_grid(rows=4, cols=5):
    """間隔1の格子（座標は UNIT 倍の整数）"""
    r, c = np.divmod(np.arange(rows * cols), cols)
    return np.stack([c, r], 1).astype(np.int64) * UNIT


def spots_columns(k=NODES // 2):
    """間隔1で縦に並べた2列。左が場所 0〜k−1、右が k〜2k−1（列の間は1）"""
    c, r = np.divmod(np.arange(2 * k), k)
    return np.stack([c, r], 1).astype(np.int64) * UNIT


def make_table(S, near=0.15):
    """場所の組（＝線を引ける所）どうしの表。
    no[場所, 場所]＝組の番号、cross＝2本の線が端でない所で1点で交わるか、lap＝同じ直線の上で重なるか、
    over＝線が、端でない丸の中心から near 以内を通る数（間隔1の格子で使う）、size＝線の長さ（UNIT 倍の整数）"""
    n = len(S); P = pairs_of(n); no = np.zeros((n, n), np.int64); no[P[:, 0], P[:, 1]] = np.arange(len(P)); no += no.T
    X, Y = (S // UNIT if (S % UNIT == 0).all() else S).T      # 格子と2列は小さな整数のまま使う
    a, b = P.T; dx, dy = X[b] - X[a], Y[b] - Y[a]
    side = np.sign(dx[:, None] * (Y - Y[a][:, None]) - dy[:, None] * (X - X[a][:, None]))   # 組×場所：線のどちら側か
    s1, s2 = side[:, a], side[:, b]                                                       # 組×組
    cross = (s1 * s2 < 0) & (s1 * s2 < 0).T
    t = (X - X[a][:, None]) * dx[:, None] + (Y - Y[a][:, None]) * dy[:, None]              # 線の上のどこか（内積）
    full = dx * dx + dy * dy
    lo, hi = np.minimum(t[:, a], t[:, b]), np.maximum(t[:, a], t[:, b])
    lap = (s1 == 0) & (s2 == 0) & (np.minimum(hi, full[:, None]) > np.maximum(lo, 0)); np.fill_diagonal(lap, False)
    x, y = S.T / UNIT; ex, ey = x[b] - x[a], y[b] - y[a]; L = np.hypot(ex, ey)
    gap = np.abs(ex[:, None] * (y - y[a][:, None]) - ey[:, None] * (x - x[a][:, None])) / L[:, None]
    over = (gap <= near + 1e-9) & (t > 0) & (t < full[:, None]); q = np.arange(len(P)); over[q, a] = over[q, b] = False
    return {"no": no, "cross": cross.astype(np.uint8), "lap": lap.astype(np.uint8), "over": over.sum(1),
            "size": np.rint(L * UNIT).astype(np.int64)}


# ---- 数える ----
def codes(E, place, T):
    """線ごとの、引かれている場所の組の番号［図×線］"""
    r = np.arange(len(E))[:, None]
    return T["no"][place[r, E[..., 0]], place[r, E[..., 1]]]


def count_pairs(c, tab):
    """表 tab（cross か lap）で1になる、線の組の数［図］"""
    m, k = c.shape[1], len(tab); i, j = np.triu_indices(m, 1); c = c.astype(np.int32)
    return np.take(tab.ravel(), np.take(c, i, 1) * k + np.take(c, j, 1)).sum(1, dtype=np.int64)


def crossings(E, place, T):
    return count_pairs(codes(E, place, T), T["cross"])


def per_line(E, place, T):
    """線ごとの交差の数［図×線］。1か所の交差は2本の線に1つずつ入る"""
    c = codes(E, place, T); return T["cross"][c[:, :, None], c[:, None, :]].sum(2, dtype=np.int64)


# ---- 入れかえ ----
def pack(tab):
    """0と1の表の行を、64個ずつまとめて整数にする（交差の数をまとめて数えるため）"""
    k = tab.shape[1]; w = np.zeros((len(tab), -(-k // 64) * 8), np.uint8)
    b = np.packbits(tab, axis=1, bitorder="little"); w[:, :b.shape[1]] = b
    return w.view(np.uint64)


def improve(E, place, T, a, b, goal="cross", marks=MARKS, equal=True):
    """2つの丸の場所を入れかえてみて、点が減るか同じなら動かし、増えるなら戻す（equal=False なら減るときだけ動かす）。
    点は goal="cross" なら交差の数、"length" なら線の長さの合計、"both" なら交差の数＋丸の上を通る所の数。
    marks の回数のところの並びを返す"""
    place = place.copy(); r = np.arange(len(E)); base = r[:, None] * place.shape[1]
    e0, e1 = base + E[..., 0], base + E[..., 1]; no = T["no"]; n = len(no); no = no.ravel()
    k = len(T["cross"]); one, hit = pack(np.eye(k, dtype=np.uint8)), pack(T["cross"])

    def score(p):
        f = p.ravel(); c = np.take(no, np.take(f, e0) * n + np.take(f, e1))
        if goal == "length":
            return np.take(T["size"], c).sum(1)
        drawn = np.take(one, c, 0).sum(1)                       # 図ごとの、線の引かれている組の印
        v = np.bitwise_count(np.take(hit, c, 0) & drawn[:, None]).sum((1, 2), dtype=np.int64) // 2
        return v + np.take(T["over"], c).sum(1) if goal == "both" else v
    now = score(place); out = {}
    for s in range(max(marks)):
        p = place.copy(); p[r, a[s]], p[r, b[s]] = place[r, b[s]], place[r, a[s]]
        v = score(p); ok = v <= now if equal else v < now
        place[ok] = p[ok]; now[ok] = v[ok]
        if s + 1 in marks:
            out[s + 1] = place.copy()
    return out


def field_check():
    """共通の場の確かめの値（丸める前）"""
    C, G, D = make_table(spots_circle()), make_table(spots_grid()), make_table(spots_columns()); p = start_places()
    E = links_random(); a, b = tries()
    g = {"fig1_first3_lines": E[0, :3].ravel().tolist(), "fig1_places": p[0].tolist(),
         "first3_tries_fig1": np.stack([a[:3, 0], b[:3, 0]], 1).ravel().tolist()}
    for m in (20, 40, 60):
        v = crossings(links_random(m), p, C); g["circle_%d_first5" % m] = v[:5].tolist(); g["circle_%d_mean" % m] = float(v.mean())
    c = codes(E, p, G); g["grid_40_mean"] = float(count_pairs(c, G["cross"]).mean())
    g["grid_40_over_mean"] = float(G["over"][c].sum(1).mean()); g["grid_40_lap_mean"] = float(count_pairs(c, G["lap"]).mean())
    g["columns_40_mean"] = float(crossings(links_columns(), start_columns(), D).mean())
    g["groups_40_mean"] = float(crossings(links_groups(), p, C).mean())
    g["center_40_mean"] = float(crossings(links_center(), p, C).mean())
    for t, q in improve(E, p, C, a, b).items():
        v = crossings(E, q, C); g["moved_%d_first5" % t] = v[:5].tolist(); g["moved_%d_mean" % t] = float(v.mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
