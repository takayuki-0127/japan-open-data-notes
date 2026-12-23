"""共通：フォント・保存先・塗り分けの共通の場（場の種3165）"""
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


# ---------------- 共通の場（場の種3165） ----------------
# 架空の図（20・50区画は4,000枚ずつ、200区画は1,000枚）。1辺1の正方形に点をでたらめに置き、それぞれの場所をいちばん近い点の受け持ちにして区画に分ける。
# 境の線を分け合う2つの区画を「隣」とする（角だけで触れる区画は隣にしない）。隣どうしは違う色で塗る。
FIELD_SEED = 3165
AREAS = 50                               # 1枚の主な区画の数
MAPS = {20: 4000, 50: 4000, 200: 1000}   # 区画の数ごとの図の枚数
SIZES = (20, 50, 200)

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "n20_first5_pairs": [43, 43, 44, 45, 44],
    "n20_mean_neighbors": 4.3961,
    "n20_random_first5": [5, 6, 5, 5, 6],
    "n20_random_mean": 4.7325,
    "n20_random_within4_pct": 30.9,
    "n20_many_first5": [4, 4, 4, 5, 4],
    "n20_many_mean": 4.1433,
    "n20_many_within4_pct": 85.325,
    "n20_last_first5": [4, 4, 4, 4, 4],
    "n20_last_mean": 3.9893,
    "n20_last_within4_pct": 99.775,
    "map1_point1": [0.5003, 0.6687],
    "map1_first3_pairs": [0, 14, 0, 15, 0, 17],
    "map1_first8_painted": [1, 3, 30, 6, 35, 42, 4, 28],
    "n50_first5_pairs": [122, 121, 120, 124, 126],
    "n50_mean_neighbors": 4.9883,
    "map1_random_colors": [1, 1, 3, 1, 2, 1, 1, 2, 2, 3, 3, 2, 3, 3, 4, 2, 2, 2, 4, 2, 1, 4, 1, 5, 1, 5, 1, 1, 1, 3, 1, 3, 2, 3, 2, 1, 1, 3, 3, 5, 2, 2, 2, 3, 5, 4, 2, 3, 3, 4],
    "n50_random_first5": [5, 5, 5, 5, 5],
    "n50_random_mean": 5.2925,
    "n50_random_within4_pct": 0.675,
    "n50_many_first5": [5, 4, 5, 5, 4],
    "n50_many_mean": 4.9073,
    "n50_many_within4_pct": 12.2,
    "n50_last_first5": [4, 4, 4, 4, 4],
    "n50_last_mean": 4.014,
    "n50_last_within4_pct": 98.6,
    "n200_first5_pairs": [554, 554, 543, 546, 548],
    "n200_mean_neighbors": 5.4925,
    "n200_random_first5": [6, 6, 6, 6, 6],
    "n200_random_mean": 5.956,
    "n200_random_within4_pct": 0.0,
    "n200_many_first5": [5, 5, 5, 6, 5],
    "n200_many_mean": 5.296,
    "n200_many_within4_pct": 0.0,
    "n200_last_first5": [5, 4, 5, 4, 5],
    "n200_last_mean": 4.615,
    "n200_last_within4_pct": 38.5,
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
    """図ごとの数 a・b の、合計どうしの割り算（%にはしない）と幅。図1枚を1つの単位にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ図での2つの割合の差 a÷b − c÷d と幅。図ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """図ごとの値の列 cols の平均から fn で出す値と、図を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 場を作る ----
def _borders(P, d2, who, near):
    """区画 who の境の線を、近い方から near 個の点だけを相手にして出す。
    返すもの：相手の番号 J［区画×near］、境の両端 A・B［区画×near×2］、境があるか ok、相手を増やさなくてよいか［区画］"""
    W = P[who]; J = np.argsort(d2[who], axis=1, kind="stable")[:, :near]; Q = P[J]     # 相手の点
    v = Q - W[:, None]; mid = (Q + W[:, None]) / 2; u = np.stack([-v[..., 1], v[..., 0]], 2)
    # 境の線の上の点 mid＋t×u のうち、ほかのどの点より自分に近く、正方形の中にある t の範囲
    a = 2 * (u @ v.transpose(0, 2, 1))
    b = ((Q ** 2).sum(2) - (W ** 2).sum(1)[:, None])[:, None, :] - 2 * (mid @ v.transpose(0, 2, 1))
    a = np.concatenate([a, u, -u], 2); b = np.concatenate([b, 1 - mid, mid], 2)
    same = np.arange(J.shape[1]); a[:, same, same] = 0; b[:, same, same] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / a
    hi = np.where(a > 0, t, np.inf).min(2); lo = np.where(a < 0, t, -np.inf).max(2)
    ok = (hi > lo) & ~((a == 0) & (b < 0)).any(2)
    A = mid + np.where(ok, lo, 0)[..., None] * u; B = mid + np.where(ok, hi, 0)[..., None] * u
    # 区画のいちばん遠い角までの距離の2倍より遠い点は、境に関わらない
    far = np.where(ok, np.maximum(((A - W[:, None]) ** 2).sum(2), ((B - W[:, None]) ** 2).sum(2)), 0).max(1)
    dc = ((CORNERS[:, None] - P[None]) ** 2).sum(2); own = dc.argmin(1)                # 正方形の角を受け持つ区画
    for c in range(4):
        far[who == own[c]] = np.maximum(far[who == own[c]], dc[c, own[c]])
    return J, A, B, ok, d2[who, J[:, -1]] > 4 * far


CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)


def make_map(P, first=14):
    """点の場所 P［区画×2］から、隣り合う組 E［組×2］（小さい番号が先、番号の順）と、境の両端 S［組×4］"""
    n = len(P); d2 = ((P[:, None] - P[None]) ** 2).sum(2); d2[np.arange(n), np.arange(n)] = np.inf
    who, near, out = np.arange(n), min(first, n - 1), []
    while len(who):
        J, A, B, ok, enough = _borders(P, d2, who, near); enough |= near == n - 1
        r, k = np.nonzero(ok & enough[:, None]); out.append(np.column_stack([who[r], J[r, k], A[r, k], B[r, k]]))
        who = who[~enough]; near = min(3 * near, n - 1)
    T = np.concatenate(out); T = T[T[:, 0] < T[:, 1]]; T = T[np.lexsort((T[:, 1], T[:, 0]))]
    return T[:, :2].astype(np.int64), T[:, 2:]


def make_points(n=AREAS, maps=None, seed=FIELD_SEED, kind="free"):
    """点の場所［図×点×2］。kind="even" は、正方形を同じ大きさのます目に分け、ますの真ん中の6割の中に1点ずつ置く"""
    m = maps or MAPS.get(n, 4000); k = total_points(n, kind); u = np.random.default_rng([seed, n, 0]).random((m, k, 2))
    if kind == "even":
        w, h = EVEN_GRID[n]; i = np.arange(n); return (np.stack([i % w, i // w], 1) + 0.2 + 0.6 * u) / (w, h)
    return u


EVEN_GRID = {20: (5, 4), 50: (10, 5), 200: (20, 10)}


def total_points(n, kind):
    """kind="blank"（塗らない空き地が2割）のときの点の数。初めの n 個を塗る区画、残りを空き地にする"""
    return int(np.ceil(n / 0.8)) if kind == "blank" else n


def make_rank(n=AREAS, maps=None, seed=FIELD_SEED):
    """でたらめな順の番号［図×区画］。番号の小さい区画から先に塗る。ほかの順の同点もこの番号で決める"""
    u = np.random.default_rng([seed, n, 1]).random((maps or MAPS.get(n, 4000), n))
    return np.argsort(np.argsort(u, axis=1), axis=1)


def make_field(n=AREAS, maps=None, seed=FIELD_SEED, kind="free", shortest=0.0):
    """場：図ごとの隣の一覧 nb（nb[図][区画]＝隣の番号の並び）、でたらめな順の番号 rank、点 P、組 E、境の両端 S。
    kind は点の置き方（free＝でたらめ、blank＝空き地が2割、even＝形のそろった区画）、
    shortest は、これより短い境の2区画を隣としない長さ（正方形の1辺が1）"""
    P = make_points(n, maps, seed, kind); Es, Ss = [], []
    for p in P:
        E, S = make_map(p); keep = (E < n).all(1) & (np.hypot(S[:, 0] - S[:, 2], S[:, 1] - S[:, 3]) >= shortest)
        Es.append(E[keep]); Ss.append(S[keep])
    return {"n": n, "P": P, "E": Es, "S": Ss, "nb": [neighbors(e, n) for e in Es], "rank": make_rank(n, maps, seed)}


def neighbors(E, n):
    nb = [[] for _ in range(n)]
    for a, b in np.asarray(E).tolist():
        nb[a].append(b); nb[b].append(a)
    return nb


# ---- 塗る順（どれも、塗る区画の番号の並びを返す） ----
def order_random(nb, rank):
    return np.argsort(rank).tolist()


def order_many(nb, rank):
    """隣の多い順：隣の数の多い区画から。同じ数なら rank の小さい方から"""
    r = np.asarray(rank).tolist(); return sorted(range(len(nb)), key=lambda i: (-len(nb[i]), r[i]))


def order_last(nb, rank):
    """後回しの順：残っている区画のうち、残っている隣のいちばん少ない区画を1つずつ取りのぞき、
    取りのぞいた逆の順に塗る。同じ少なさなら rank の小さい方を先に取りのぞく"""
    n = len(nb); r = np.asarray(rank).tolist(); deg = [len(x) * n + r[i] for i, x in enumerate(nb)]
    left = set(range(n)); out = []
    while left:
        i = min(left, key=deg.__getitem__); left.remove(i); out.append(i)
        for j in nb[i]:
            deg[j] -= n
    return out[::-1]


ORDERS = {"random": order_random, "many": order_many, "last": order_last}


# ---- 塗り方（色は1から。0は塗れずに残した区画） ----
def paint(nb, order, limit=99):
    """隣で使われていない色のうち、番号のいちばん小さい色で塗る。limit 色までで塗れない区画は0のまま残す"""
    c = [0] * len(nb)
    for i in order:
        used = {c[j] for j in nb[i]}; k = 1
        while k in used:
            k += 1
        c[i] = k if k <= limit else 0
    return c


def paint_even(nb, order, base=5):
    """色の使われ方をそろえる：1〜base のうち塗れる色から、それまでに使った区画のいちばん少ない色を選ぶ（同じなら
    番号の小さい色）。どれも塗れなければ base より先の色を番号の順に使う"""
    c = [0] * len(nb); cnt = [0] * (base + 30)
    for i in order:
        used = {c[j] for j in nb[i]}; can = [k for k in range(1, base + 1) if k not in used]
        if can:
            k = min(can, key=lambda x: (cnt[x], x))
        else:
            k = base + 1
            while k in used:
                k += 1
        c[i] = k; cnt[k] += 1
    return c


def swap_free(nb, c, i, limit=4):
    """区画 i の隣に limit 色が全部あるとき、2色（番号の小さい組から）のつながりをたどって入れかえ、1色を空ける。
    a色の隣から a・b の2色だけでたどれる区画に、i の b色の隣が入っていなければ、たどった区画の a と b を入れかえる。
    空いた色を返す。どの2色でもだめなら0"""
    for a in range(1, limit):
        for b in range(a + 1, limit + 1):
            go = [j for j in nb[i] if c[j] == a]; seen = set(go); bad = {j for j in nb[i] if c[j] == b}
            while go and not (seen & bad):
                go2 = []
                for x in go:
                    for j in nb[x]:
                        if j != i and j not in seen and c[j] in (a, b):
                            seen.add(j); go2.append(j)
                go = go2
            if not (seen & bad):
                for x in seen:
                    c[x] = a + b - c[x]
                return a
    return 0


def paint_swap(nb, order, limit=4):
    """limit 色で塗り、塗れない区画が出るたびに swap_free を1回試す。色と、入れかえを試した回数を返す"""
    c = [0] * len(nb); tried = 0
    for i in order:
        used = {c[j] for j in nb[i]}; k = 1
        while k in used:
            k += 1
        if k > limit:
            tried += 1; k = swap_free(nb, c, i, limit)
        c[i] = k
    return c, tried


def can_paint(nb, k):
    """k 色で全部塗れるか（塗れない組み合わせを全部つぶして確かめる）"""
    n = len(nb); c = [0] * n; full = (1 << k) - 1

    def go(left, top):
        if not left:
            return True
        best = None
        for i in left:                                              # 塗れる色の少ない区画から
            u = 0
            for j in nb[i]:
                if c[j]:
                    u |= 1 << (c[j] - 1)
            f = full & ~u
            if not f:
                return False
            s = (bin(f).count("1"), -len(nb[i]))
            if best is None or s < best[0]:
                best = (s, i, f)
        _, i, f = best; left.remove(i)
        for x in range(min(top + 1, k)):                            # まだ使っていない色は1つだけ試せば足りる
            if f >> x & 1:
                c[i] = x + 1
                if go(left, max(top, x + 1)):
                    return True
        c[i] = 0; left.add(i); return False
    return go(set(range(n)), 0)


def colors_of(field, order="random", **kw):
    """場の図を全部塗った色［図×区画］"""
    f = ORDERS[order]; return np.array([paint(nb, f(nb, r), **kw) for nb, r in zip(field["nb"], field["rank"])])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    g = {}
    for n in SIZES:
        F = make_field(n); t = "n%d_" % n; m = np.array([len(e) for e in F["E"]])
        if n == AREAS:
            g["map1_point1"] = F["P"][0, 0].tolist(); g["map1_first3_pairs"] = F["E"][0][:3].ravel().tolist()
            g["map1_first8_painted"] = order_random(None, F["rank"][0])[:8]
        g[t + "first5_pairs"] = m[:5].tolist(); g[t + "mean_neighbors"] = float(2 * m.mean() / n)
        for o in ORDERS:
            C = colors_of(F, o); u = C.max(1)
            if n == AREAS and o == "random":
                g["map1_random_colors"] = C[0].tolist()
            g[t + o + "_first5"] = u[:5].tolist(); g[t + o + "_mean"] = float(u.mean())
            g[t + o + "_within4_pct"] = float(100 * (u <= 4).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
