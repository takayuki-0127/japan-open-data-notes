"""共通：フォント・保存先・はぐれた相手探しの共通の場（場の種3285）"""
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


# ---------------- 共通の場（場の種3285） ----------------
# 架空の会場は10×10＝100マス。大人の連れ2人が、別々のマスから同時に1歩ずつ動く。1歩＝上下左右の隣のマスへ1つ進むこと。
# でたらめに歩く人は、上下左右を同じ割合で選び、会場の外への向きを選んだら、その1歩は動かない。
# 会った＝見える距離の中に入った、または隣どうしで入れちがった（すれ違い）。歩数は、2人が同時に進めた歩の数。
FIELD_SEED = 3285
SIDE = 10
PAIRS = 20000                            # 歩かせる組の数（どの動き方でも同じ始めの位置を使う）
SPOTS = ((2, 2), (7, 7), (7, 2), (2, 7))  # 目印のマス（横, 縦）。1か所なら頭の1つ、4か所なら全部
WAITS = {"random_wait": ("random", "wait"), "random_random": ("random", "random"),
         "route_wait": ("route", "wait"), "route_route": ("route", "route")}

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "first5_a": [59, 13, 55, 28, 45],
    "first5_b": [53, 35, 58, 73, 32],
    "first5_way": [1, 1, 1, 0, 0, 1, 1, 0, 1, 0],
    "path_9_to_12": [9, 19, 18, 17],
    "mean_dist": 6.6667,
    "random_wait_mean": 271.9651,
    "random_wait_slow": 988.8877,
    "random_wait_walked": 270.6174,
    "random_wait_walked_first5": [67, 84, 113, 258, 57],
    "random_wait_longest": 4034,
    "random_random_mean": 164.3676,
    "random_random_slow": 552.6037,
    "random_random_walked": 163.9084,
    "random_random_walked_first5": [100, 149, 153, 53, 13],
    "random_random_longest": 1697,
    "route_wait_mean": 66.3333,
    "route_wait_slow": 156.5414,
    "route_wait_walked": 66.9739,
    "route_wait_walked_first5": [6, 18, 3, 48, 116],
    "route_wait_longest": 197,
    "route_route_mean": 49.7525,
    "route_route_slow": 94.0783,
    "route_route_walked": 49.8881,
    "route_route_walked_first5": [46, 9, 2, 24, 95],
    "route_route_longest": 99,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b, reps=1000):
    """別々に歩かせた2つの組の集まりの、平均の比 a÷b と、組を選び直した幅（2.5〜97.5%、引き直しの種1）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    r = [a[g.integers(0, len(a), len(a))].mean() / b[g.integers(0, len(b), len(b))].mean() for _ in range(reps)]
    return float(a.mean() / b.mean()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 会場 ----
def make_hall(side=SIDE, edge="stay"):
    """マスの番号＝side×縦＋横。to＝でたらめに歩くときの行き先［マス×4］（右・左・上・下）、deg＝選ぶ向きの数、
    P＝でたらめに歩くときの1歩の割合［マス×マス］、dist＝2マスの間の歩数、path＝順に回る道のマスの並び。
    edge="stay"＝4つの向きを同じ割合で選び、会場の外への向きなら、その1歩は動かない（基本）。
    edge="inside"＝会場の外への向きは選ばない（確かめ用。行ける隣だけを前から詰める）"""
    n = side * side; c = np.arange(n); x, y = c % side, c // side
    to = np.stack([np.where(x < side - 1, c + 1, c), np.where(x > 0, c - 1, c),
                   np.where(y < side - 1, c + side, c), np.where(y > 0, c - side, c)], 1)
    deg = np.full(n, 4); near = to.copy()
    if edge == "inside":
        deg = (to != c[:, None]).sum(1); near = np.where(to == c[:, None], n, to)
        to = np.take_along_axis(to, np.argsort(to == c[:, None], axis=1, kind="stable"), 1)
    P = np.zeros((n, n))
    for k in range(4):
        np.add.at(P, (c, to[:, k]), (k < deg) / deg)
    path = np.concatenate([side * r + (np.arange(side) if r % 2 == 0 else np.arange(side)[::-1]) for r in range(side)])
    return {"side": side, "n": n, "x": x, "y": y, "to": to, "deg": deg, "P": P, "path": path, "near": near,
            "out": 1 / deg, "dist": np.abs(x[:, None] - x) + np.abs(y[:, None] - y)}


# ---- 動き方が決まっているとき：始めの位置を全部並べる ----
def lap(hall, path=None):
    """端まで行って同じ道を戻る1往復のマスの並び（10×10なら198歩で元に戻る）"""
    p = hall["path"] if path is None else path
    return np.concatenate([p, p[-2:0:-1]])


def tracks_route(hall, steps, path=None, delay=0):
    """順に回る人のマス［始めの位置×向き, 時刻0〜steps］。始めの位置はマスの番号順、向きは道の前向き・後ろ向き。
    delay 歩だけ待ってから歩き出す"""
    w = lap(hall, path); at = np.empty(hall["n"], np.int64); at[w[:hall["n"]]] = np.arange(hall["n"])
    t = np.maximum(np.arange(steps + 1) - delay, 0)
    return w[np.stack([at[:, None] + t, -at[:, None] + t], 1).reshape(-1, steps + 1) % len(w)]


def tracks_wait(hall, steps):
    """その場で待つ人のマス［始めの位置×2, 時刻］（順に回る人と同じ形にするため、同じ行を2つずつ並べる）"""
    return np.repeat(np.repeat(np.arange(hall["n"]), 2)[:, None], steps + 1, 1)


def tracks_spot(hall, steps, spot=SPOTS[0]):
    """目印へ行って待つ人のマス［始めの位置×2, 時刻］。横を先に合わせ、そのあと縦を合わせる"""
    gx, gy = spot; t = np.arange(steps + 1); x, y = hall["x"][:, None], hall["y"][:, None]
    dx = np.minimum(t, np.abs(gx - x)); dy = np.minimum(t - dx, np.abs(gy - y))
    return np.repeat(hall["side"] * (y + np.sign(gy - y) * dy) + x + np.sign(gx - x) * dx, 2, 0)


def all_pairs(hall, A, B, sight=0, cross=True, miss=0.0):
    """決まった動きの2人の、全部の始めの位置の組。返すのは left［時刻0〜］＝まだ会っていない割合、
    first［A×B］＝初めて会う時刻（会わなければ−1）。同じマスから始まる組は除く。miss＝会っても気づかない割合"""
    use = A[:, 0][:, None] != B[:, 0]; alive = use.astype(float); first = np.full(use.shape, -1); left = []
    for t in range(A.shape[1]):
        a, b = A[:, t][:, None], B[:, t]
        hit = hall["dist"][a, b] <= sight
        if cross and t:
            hit |= (a == B[:, t - 1]) & (A[:, t - 1][:, None] == b)
        first[hit & use & (first < 0)] = t; alive[hit] *= miss
        left.append(alive.sum() / use.sum())
    return {"left": np.array(left), "first": first, "use": use}


# ---- でたらめに歩くとき：2人の位置の割合を1歩ずつ送る ----
def hop(hall, D):
    """1人目がでたらめに1歩動いたあとの、位置の割合［マス×マス］"""
    W = np.vstack([D * hall["out"][:, None], np.zeros((1, D.shape[1]))])
    return W[hall["near"][:, 0]] + W[hall["near"][:, 1]] + W[hall["near"][:, 2]] + W[hall["near"][:, 3]]


def pair_left(hall, partner="random", sight=0, cross=True, miss=0.0, start=None, end=1e-13, until=None):
    """片方がでたらめに歩き、もう片方が partner（"random"／"wait"）のとき、t 歩たってもまだ会っていない割合［時刻0〜］。
    start［マス×マス］は始めの位置の割合（決めなければ、別々のマスの組をどれも同じ割合）。
    減り方が2歩ごとに同じ割合に落ち着いたら、その先はその割合で続ける。until を決めれば、その歩数で止める"""
    n, P = hall["n"], hall["P"]; see = hall["dist"] <= sight if np.isscalar(sight) else sight
    D = np.where(np.eye(n, dtype=bool), 0, 1 / (n * (n - 1))) if start is None else start.copy()
    D = np.where(see, miss * D, D); S = [D.sum()]
    i, j = np.nonzero(P * P.T * ~np.eye(n, dtype=bool)); swap = P[i, j] * P[j, i]; keep = np.where(see, miss, 1.0)
    while S[-1] > end and (until is None or len(S) <= until):
        E = hop(hall, D)
        if partner == "random":
            E = hop(hall, E.T).T
            if cross:
                E[i, j] -= (1 - miss) * D[j, i] * swap
        D = E * keep; S.append(D.sum())
        if len(S) > 400 and len(S) % 50 == 0:
            r, q = S[-1] / S[-3], S[-21] / S[-23]
            if abs(r - q) < 1e-11 and abs(S[-2] / S[-4] - r) < 1e-10:
                k = int(np.ceil(np.log(end / S[-1]) / np.log(r))) + 1; f = r ** np.arange(1, k + 1)
                return np.concatenate([S, np.stack([S[-2] * f, S[-1] * f], 1).ravel()])
    return np.array(S)


def pair_mean(hall, partner="random", sight=0):
    """pair_left の歩数の平均だけを、連立の式で出す（20×20のように広い会場用。すれ違いは会ったと数える）"""
    n = hall["n"]; free = hall["dist"] > sight; D0 = np.where(free, 1 / (n * (n - 1)), 0.0)
    i, j = np.nonzero(hall["dist"] == 1); swap = hall["out"][i] * hall["out"][j]
    w = 1 / hall["out"]; W = w[:, None] * (w if partner == "random" else np.ones(n))

    def M(v):
        D = W * v; E = hop(hall, D)
        if partner == "random":
            E = hop(hall, E.T).T; E[i, j] -= D[j, i] * swap
        return np.where(free, D - E, 0)
    v = np.zeros((n, n)); r = D0.copy(); z = r / W; p = z; q = (r * z).sum()
    for _ in range(5000):
        A = M(p); k = q / (p * A).sum(); v = v + k * p; r = r - k * A
        if np.abs(r).max() < 1e-13 * D0.max():
            break
        z = r / W; q, old = (r * z).sum(), q; p = z + q / old * p
    return float((W * v).sum())


def mean_steps(left):
    """会うまでの歩数の平均＝まだ会っていない割合を時刻0から足したもの"""
    return float(np.sum(left))


def slow_mean(left, share=0.1):
    """歩数の長い方から share の組の平均"""
    return float(np.minimum(left, share).sum() / share)


def quick_mean(left, line):
    """line 歩以内に会えた組の、歩数の平均と、その組の割合"""
    left = np.append(left, np.full(max(line + 1 - len(left), 0), left[-1]))
    p = -np.diff(np.concatenate([[1.0], left[:line + 1]])); return float((p * np.arange(line + 1)).sum() / p.sum()), float(p.sum())


# ---- 2人を歩かせる ----
def make_starts(seed=FIELD_SEED, pairs=PAIRS, side=SIDE):
    """2人の始めのマス（別々のマス）と、順に回るときの始めの向き（1＝前向き、0＝後ろ向き）"""
    n = side * side; u = np.random.default_rng([seed, 0]).random((pairs, 2)); a = (u[:, 0] * n).astype(np.int64)
    b = (u[:, 1] * (n - 1)).astype(np.int64); b += b >= a
    way = (np.random.default_rng([seed, 1]).random((pairs, 2)) < 0.5).astype(np.int64)
    return a, b, way


def walk_pairs(hall, a, b, way, moves, rng, sight=0, cross=True, miss=0.0, cap=100000):
    """2人を歩かせ、会うまでの歩数を組ごとに返す（cap 歩までに会わなければ−1）。moves は2人の動き方。
    1歩ごとに、でたらめに歩く人の順（1人目・2人目）に、まだ会っていない組の数だけ0〜1を引く"""
    w = lap(hall); at = np.empty(hall["n"], np.int64); at[w[:hall["n"]]] = np.arange(hall["n"])
    out = np.full(len(a), -1); pos = [a.copy(), b.copy()]; go = np.arange(len(a))
    ph = [np.where(way[:, i] == 1, at[pos[i]], -at[pos[i]]) for i in (0, 1)]
    for t in range(cap + 1):
        if t:
            old = [p.copy() for p in pos]
            for i in (0, 1):
                if moves[i] == "random":
                    c = pos[i]; pos[i] = hall["to"][c, (rng.random(len(c)) * hall["deg"][c]).astype(np.int64)]
                elif moves[i] == "route":
                    pos[i] = w[(ph[i] + t) % len(w)]
        hit = hall["dist"][pos[0], pos[1]] <= sight
        if t and cross:
            hit |= (pos[0] == old[1]) & (pos[1] == old[0])
        if miss:
            hit &= rng.random(len(hit)) >= miss
        out[go[hit]] = t; k = ~hit; go = go[k]; pos = [p[k] for p in pos]; ph = [p[k] for p in ph]
        if not len(go):
            break
    return out


def exact_left(hall, name, **kw):
    """4つの動き方の、まだ会っていない割合［時刻0〜］（式で決まる値。歩かせない）"""
    one, two = WAITS[name]
    if one == "random":
        return pair_left(hall, two, **kw)
    T = 2 * len(lap(hall)); A = tracks_route(hall, T)
    return all_pairs(hall, A, A if two == "route" else tracks_wait(hall, T), **kw)["left"]


def field_check():
    """共通の場の確かめの値（丸める前）"""
    hall = make_hall(); a, b, way = make_starts()
    g = {"first5_a": a[:5].tolist(), "first5_b": b[:5].tolist(), "first5_way": way[:5].ravel().tolist(),
         "path_9_to_12": hall["path"][9:13].tolist(), "mean_dist": float(hall["dist"].sum() / (100 * 99))}
    for k, (name, moves) in enumerate(WAITS.items()):
        L = exact_left(hall, name); v = walk_pairs(hall, a, b, way, moves, np.random.default_rng([FIELD_SEED, 2, k]))
        g[name + "_mean"] = mean_steps(L); g[name + "_slow"] = slow_mean(L)
        g[name + "_walked"] = float(v.mean()); g[name + "_walked_first5"] = v[:5].tolist(); g[name + "_longest"] = int(v.max())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
