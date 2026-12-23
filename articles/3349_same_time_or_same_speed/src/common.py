"""共通：フォント・保存先・隊形の移り変わりの共通の場（場の種3345）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3c"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3345） ----------------
# 架空の舞台は縦横10の正方形。始めの並びから次の並びへ、1人が1か所へまっすぐ歩いて移る。
# でたらめな並び：1人ずつ舞台のどこかに置き、先に置いた人と1より近ければその人だけ置き直す。
FIELD_SEED = 3345
MOVES = 10000                            # 移り変わりの数（どの決め方でも同じ移り変わりを使う）
PEOPLE = 16                              # 主な人数
PEOPLE_MAX = 32                          # 引いておく人数（8人・16人の並びは、32人の並びの頭）
SIDE = 10.0                              # 舞台の1辺
APART = 1.0                              # でたらめな並びで、隣どうしを離す距離
NEAR = 0.5                               # これより近づいたら「近づきすぎ」（ちょうどは入れない）
RADIUS = 4.0                             # 円の半径（円の真ん中は舞台の真ん中）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "start1_first3": [4.3633, 6.4522, 5.2445, 0.5633, 0.0302, 2.751],
    "goal1_first3": [2.5372, 1.6628, 9.0736, 1.7733, 1.7873, 8.757],
    "mixed1": [11, 14, 2, 15, 6, 8, 10, 7, 13, 9, 0, 12, 5, 1, 4, 3],
    "free_mixed_total": 84.2247,
    "free_mixed_max": 9.6831,
    "free_mixed_near_pairs": 9.4833,
    "free_mixed_near_pct": 100.0,
    "free_sum_to1": [9, 5, 6, 12, 14, 13, 4, 15, 8, 11, 2, 0, 3, 1, 7, 10],
    "free_sum_total": 29.7401,
    "free_sum_max": 4.6402,
    "free_sum_near_pairs": 0.1549,
    "free_sum_near_pct": 14.04,
    "free_longest_to1": [9, 5, 6, 12, 14, 15, 4, 13, 8, 11, 2, 0, 3, 1, 7, 10],
    "free_longest_total": 31.504,
    "free_longest_max": 3.5369,
    "free_longest_near_pairs": 0.0354,
    "free_longest_near_pct": 3.46,
    "circle_mixed_total": 83.2759,
    "circle_mixed_max": 9.1034,
    "circle_mixed_near_pairs": 9.4598,
    "circle_mixed_near_pct": 99.98,
    "circle_sum_total": 26.452,
    "circle_sum_max": 4.2399,
    "circle_sum_near_pairs": 0.0507,
    "circle_sum_near_pct": 4.89,
    "circle_longest_total": 29.0269,
    "circle_longest_max": 3.2213,
    "circle_longest_near_pairs": 0.0328,
    "circle_longest_near_pct": 3.21,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """移り変わりごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√数）。割合は0と1の値を渡す"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """移り変わりごとの値 a・b の、平均どうしの割り算と幅。同じ移り変わりで対にした散らばりから出す"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / abs(b.mean()) / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


# ---- 並び ----
def scatter(rng, moves=MOVES, n=PEOPLE_MAX, apart=APART, side=SIDE):
    """でたらめな並び［移り変わり×人×(横, 縦)］"""
    P = np.empty((moves, n, 2))
    for k in range(n):
        bad = np.arange(moves)
        while len(bad):
            P[bad, k] = rng.random((len(bad), 2)) * side
            d2 = ((P[bad, :k] - P[bad, k][:, None]) ** 2).sum(-1)
            bad = bad[(d2 < apart * apart).any(1)]
    return P


def make_field(seed=FIELD_SEED, moves=MOVES, n=PEOPLE, apart=APART, side=SIDE):
    """始めの並び start・次の並び goal［移り変わり×人×2］と、でたらめな行き先 mixed［移り変わり×人］"""
    start = scatter(np.random.default_rng([seed, 0]), moves, PEOPLE_MAX, apart, side)[:, :n]
    goal = scatter(np.random.default_rng([seed, 1]), moves, PEOPLE_MAX, apart, side)[:, :n]
    mixed = np.argsort(np.random.default_rng([seed, 2]).random((moves, PEOPLE_MAX))[:, :n], 1)
    return start, goal, mixed


def circle(n=PEOPLE, r=RADIUS, turn=0.0):
    """円：真ん中(5, 5)・半径 r に等しい間隔で n か所。turn は隣までの何か所分だけ回すか"""
    a = 2 * np.pi * (np.arange(n) + turn) / n
    return SIDE / 2 + r * np.stack([np.cos(a), np.sin(a)], 1)


def grid():
    """格子：縦横4か所ずつ、間は2（16人）"""
    g = np.array([2.0, 4.0, 6.0, 8.0])
    return np.stack([np.tile(g, 4), np.repeat(g, 4)], 1)


def two_rows():
    """2列：横に8か所ずつ、間は1.2、列と列の間は2（16人）"""
    x = 0.8 + 1.2 * np.arange(8)
    return np.stack([np.tile(x, 2), np.repeat([4.0, 6.0], 8)], 1)


def wedge():
    """くさび形：とがった先から左右へ8か所ずつ、横に0.55・縦に0.9ずつ広がる（16人）"""
    k = np.arange(8); y = 1.85 + 0.9 * k
    return np.concatenate([np.stack([5 - 0.5 - 0.55 * k, y], 1), np.stack([5 + 0.5 + 0.55 * k, y], 1)])


def spread(shape, moves=MOVES):
    """決まった形を、移り変わりの数だけ並べる"""
    return np.broadcast_to(shape, (moves,) + shape.shape)


# ---- だれがどこへ行くか ----
def table(S, G):
    """人から行き先までのまっすぐの距離［移り変わり×人×行き先］"""
    return np.sqrt(((S[:, :, None] - G[:, None]) ** 2).sum(-1))


def shortest_sum(C):
    """合計をいちばん短くする決め方：人ごとの行き先の番号［移り変わり×人］。
    1人ずつ足し、足すたびに、いまの決め方を合計がいちばん短くなるように組みかえる。行き先は人より多くてよい"""
    N, n, m = C.shape; r = np.arange(N)
    if N > 1000:                         # 1,000ずつに分けて解く（答えは同じで、速くなる）
        return np.concatenate([shortest_sum(C[k:k + 1000]) for k in range(0, N, 1000)])
    u, v = np.zeros((N, n + 1)), np.zeros((N, m + 1)); own = np.zeros((N, m + 1), np.int64)
    for i in range(1, n + 1):
        own[:, 0] = i; at = np.zeros(N, np.int64); act = r
        low = np.full((N, m + 1), np.inf); used = np.zeros((N, m + 1), bool); way = np.zeros((N, m + 1), np.int64)
        while len(act):
            j0 = at[act]; used[act, j0] = True; i0 = own[act, j0]; us = used[act]
            cur = C[act, i0 - 1] - u[act, i0][:, None] - v[act, 1:]
            lo, wy = low[act], way[act]
            t = ~us[:, 1:] & (cur < lo[:, 1:])
            lo[:, 1:][t] = cur[t]; wy[:, 1:] = np.where(t, j0[:, None], wy[:, 1:])
            lo2 = np.where(us, np.inf, lo); lo2[:, 0] = np.inf
            j1 = lo2.argmin(1); step = lo2[np.arange(len(act)), j1][:, None]
            u[act[:, None], own[act]] += np.where(us, step, 0); v[act] -= np.where(us, step, 0)
            low[act] = np.where(us, lo, lo - step); way[act] = wy
            at[act] = j1; act = act[own[act, j1] != 0]
        act = r
        while len(act):
            j0 = at[act]; j1 = way[act, j0]; own[act, j0] = own[act, j1]; at[act] = j1; act = act[j1 != 0]
    to = np.zeros((N, n + 1), np.int64)
    for j in range(1, m + 1):
        to[r, own[:, j]] = j - 1
    return to[:, 1:]


def shortest_longest(C):
    """いちばん長く歩く人をいちばん短くする決め方。それが同じ決め方のうちでは、合計がいちばん短いものを選ぶ"""
    to = shortest_sum(C); act = np.arange(len(C))
    while len(act):                      # いまのいちばん長い人の距離以上の道を使わずに決め直せるうちは、続ける
        D = C[act]; top = walk(D, to[act]).max(1)[:, None, None]
        new = shortest_sum(np.where(D >= top, D + 1000.0, D)); ok = walk(D, new).max(1) < top[:, 0, 0]
        act = act[ok]; to[act] = new[ok]
    return to


def nearest_first(C):
    """まだ決まっていない人と行き先のうち、いちばん近い組から1組ずつ決める。行き先の番号と、最後に決まった人の距離"""
    N, n, m = C.shape; r = np.arange(N); D = C.copy(); to = np.zeros((N, n), np.int64)
    for _ in range(n):
        k = D.reshape(N, -1).argmin(1); i, j = k // m, k % m
        to[r, i] = j; last = C[r, i, j]; D[r, i] = np.inf; D[r, :, j] = np.inf
    return to, last


def walk(C, to):
    """人ごとの歩く距離［移り変わり×人］"""
    return np.take_along_axis(C, to[:, :, None], 2)[:, :, 0]


def placed(G, to):
    """人の順に並べた行き先［移り変わり×人×2］"""
    return np.take_along_axis(G, to[:, :, None], 1)


# ---- 途中の近づき方 ----
def seg_min(a, b):
    """相手から見た位置が a から b へまっすぐ動く間の、いちばん近い距離"""
    d = b - a; q = (d * d).sum(-1); t = np.clip(-(a * d).sum(-1) / np.where(q > 0, q, 1), 0, 1)
    return np.sqrt(((a + t[..., None] * d) ** 2).sum(-1))


def closest(S, E, how="time"):
    """2人ずつの全部の組の、移る間のいちばん近い距離［移り変わり×組］。S は始め、E は行き先（人の順）。
    how="time"：全員が同時に出て同時に着く。"speed"：全員が同時に同じ速さで出て、着いた人は立って待つ"""
    i, j = np.triu_indices(S.shape[1], 1)
    if how == "time":
        return seg_min(S[:, i] - S[:, j], E[:, i] - E[:, j])
    d = np.sqrt(((E - S) ** 2).sum(-1)); a, b = d[:, i], d[:, j]; t1, t2 = np.minimum(a, b), np.maximum(a, b)
    def rel(t):
        f = lambda k, w: S[:, k] + (E[:, k] - S[:, k]) * np.minimum(t / np.where(w > 0, w, 1), 1)[..., None]
        return f(i, a) - f(j, b)
    m = rel(t1)
    return np.minimum(seg_min(S[:, i] - S[:, j], m), seg_min(m, rel(t2)))


def near_pairs(S, E, how="time", near=NEAR):
    """near より近づいた組の数（移り変わりごと）"""
    return (closest(S, E, how) < near).sum(1)


# ---- 続けて移る・出る時を遅らせる ----
def tour(S, shapes, decide=shortest_sum, seed=FIELD_SEED):
    """S から shapes を順にたどる。1回ごとの人ごとの歩く距離［回×移り変わり×人］と、最後の立ち位置を返す。
    形どうしでは合計が同じになる決め方がいくつもあるので、距離に1000万分の1より小さい数を足して1つに決める"""
    rng = np.random.default_rng([seed, 4]); at, legs = S, []
    for G in shapes:
        G = np.broadcast_to(G, S.shape); C = table(at, G)
        to = decide(C + 1e-7 * rng.random(C.shape)); legs.append(walk(C, to)); at = placed(G, to)
    return np.array(legs), at


def wait_times(S, E, order, near=NEAR, step=0.1, stand=False):
    """全員が速さ1で歩くとき、order の順に1人ずつ、先に決めた人と near より近づかないいちばん早い出る時を step 刻みで決める。
    出る時［移り変わり×人］と、決められたか［移り変わり］を返す。近づきは2人とも歩いている間だけ見る。
    stand=True なら、出る前と着いた後の立っている人も見る（先に決めた全員が着いた後でもだめなら、決められない）"""
    N, n = order.shape; d = np.sqrt(((E - S) ** 2).sum(-1)); out = np.zeros((N, n)); fine = np.ones(N, bool)
    for k in range(1, n):
        i = order[:, k]; act = np.arange(N); turn = np.zeros(N, np.int64)
        while len(act):
            q = order[act, :k]; a = act[:, None]; me = i[act][:, None]; s = step * turn[act][:, None]
            e, sq = s + d[a, me], out[a, q]; eq = sq + d[a, q]
            def rel(t):
                f = lambda w, t0: S[a, w] + (E[a, w] - S[a, w]) * np.clip((t - t0) / d[a, w], 0, 1)[..., None]
                return f(me, s) - f(q, sq)
            if stand:
                c = np.sort(np.stack(np.broadcast_arrays(s, e, sq, eq)), 0); p = [rel(t) for t in c]
                hit = np.minimum(np.minimum(seg_min(p[0], p[1]), seg_min(p[1], p[2])), seg_min(p[2], p[3])) < near
            else:
                lo, hi = np.maximum(s, sq), np.minimum(e, eq); hit = (hi > lo) & (seg_min(rel(lo), rel(hi)) < near)
            hit = hit.any(1); late = hit & (s[:, 0] > eq.max(1)); fine[act[late]] = False
            go = hit & ~late; out[act[~go], i[act[~go]]] = step * turn[act[~go]]; act = act[go]; turn[act] += 1
    return out, fine


def field_check():
    """共通の場の確かめの値（丸める前）"""
    S, G, mx = make_field(); C = table(S, G); K = table(S, spread(circle()))
    g = {"start1_first3": S[0, :3].ravel().tolist(), "goal1_first3": G[0, :3].ravel().tolist(),
         "mixed1": mx[0].tolist()}
    for t, D, H in (("free", C, G), ("circle", K, spread(circle()))):
        for nm, to in (("mixed", mx), ("sum", shortest_sum(D)), ("longest", shortest_longest(D))):
            w = walk(D, to); p = near_pairs(S, placed(H, to))
            if t == "free" and nm != "mixed":
                g["free_%s_to1" % nm] = to[0].tolist()
            g["%s_%s_total" % (t, nm)] = float(w.sum(1).mean()); g["%s_%s_max" % (t, nm)] = float(w.max(1).mean())
            g["%s_%s_near_pairs" % (t, nm)] = float(p.mean()); g["%s_%s_near_pct" % (t, nm)] = float(100 * (p > 0).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
