"""共通：フォント・保存先・しずくの窓の共通の場（場の種3741）"""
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


# ---------------- 共通の場（場の種3741） ----------------
# 横100mm・縦100mm の架空の窓。始めのしずくが800個付いていて、どれも半径が1分に0.04mm ずつ育つ。
# 円がふれた2つは、水の量を足した1つのしずくになり、場所は水の量で重みを付けた真ん中へ移る。
# しずくは半球と置くので、水の量は 2π÷3×半径の3乗（立方mm）。
# 時間は刻まない。どの2つがいつふれるかを式で出し、早い順に1つずつ進める（step を入れると刻んで進める）。
FIELD_SEED = 3741
WIDTH = 100.0                  # 窓の横（mm）
HEIGHT = 100.0                 # 窓の縦（mm）。y は下の端が0
DROPS = 800                    # 始めのしずくの数
R_LOW, R_HIGH = 0.1, 0.2       # 始めの半径と、あとから付くしずくの半径（mm。この間の一様）
GROW = 0.04                    # 半径の育ち（mm／分）
SQUARE_GROW = 0.076            # 確かめの育ち方：半径の2乗が1分に増える量（半径0.15mm が40分で1.75mm になる）
RUN_OFF = 4.0                  # 流れる場で、流れ始める半径（mm）
NEW_RATE = 0.001               # 流れる場で、空いた所に付く新しいしずく（1平方mm・1分あたり）
RUNS = 400                     # くり返し：合わさるだけの場（80分）
RUNS_FLOW = 100                # くり返し：流れる場（180分）
MINUTES, MINUTES_FLOW = 80, 180
WATER = 2 * np.pi / 3          # 半径の3乗に掛けると水の量（立方mm）

FIELD_EXPECTED = {             # rounded(field_check()) の値（四捨五入で小数4桁）
    "window1_first3_x": [80.5113, 31.7769, 36.8173],
    "window1_first3_y": [81.2345, 72.1821, 67.3093],
    "window1_first3_r": [0.1516, 0.1101, 0.1747],
    "window1_count_0_10_20_40_80": [790, 674, 521, 238, 55],
    "window1_never_merged_0_10_20_40_80": [780, 567, 335, 56, 2],
    "window1_joined_in_largest_0_10_20_40_80": [2, 4, 9, 15, 32],
    "mean100_count_0_10_20_40_80": [790.73, 690.43, 529.95, 251.46, 57.49],
    "mean100_cover_pct_0_10_20_40_80": [0.5835, 6.9366, 17.4798, 37.2731, 53.4847],
    "mean100_water_mm3_0_10_20_40_80": [6.293, 266.5616, 1235.677, 5771.9722, 21207.6707],
    "flow_window1_first_minute": 47.2696,
    "flow_windows1_to_5_runs": [34, 47, 46, 43, 39],
    "flow20_mean_first_minute": 45.8738,
    "flow20_mean_runs": 42.05,
    "flow20_mean_water_before_first": 8255.3533,
    "flow20_mean_water_90_180": 1845.7421,
    "flow20_mean_upper_water_90_180": 1124.2908,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """窓ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√窓の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """窓ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の窓を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 乱数 ----
def first_drops(run, seed=FIELD_SEED, drops=DROPS, width=WIDTH, height=HEIGHT):
    """始めのしずく。1つごとに 横・縦・半径 の順に引く（数を減らすと、前から同じしずくが残る）"""
    u = np.random.default_rng([seed, run, 0]).random((drops, 3))
    return u[:, 0] * width, u[:, 1] * height, R_LOW + (R_HIGH - R_LOW) * u[:, 2]


def later_drops(run, minutes, seed=FIELD_SEED, rate=NEW_RATE, width=WIDTH, height=HEIGHT):
    """あとから付くしずくの候補。1つごとに 前との間・横・縦・半径 の順に引く。付く先がふさがっていれば付かない"""
    per_min = rate * width * height
    n = int(per_min * minutes + 8 * np.sqrt(per_min * minutes) + 20)
    u = np.random.default_rng([seed, run, 1]).random((n, 4))
    t = np.cumsum(-np.log1p(-u[:, 0]) / per_min)
    k = t <= minutes
    return t[k], u[k, 1] * width, u[k, 2] * height, R_LOW + (R_HIGH - R_LOW) * u[k, 3]


# ---- 窓を進める ----
def grow_window(x, y, r, minutes, watch=None, times=(), later=None, run_off=None, step=None,
                law="radius", grow=GROW, first="earliest", place="middle", start=0.0, joins=None, run_x="fixed"):
    """しずくの窓を start 分から minutes 分まで進める。
    x・y・r：始めのしずく　times：見る時刻（分）　watch(t, x, y, r, joined)：見る時刻ごとに呼び、返り値を集める
    later：あとから付くしずく（時刻・横・縦・半径）　run_off：流れ始める半径（None なら流れない）
    step：時間の刻み（分）。None なら刻まない
    law："radius" は半径が同じ速さで育つ。"square" は半径の2乗が同じ速さで増える（大きいほど半径の伸びが遅い）
    first：同時にふれているとき、どの組から合わせるか。"earliest" は先にふれた組、"largest" はいちばん大きいしずくの組
    place：合わさった場所。"middle" は水の量で重みを付けた真ん中、"larger" は大きい方の場所
    joins：各しずくが、始めのしずく何個分か（None なら全部1）
    run_x："fixed" は真下へまっすぐ流れる。"middle" は飲み込むたびに水の量で重みを付けた真ん中へ横にずれる
    返り値：（見た値の並び, 流れの記録）。流れの記録は1回ごとに
    （時刻, 流れ始めた高さ, 流れ始めの水, 途中で飲み込んだ水, 飲み込んだ数, 落ちるときの半径, 流れる直前の窓の水）"""
    # big：半径が同じ速さで育つ決まりのとき真
    big = law == "radius"
    add_t = later[0] if later is not None else np.empty(0)
    cap = len(x) + 64
    X = np.zeros(cap); Y = np.zeros(cap); S = np.full(cap, -np.inf); C = np.zeros(cap); M = np.full(cap, np.inf)
    N = np.zeros(cap, np.int64); V = np.zeros(cap, np.int64); W = np.zeros(cap, np.int64)   # 相手・自分の版・相手の版
    n0 = len(x)
    X[:n0], Y[:n0], C[:n0] = x, y, (1 if joins is None else joins)
    S[:n0] = np.asarray(r) - grow * start if big else np.asarray(r) ** 2 - grow * start
    top = n0; free = []

    def radius(s, t):
        return s + grow * t if big else np.sqrt(np.maximum(s + grow * t, 0))

    def to_s(rad, t):
        return rad - grow * t if big else rad * rad - grow * t

    def touch(i):
        """i 番目と、ほかの全部がふれる時刻（もうふれていれば今より前の値になる）"""
        dx = X[:top] - X[i]; dy = Y[:top] - Y[i]
        d2 = dx * dx + dy * dy
        if big:
            w = (np.sqrt(d2) - S[:top] - S[i]) / (2 * grow)
        else:
            s = S[:top]; gap = s - S[i]; d = np.sqrt(d2)
            with np.errstate(all="ignore"):
                q = (d2 - gap) / (2 * d)                     # ふれるときの i の半径
                w = np.where(d2 <= np.abs(gap), -1e9, (q * q - S[i]) / grow)
            w[s == -np.inf] = np.inf
        w[i] = np.inf
        return w

    def link(i, w=None, spread=True):
        w = touch(i) if w is None else w
        j = int(w.argmin()); M[i] = w[j]; N[i] = j; W[i] = V[j]
        if spread:
            k = np.flatnonzero(w < M[:top]); M[k] = w[k]; N[k] = i; W[k] = V[i]

    def kill(i):
        S[i] = -np.inf; M[i] = np.inf; V[i] += 1; free.append(i)

    def pack():
        """空いた枠を詰める（速くするためだけで、答えは変わらない）"""
        nonlocal X, Y, S, C, M, N, V, W, top, free
        k = np.flatnonzero(S[:top] > -np.inf); m = len(k); to = np.zeros(len(X), np.int64); to[k] = np.arange(m)
        fresh = W[k] == V[N[k]]; cap = 2 * m + 64
        X, Y, C, S, M, V, W, N = ([np.concatenate([q, np.full(cap - m, z, q.dtype)]) for q, z in
                                   ((X[k], 0), (Y[k], 0), (C[k], 0), (S[k], -np.inf), (M[k], np.inf), (V[k], 0),
                                    (np.where(fresh, W[k], -1), 0), (to[N[k]], 0))])
        top = m; free = []

    for i in range(n0):
        link(i, spread=False)
    out, runs = [], []
    now, ai, ti = start, 0, 0
    times = np.asarray(times, float)
    inf = np.inf

    def on_grid(t):
        return t if step is None or t == inf else np.ceil(t / step - 1e-9) * step

    while True:
        if len(free) > 40 and len(free) > .3 * top:
            pack()
        # いちばん早くふれる組（古い相手を指していれば数え直す）
        while True:
            i = int(M[:top].argmin()); tm = M[i]
            if tm == inf or W[i] == V[N[i]]:
                break
            link(i, spread=False)
        pend = tm <= now
        if pend and first == "largest":
            while True:
                k = np.flatnonzero(M[:top] <= now)
                old = k[W[k] != V[N[k]]]
                if len(old) == 0:
                    break
                for q in old:
                    link(int(q), spread=False)
            if len(k):
                i = int(k[S[k].argmax()])
            else:
                pend = False; tm = M[:top].min()
        te = now if pend else on_grid(tm)
        tr = inf
        if run_off is not None:
            b = int(S[:top].argmax())
            tr = (run_off - S[b]) / grow if big else (run_off ** 2 - S[b]) / grow
            tr = on_grid(max(tr, now))
        ta = on_grid(add_t[ai]) if ai < len(add_t) else inf
        t = min(te, tr, ta)
        while ti < len(times) and times[ti] < t and times[ti] <= minutes:
            k = S[:top] > -np.inf
            out.append(watch(times[ti], X[:top][k], Y[:top][k], radius(S[:top][k], times[ti]), C[:top][k])); ti += 1
        if t > minutes:
            break
        now = max(now, t)
        if te <= t:                                          # 合わさる
            j = int(N[i]); ri, rj = radius(S[i], now), radius(S[j], now)
            vi, vj = ri ** 3, rj ** 3; v = vi + vj
            if place == "middle":
                X[i] = (X[i] * vi + X[j] * vj) / v; Y[i] = (Y[i] * vi + Y[j] * vj) / v
            elif vj > vi:
                X[i], Y[i] = X[j], Y[j]
            C[i] += C[j]; S[i] = to_s(np.cbrt(v), now); V[i] += 1
            kill(j); link(i)
        elif tr <= t:                                        # 流れる
            px, py, own = X[b], Y[b], radius(S[b], now) ** 3
            all_water = float((radius(S[:top][S[:top] > -np.inf], now) ** 3).sum()) * WATER
            y0 = py; v = own; eaten = 0
            kill(b)
            k = np.flatnonzero(S[:top] > -np.inf)
            kx, ky, kr = X[k], Y[k], radius(S[k], now); live = np.ones(len(k), bool)
            while True:
                R = np.cbrt(v); reach = R + kr; h2 = reach ** 2 - (kx - px) ** 2
                h = np.sqrt(np.maximum(h2, 0))
                hit = np.where(live & (h2 > 0) & (ky - h <= py), np.minimum(ky + h, py), -1.0)
                q = int(hit.argmax()) if len(hit) else -1
                if q < 0 or hit[q] < 0:
                    break
                py = hit[q]; w = kr[q] ** 3
                if run_x == "middle":
                    px = (px * v + kx[q] * w) / (v + w)
                v += w; eaten += 1; live[q] = False; kill(int(k[q]))
            runs.append((now, y0, own * WATER, (v - own) * WATER, eaten, float(np.cbrt(v)), all_water))
        else:                                                # 新しいしずくが付く
            ax, ay, ar = later[1][ai], later[2][ai], later[3][ai]; ai += 1
            k = S[:top] > -np.inf
            if ((X[:top][k] - ax) ** 2 + (Y[:top][k] - ay) ** 2 <= (radius(S[:top][k], now) + ar) ** 2).any():
                continue
            if free:
                i = free.pop()
            else:
                if top == len(X):
                    e = len(X)
                    X, Y, C = (np.concatenate([q, np.zeros(e)]) for q in (X, Y, C))
                    S = np.concatenate([S, np.full(e, -np.inf)]); M = np.concatenate([M, np.full(e, np.inf)])
                    N, V, W = (np.concatenate([q, np.zeros(e, np.int64)]) for q in (N, V, W))
                i = top; top += 1
            X[i], Y[i], C[i], S[i] = ax, ay, 1, to_s(ar, now); V[i] += 1
            link(i)
    return out, runs


# ---- 数える ----
def covered(x, y, r, width=WIDTH, height=HEIGHT, strips=64):
    """しずくの円が窓を覆う広さ（平方mm）。窓からはみ出た分は除く"""
    e = np.pi * (np.arange(strips) + 0.5) / strips
    cx = x[:, None] + r[:, None] * np.cos(e); half = r[:, None] * np.sin(e)
    tall = np.minimum(y[:, None] + half, height) - np.maximum(y[:, None] - half, 0)
    inside = (cx >= 0) & (cx <= width)
    return float((np.maximum(tall, 0) * inside * half * np.pi / strips).sum())


def water(r):
    """水の量（立方mm）"""
    return float(WATER * (r ** 3).sum())


def field_check():
    """共通の場の確かめの値を出す（合わさるだけの場は始めの100枚、流れる場は始めの20枚の窓）"""
    got = {}
    x, y, r = first_drops(0)
    got["window1_first3_x"] = [float(v) for v in x[:3]]
    got["window1_first3_y"] = [float(v) for v in y[:3]]
    got["window1_first3_r"] = [float(v) for v in r[:3]]
    see = lambda t, x, y, r, j: (len(r), covered(x, y, r) / 100, water(r), int((j == 1).sum()), int(j[r.argmax()]))
    a = [grow_window(*first_drops(k), MINUTES, see, (0, 10, 20, 40, 80))[0] for k in range(100)]
    got["window1_count_0_10_20_40_80"] = [q[0] for q in a[0]]
    got["window1_never_merged_0_10_20_40_80"] = [q[3] for q in a[0]]
    got["window1_joined_in_largest_0_10_20_40_80"] = [q[4] for q in a[0]]
    m = np.array(a, float).mean(0)
    for i, name in ((0, "count"), (1, "cover_pct"), (2, "water_mm3")):
        got[f"mean100_{name}_0_10_20_40_80"] = [float(v) for v in m[:, i]]
    ups = lambda t, x, y, r, j: (water(r), WATER * float((r[y > HEIGHT / 2] ** 3).sum()))
    first, before, count, late, up = [], [], [], [], []
    for k in range(20):
        o, f = grow_window(*first_drops(k), MINUTES_FLOW, ups, np.arange(1, MINUTES_FLOW + 1),
                           later=later_drops(k, MINUTES_FLOW), run_off=RUN_OFF)
        o = np.array(o)[89:].mean(0)
        first.append(f[0][0]); before.append(f[0][6]); count.append(len(f)); late.append(o[0]); up.append(o[1])
    got["flow_window1_first_minute"] = float(first[0])
    got["flow_windows1_to_5_runs"] = count[:5]
    got["flow20_mean_first_minute"] = float(np.mean(first))
    got["flow20_mean_runs"] = float(np.mean(count))
    got["flow20_mean_water_before_first"] = float(np.mean(before))
    got["flow20_mean_water_90_180"] = float(np.mean(late))
    got["flow20_mean_upper_water_90_180"] = float(np.mean(up))
    return got


def rounded(got, nd=4):
    """確かめの値を四捨五入で小数4桁にする（整数はそのまま）"""
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [f(q) for q in v] if isinstance(v, list) else f(v) for k, v in got.items()}
