"""共通：フォント・保存先・機械の受け持ちの共通の場（場の種3309）"""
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


# ---------------- 共通の場（場の種3309） ----------------
# 架空の機械を、1人が受け持つ。機械は平均60分動いて止まり、止まった順に1台ずつ直す（平均6分）。
# 動く時間も直す時間も、右に長いばらつき（指数分布）。直し終わるとすぐ動き出す。時刻は分で、刻みは置かない。
FIELD_SEED = 3309
RUNS = 400                               # くり返し
DAY = 480                                # 1日（分）
WARM = 480                               # 数えない始めの1日（始めは全部の機械が動いている）
DAYS = 42                                # 数える日数。日をまたいで続きから始まる
END = WARM + DAY * DAYS                  # 20,640分。数えるのは 480〜20,640分の20,160分
RUN, FIX = 60.0, 6.0                     # 動く時間・直す時間の平均（分）
COUNTS = (1, 2, 5, 8, 10, 15)            # 受け持つ台の数（主は10台）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "m1_first5_run": [89.4672, 22.3591, 12.8744, 140.7711, 18.4454],
    "m1_first5_fix": [1.2034, 0.5943, 0.1949, 11.6996, 14.669],
    "mean_run": 59.9579,
    "mean_fix": 6.0098,
    "n1_stops": 122004,
    "n1_up_pct": 90.8835,
    "n1_busy_pct": 9.1165,
    "n1_wait": 0.0,
    "n2_stops": 242432,
    "n2_up_pct": 90.1375,
    "n2_busy_pct": 18.0641,
    "n2_wait": 0.5524,
    "n5_stops": 586086,
    "n5_up_pct": 87.1472,
    "n5_busy_pct": 43.7012,
    "n5_wait": 2.8299,
    "n8_stops": 889209,
    "n8_up_pct": 82.6597,
    "n8_busy_pct": 66.2586,
    "n8_wait": 6.5723,
    "n10_first5_who": [7, 8, 5, 9, 8],
    "n10_first5_stop": [3.1547, 5.2604, 7.4916, 28.6984, 40.4794],
    "n10_first5_wait": [0.0, 2.7624, 6.0471, 0.0, 0.0],
    "n10_stops": 1055392,
    "n10_up_pct": 78.4617,
    "n10_busy_pct": 78.6161,
    "n10_wait": 10.4504,
    "n15_stops": 1293685,
    "n15_up_pct": 64.1002,
    "n15_busy_pct": 96.389,
    "n15_wait": 27.555,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と幅（平均±1.96×標準偏差÷√回数）。差は、回ごとに対にした差を渡す"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols の平均から fn で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 時間の形（0〜1の値 u を、平均 m の時間に直す） ----
def long_tail(u, m):
    """右に長い形（指数分布）。主な置き方"""
    return -m * np.log1p(-u)


def always(u, m):
    """いつも同じ時間"""
    return np.full(u.shape, float(m))


def two_kinds(u, m):
    """8割が平均の3分の1、2割が平均の3分の11（平均6分なら2分と22分）"""
    return np.where(u < 0.8, m / 3, m * 11 / 3)


def even_half(u, m):
    """平均の0.5〜1.5倍のどこも同じ出やすさ"""
    return m * (0.5 + u)


# ---- 場を作る ----
def make_field(n, run=RUN, fix=FIX, seed=FIELD_SEED, runs=RUNS, run_shape=long_tail, fix_shape=long_tail):
    """機械ごとの動く時間 T と直す時間 R［機械］［何回目×回］。run・fix は1つの値か、機械ごとの値の並び。
    機械 i の k 回目には、置き方を変えても同じ乱数を使う"""
    run = np.broadcast_to(np.asarray(run, float), (n,)); fix = np.broadcast_to(np.asarray(fix, float), (n,)); T, R = [], []
    for i in range(n):
        k = int(END / (run[i] + fix[i]) * 1.25 + 60)      # 足りる回数（足りなければ watch が止まる）
        T.append(run_shape(np.random.default_rng([seed, 0, i]).random((k, runs)), run[i]))
        R.append(fix_shape(np.random.default_rng([seed, 1, i]).random((k, runs)), fix[i]))
    return T, R


# ---- 時刻を追う ----
def watch(T, R, walk=0.0, rule="order", rank=None, away=0.0, away_at=240.0, end=END):
    """1人で受け持つ。機械は輪に並び、隣まで walk 分（近い回りで歩き、直した台の前で次を待つ）。
    rule：order＝止まった順、near＝近い台から（同じ近さなら先に止まった台）、rank＝rank の小さい台から（同じなら止まった順）。
    away＞0 なら、毎日 away_at 分に離れ、away 分して戻る（直しかけは終えてから離れる）。
    返す値：直し1回ごとの［何番目×回］の表。who 機械、stop 止まった時刻、go 直しに向かう時刻、begin 直し始め、back 動き出し"""
    n, runs = len(T), T[0].shape[1]; r = np.arange(runs)
    kmax = max(len(x) for x in T); TT = np.full((n, kmax, runs), np.nan); RR = np.full((n, kmax, runs), np.nan)
    for i in range(n):
        TT[i, :len(T[i])] = T[i]; RR[i, :len(R[i])] = R[i]
    S = TT[:, 0].T.copy(); k = np.zeros((runs, n), np.int64); free = np.zeros(runs); pos = np.zeros(runs, np.int64)
    leave = np.full(runs, away_at if away > 0 else np.inf); place = np.arange(n); out = []
    while True:
        t = np.maximum(free, S.min(1))
        while (t >= leave).any():
            g = t >= leave; free = np.where(g, np.maximum(free, leave) + away, free)
            leave = np.where(g, leave + DAY, leave); t = np.maximum(free, S.min(1))
        if (S.min(1) >= end).all():
            break
        if rule == "order":
            i = S.argmin(1)
        else:
            d = np.abs(place - pos[:, None]); d = np.minimum(d, n - d) if rule == "near" else np.broadcast_to(rank, (runs, n))
            i = np.where(S <= t[:, None], d * 1e7 + S, np.inf).argmin(1)
        d = np.abs(i - pos); b = t + walk * np.minimum(d, n - d); s = S[r, i]; kk = k[r, i]
        e = b + RR[i, kk, r]; S[r, i] = e + TT[i, kk + 1, r]; k[r, i] = kk + 1; free = e; pos = i
        assert not np.isnan(S[r, i]).any(), "動く時間の乱数が足りない"
        out.append((i, s, t, b, e))
    return {key: np.stack([o[j] for o in out]) for j, key in enumerate(("who", "stop", "go", "begin", "back"))} | {"n": n}


# ---- 数える ----
def inside(a, b, lo=WARM, hi=END):
    """a〜b の時間のうち lo〜hi に入る分"""
    return np.maximum(np.minimum(b, hi) - np.maximum(a, lo), 0)


def running_pct(W, who=None):
    """機械の動く割合（%、回ごと）。who を渡すと、その機械だけ"""
    m = np.ones(W["who"].shape, bool) if who is None else np.isin(W["who"], who); n = W["n"] if who is None else len(who)
    return 100 - 100 * (inside(W["stop"], W["back"]) * m).sum(0) / (n * (END - WARM))


def busy_pct(W):
    """手の埋まり（直す時間と歩く時間の割合、%、回ごと）"""
    return 100 * inside(W["go"], W["back"]).sum(0) / (END - WARM)


def waits(W, who=None):
    """直し待ち（止まってから直し始めるまで。待たない回も0分として入れる）の合計と、止まった回数（回ごと）"""
    m = (W["stop"] >= WARM) & (W["stop"] < END)
    if who is not None:
        m = m & np.isin(W["who"], who)
    return ((W["begin"] - W["stop"]) * m).sum(0), m.sum(0)


def daily_pct(W):
    """1日480分ごとの、動く割合（%）［日×回］"""
    return np.stack([100 - 100 * inside(W["stop"], W["back"], a, a + DAY).sum(0) / (W["n"] * DAY)
                     for a in range(WARM, END, DAY)])


# ---- 式（動く時間が右に長い形で、歩く時間がなく、止まった順に1人が直すとき） ----
def by_formula(n, run=RUN, fix=FIX, shape="long_tail"):
    """同じ機械 n 台の、動く割合 up・手の埋まり busy（%）・直し待ちの平均 wait（分）。直す時間の形は3通り"""
    from math import comb
    lam = 1 / run
    f = {"long_tail": lambda s: 1 / (1 + s * fix), "always": lambda s: np.exp(-s * fix),
         "two_kinds": lambda s: .8 * np.exp(-s * fix / 3) + .2 * np.exp(-s * fix * 11 / 3)}[shape]
    p, m = 1.0, 1.0                      # m＝手が空くまでに続けて直す回数の平均
    for j in range(1, n):
        p *= (1 - f(j * lam)) / f(j * lam); m += comb(n - 1, j) * p
    rate = m / (m * fix + run / n)       # 1分あたりの直す回数
    up = rate * run / n
    return {"up": float(100 * up), "busy": float(100 * rate * fix), "wait": float(n / rate - run - fix)}


def by_formula_mixed(run, fix=FIX):
    """動く時間の平均が違う機械がまざるときの、機械ごとの動く割合（%）。直す時間はどれも右に長い形で同じ平均"""
    from math import factorial
    r = fix / np.asarray(run, float)

    def total(x):
        e = np.zeros(len(x) + 1); e[0] = 1
        for v in x:
            e[1:] = e[1:] + v * e[:-1]
        return sum(factorial(j) * e[j] for j in range(len(e)))
    return np.array([100 * total(np.delete(r, i)) / total(r) for i in range(len(r))])


def field_check():
    """共通の場の確かめの値（丸める前）"""
    T, R = make_field(max(COUNTS)); g = {
        "m1_first5_run": T[0][:5, 0].tolist(), "m1_first5_fix": R[0][:5, 0].tolist(),
        "mean_run": float(np.mean([x[:300].mean() for x in T])), "mean_fix": float(np.mean([x[:300].mean() for x in R]))}
    for n in COUNTS:
        W = watch(T[:n], R[:n]); s, c = waits(W); t = "n%d_" % n
        if n == 10:
            g["n10_first5_who"] = [int(x) + 1 for x in W["who"][:5, 0]]
            g["n10_first5_stop"] = W["stop"][:5, 0].tolist(); g["n10_first5_wait"] = (W["begin"] - W["stop"])[:5, 0].tolist()
        g[t + "stops"] = int(c.sum()); g[t + "up_pct"] = float(running_pct(W).mean())
        g[t + "busy_pct"] = float(busy_pct(W).mean()); g[t + "wait"] = float(s.sum() / c.sum())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
