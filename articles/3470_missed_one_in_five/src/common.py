"""共通：フォント・保存先・行動の記録の共通の場（場の種3465）"""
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


# ---------------- 共通の場（場の種3465） ----------------
# している・していないが入れかわる架空の行動を、1日10時間分、0.01秒きざみで作り、
# 決まった刻みごとの3つの記録の仕方で出る割合を、時間で計った本当の割合と比べる。
FIELD_SEED = 3465
DAYS = 2000                   # 日の数
DAY = 3_600_000               # 1日＝10時間（単位は0.01秒）
SEC = 100                     # 1秒
LEAD = 360_000                # 記録の始まりより1時間前から動かしておく（始まりの状態をならす）
TAIL = 6_000                  # 記録の終わりより1分あとまで作る（合図の前後を見るため）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数6桁にしたもの（short＝1回平均10秒、long＝1回平均60秒）
    "short_day1_begin3": [2545, 5031, 6115],
    "short_day1_stop3": [3333, 5370, 8743],
    "short_day1_true": 0.234814,
    "short_mean_true": 0.250339,
    "short_sd_true": 0.009026,
    "short_mean_times": 899.824,
    "short_any_15": 0.545287,
    "short_whole_15": 0.05611,
    "short_moment_15": 0.250259,
    "short_any_30": 0.724508,
    "short_whole_30": 0.012546,
    "short_moment_30": 0.250332,
    "short_any_60": 0.898833,
    "short_whole_60": 0.000666,
    "short_moment_60": 0.250233,
    "long_day1_begin3": [7796, 25950, 40923],
    "long_day1_stop3": [7898, 38501, 43062],
    "long_day1_true": 0.229399,
    "long_mean_true": 0.250347,
    "long_sd_true": 0.021595,
    "long_mean_times": 150.0875,
    "long_any_15": 0.310274,
    "long_whole_15": 0.195026,
    "long_moment_15": 0.250299,
    "long_any_30": 0.365461,
    "long_whole_30": 0.15191,
    "long_moment_30": 0.250301,
    "long_any_60": 0.463017,
    "long_whole_60": 0.092261,
    "long_moment_60": 0.250218,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 幅の付け方（日を1つの単位にする） ----
def mean_band(v):
    """日ごとの値の列 v の平均と幅（平均±1.96×標準偏差÷√日数）。0と1の列を渡せば日の割合になる"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def gap_band(a, b, paired=True):
    """平均の差 a−b と幅。同じ日から出した2つの値は paired=True、別々に作った日なら False"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        return mean_band(a - b)
    d = a.mean() - b.mean(); h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(d - h), float(d + h)


def ratio_band(a, b, paired=True):
    """平均どうしの割り算 a÷b と幅"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    s = (a - r * b).std(ddof=1) / np.sqrt(len(a)) if paired else np.sqrt(a.var(ddof=1) / len(a) + r * r * b.var(ddof=1) / len(b))
    h = 1.96 * s / b.mean()
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, paired=True, times=1000, seed=1):
    """日を選び直して fn(列…) の幅を出す（振れの比など。選び直し1,000回、種1）"""
    rng = np.random.default_rng(seed); cols = [np.asarray(c) for c in cols]; out = []
    for _ in range(times):
        i = rng.integers(0, len(cols[0]), len(cols[0]))
        out.append(fn(*[c[i if paired else rng.integers(0, len(c), len(c))] for c in cols]))
    return float(fn(*cols)), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


# ---- 行動を作る ----
def _lengths(rng, shape, rows, days, mean):
    """長さの表［番目×日］（0.01秒）。shape："plain"＝短いほど多くでたらめに決まる長さ、
    ("long", s)＝右に長く散らばる長さ（対数の標準偏差 s）、("even", w)＝平均の±w の間で均しい長さ（w=0 なら全部同じ）"""
    if shape == "plain":
        x = rng.standard_exponential((rows, days))
    elif shape[0] == "long":
        x = np.exp(shape[1] * rng.standard_normal((rows, days)) - shape[1] ** 2 / 2)
    else:
        x = 1 + shape[1] * (2 * rng.random((rows, days)) - 1)
    return np.maximum(np.floor(x * mean * SEC + 0.5), 1).astype(np.int64)


def make_field(seed=FIELD_SEED, days=DAYS, share=0.25, bout=60.0, bout_shape="plain", rest_shape="plain", who=0, day=DAY):
    """行動を days 日分作る。share：している時間の割合（日ごとの列でもよい）、bout：1回の長さの平均（秒）、
    who：何番目の行動・個体か（乱数を分ける）、day：1日の長さ（0.01秒）
    返り値：begin・stop［日×回］（始まりと終わりの時刻。記録の始まりが0）、day"""
    share = np.broadcast_to(np.asarray(share, float), (days,)); rest = bout * (1 - share) / share
    cycle = (bout + rest) * SEC; need = (day + LEAD + TAIL) / cycle.min()
    rows = int(need * 1.15 + 14 * np.sqrt(need) + 30)
    B = _lengths(np.random.default_rng([seed, who, 1]), bout_shape, rows, days, bout)
    R = _lengths(np.random.default_rng([seed, who, 0]), rest_shape, rows, days, rest)
    first = -LEAD - np.floor(np.random.default_rng([seed, who, 2]).random(days) * cycle).astype(np.int64)
    stop = first + np.cumsum(R + B, axis=0); begin = stop - B
    if stop[-1].min() < day + TAIL:
        raise RuntimeError("回の数が足りない")
    k = int((begin < day + TAIL).sum(0).max())
    return {"begin": begin[:k].T.copy(), "stop": stop[:k].T.copy(), "day": day}


def make_clock(seed=FIELD_SEED, days=DAYS, every=60.0, on=15.0, wobble=0.0, carry=True, day=DAY):
    """ほぼ every 秒ごとに on 秒ずつくり返す行動。始まりの時刻は日ごとにでたらめ。
    carry=True：1回ごとの乱れ（標準偏差 wobble 秒）が次の回へ積み重なる。False：もとの時刻のまわりで乱れるだけ"""
    rows = int((day + LEAD + TAIL) / (every * SEC) * 1.1) + 20
    z = np.random.default_rng([seed, 0, 3]).standard_normal((rows, days)) * wobble
    turn = np.arange(1, rows + 1)[:, None] * every + (np.cumsum(z, axis=0) if carry else z)
    first = np.random.default_rng([seed, 0, 2]).random(days) * every
    begin = np.floor((turn + first) * SEC + 0.5).astype(np.int64) - LEAD
    stop = begin + int(on * SEC)
    if stop[-1].min() < day + TAIL or (begin[1:] < stop[:-1]).any():
        raise RuntimeError("くり返しの置き方が合わない")
    return {"begin": begin.T.copy(), "stop": stop.T.copy(), "day": day}


# ---- 記録する ----
def on_before(F, t):
    """始めの1回から時刻 t までに、していた時間の合計［日×時刻］。t は時刻の列か［日×時刻］（0.01秒）"""
    b, s = F["begin"], F["stop"]; days, k = b.shape
    t = np.broadcast_to(np.asarray(t, np.int64), (days, np.shape(t)[-1])); big = np.int64(2) ** 33
    lift = np.arange(days, dtype=np.int64)[:, None] * big
    done = np.concatenate([np.zeros((days, 1), np.int64), np.cumsum(s - b, axis=1)], axis=1)
    i = np.searchsorted((b + lift).ravel(), (t + lift).ravel(), side="right").reshape(t.shape) - np.arange(days)[:, None] * k
    last = np.maximum(i - 1, 0)
    late = np.where(i > 0, np.maximum(np.take_along_axis(s, last, 1) - t, 0), 0)     # まだ終わっていない分を引く
    return np.take_along_axis(done, i, 1) - late


def is_on(F, t):
    """時刻 t の瞬間にしていたか［日×時刻］（始まりの時刻は入れ、終わりの時刻は入れない）"""
    return on_before(F, np.asarray(t, np.int64) + 1) - on_before(F, t) > 0


def truth(F):
    """日ごとの、時間で計った本当の割合"""
    return np.diff(on_before(F, np.array([0, F["day"]])), axis=1)[:, 0] / F["day"]


def marks(F, step, way, chunk=500):
    """刻み step 秒ごとの記録［日×刻み］。way："any"＝間に少しでもしたか、"whole"＝間ずっとしていたか、
    "moment"＝刻みの終わりの合図の瞬間にしていたか。メモリを抑えるため chunk 日ずつ数える（値は変わらない）"""
    n = F["day"] // int(step * SEC); t = np.arange(n + 1, dtype=np.int64) * int(step * SEC); out = []
    for i in range(0, len(F["begin"]), chunk):
        G = {"begin": F["begin"][i:i + chunk], "stop": F["stop"][i:i + chunk]}
        if way == "moment":
            out.append(is_on(G, t[1:])); continue
        d = np.diff(on_before(G, t), axis=1)
        out.append(d > 0 if way == "any" else d == int(step * SEC))
    return np.concatenate(out)


def shown(F, step, way):
    """日ごとの、記録に出る割合"""
    return marks(F, step, way).mean(1)


# ---- 式の値（長さが "plain" のとき） ----
def any_formula(share, bout, step):
    """間に少しでもした刻みの割合：1−（1−割合）×exp(−刻み÷していない間の平均)"""
    return 1 - (1 - share) * np.exp(-step / (bout * (1 - share) / share))


def whole_formula(share, bout, step):
    """間ずっとしていた刻みの割合：割合×exp(−刻み÷1回の長さの平均)"""
    return share * np.exp(-step / bout)


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    got = {}
    for name, bout in (("short", 10.0), ("long", 60.0)):
        F = make_field(bout=bout); b, s = F["begin"][0], F["stop"][0]; k = int(np.argmax(b >= 0))
        got[name + "_day1_begin3"] = [int(v) for v in b[k:k + 3]]
        got[name + "_day1_stop3"] = [int(v) for v in s[k:k + 3]]
        T = truth(F); inside = (F["begin"] >= 0) & (F["begin"] < DAY)
        got[name + "_day1_true"] = float(T[0]); got[name + "_mean_true"] = float(T.mean()); got[name + "_sd_true"] = float(T.std(ddof=1))
        got[name + "_mean_times"] = float(inside.sum(1).mean())
        for step in (15, 30, 60):
            for way in ("any", "whole", "moment"):
                got["%s_%s_%d" % (name, way, step)] = float(shown(F, step, way).mean())
    return got


def rounded(got, nd=6):
    return {k: v if isinstance(v, (list, int)) else round_half_up(v, nd) for k, v in got.items()}


if __name__ == "__main__":
    g = field_check(); r = rounded(g)
    for k in g:
        print(k, r[k], repr(g[k]))
    print("all_equal", r == FIELD_EXPECTED)
