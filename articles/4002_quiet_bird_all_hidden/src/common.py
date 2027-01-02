"""共通：フォント・保存先・鳥の声の聞き分けの共通の場（場の種3993）"""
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


# ---------------- 共通の場（場の種3993） ----------------
# 架空の林に鳥がいて、聞く人は1か所に立つ。1羽は平均20秒に1回（歌の始まりから次の始まりまで）、長さ2秒の歌を歌う。
# 間：歌い終わってから次の始まりまでを、でたらめな長さ（平均18秒）にする。自分の歌どうしは重ならない。
# まとまって歌う場：歌う時間（平均5分）と休む時間（平均5分）が、でたらめな長さで入れかわる。歌う時間に始まった歌だけを残す。
# 重なる：ほかの鳥の歌と、始まりの差が歌の長さより短い。少しでも重なれば、どちらも「だれの声か分からない」と数える。
# 時刻は連続の値で、刻まない。聞き始める前に始まった歌と、聞き終えたあとに始まる歌も作り、端の重なりを落とさない。
FIELD_SEED = 3993
FIELD_RUNS = 200               # 朝の数
BIRDS = 10                     # 羽数
GAP = 20.0                     # 歌の始まりの間の平均（秒）
SONG = 2.0                     # 歌の長さ（秒）
BOUT = (300.0, 300.0)          # まとまって歌う場の、歌う時間と休む時間の平均（秒）
HEAR = 100.0                   # 聞こえる広さの半径（m）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    'first3_start': [3.2771, 4.3708, 6.0216],
    'first3_bird': [8, 0, 9],
    'songs_morning1': 1804,
    'songs_mean': 1798.905,
    'clear_10min_morning1': 43,
    'clear_pct_10min': 14.1633,
    'clear_pct_formula': 14.2524,
    'most_5min_morning1': 5,
    'most_5min_mean': 4.725,
    'most_20min_morning1': 6,
    'most_20min_mean': 5.415,
    'most_60min_morning1': 6,
    'most_60min_mean': 5.89,
    'first3_dist': [83.8571, 41.7639, 97.6136],
    'first3_angle': [19.4201, 161.3921, 58.1299],
    'dist_mean': 66.0479,
    'bout_songs_mean': 903.67,
    'bout_songs_morning1': 895,
    'bout_most_60min_mean': 4.455,
}


def round_half_up(x, nd=4):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def songs(rng, birds, T, gap=GAP, song=SONG, bout=None, jitter=None, fixed=False):
    """birds 羽の歌の始まりの時刻（秒）。返り値は (始まり, 何羽目か)。鳥ごとに時刻の順。
    範囲は −song より後、T＋song より前。聞く時間は0〜T 秒で、その外は重なりを見るためだけに使う。
    乱数の順：始めに歌っている途中かの u・途中ならどこまで歌ったかの v・間の長さ（鳥×本数）。
    bout=(歌う時間の平均, 休む時間の平均) なら、続けて 始めが歌う時間かの u・入れかわるまでの長さ（鳥×回数）。
    fixed=True なら歌う時間と休む時間はいつも同じ長さで、始まりの位置だけがでたらめ。
    jitter を入れると、間隔は gap×(1＋jitter×山の形のばらつき) で、歌の長さより短くしない。"""
    span = T + 2 * song
    m = int(span / gap + 9 * np.sqrt(span / gap) + 14)
    if jitter is None:
        u, v = rng.random(birds), rng.random(birds)
        on = u < song / gap                                   # 聞き始めたとき歌っている途中
        e = rng.exponential(gap - song, (birds, m))
        first = np.where(on, song * (1 - v), 0.0) + e[:, 0]
        t = np.empty((birds, m + 1))
        t[:, 0] = np.where(on, -song * v, -np.inf)
        t[:, 1] = first
        t[:, 2:] = first[:, None] + np.cumsum(e[:, 1:] + song, axis=1)
    else:
        g = np.maximum(gap * (1 + jitter * rng.standard_normal((birds, m + 12))), song)
        t = np.cumsum(g, axis=1) - gap * (11 + rng.random(birds))[:, None]
    if t[:, -1].min() < T + song:
        raise RuntimeError("乱数が足りない")
    keep = (t > -song) & (t < T + song)
    if bout is not None:
        keep &= singing(rng, t, T, song, bout, fixed)
    who, _ = np.nonzero(keep)
    return t[keep], who


def singing(rng, t, T, song, bout, fixed=False):
    """時刻 t（鳥×本数）が、その鳥の歌う時間に入っているか"""
    a, b = bout
    birds = len(t)
    if fixed:
        return (t + song + rng.random(birds)[:, None] * (a + b)) % (a + b) < a
    on = rng.random(birds) < a / (a + b)
    span = T + 2 * song
    k = int(span / min(a, b) + 9 * np.sqrt(span / min(a, b)) + 14)
    odd = (np.arange(k) % 2)[None, :]
    mean = np.where(on[:, None] ^ (odd == 1), a, b)           # 1つ目は始めの状態の残り、あとは交互
    end = np.cumsum(rng.exponential(1.0, (birds, k)) * mean, axis=1) - song
    if end[:, -1].min() < T + song:
        raise RuntimeError("乱数が足りない")
    turns = np.zeros(t.shape, dtype=np.int64)
    for j in range(k):
        if end[:, j].min() > T + song:
            break
        turns += t >= end[:, j][:, None]
    return on[:, None] ^ (turns % 2 == 1)


def mornings(rng, runs, n, T, **kw):
    """runs 回の朝に n 羽ずつ。返り値は、朝・始まりの順に並べた (朝, 鳥0〜n−1, 始まり)"""
    t, who = songs(rng, runs * n, T, **kw)
    day = who // n
    o = np.lexsort((t, day))
    return day[o], (who % n)[o], t[o]


def line_up(day, t, T, song=SONG):
    """朝ごとに離して1本の時刻に並べる（重なりを一度に数えるため）"""
    return day * (T + 100 * song + 1000.0) + t


def together(day, t, T, song=SONG):
    """それぞれの歌が始まった瞬間に、自分も入れて同時に聞こえている歌の数"""
    x = line_up(day, t, T, song)
    return np.arange(1, len(x) + 1) - np.searchsorted(x, x - song, side="right")


def most_together(day, t, T, runs, until, song=SONG):
    """朝ごとの、0〜until 秒に同時に聞こえた歌の最多の数"""
    c = together(day, t, T, song)
    out = np.zeros(runs, dtype=np.int64)
    k = (t >= 0) & (t < until)
    np.maximum.at(out, day[k], c[k])
    at0 = np.bincount(day[t < 0], minlength=runs)             # 聞き始めに、もう歌っている数
    return np.maximum(out, at0)


def clear(day, t, T, song=SONG):
    """ほかの鳥の歌と少しも重ならない歌か（鳥1羽の歌どうしは重ならないので、前後の歌との差だけで決まる）"""
    x = line_up(day, t, T, song)
    d = np.diff(x) >= song
    return np.r_[True, d] & np.r_[d, True]


def alone_formula(n, gap=GAP, song=SONG):
    """でたらめな間の場で、1つの歌がほかの n−1 羽と重ならない割合（式）"""
    return ((1 - song / gap) * np.exp(-song / (gap - song))) ** (n - 1)


def places(rng, runs, n, radius=HEAR):
    """聞く人のまわりの円の中の、どこも同じ割合の居場所。返り値は (距離 m, 向き 度)"""
    r = radius * np.sqrt(rng.random((runs, n)))
    a = 360.0 * rng.random((runs, n))
    return r, a


def loudness(dist, rng=None, spread=0.0, near=3.0):
    """聞こえる大きさ（デシベル、50m で0）。距離が2倍で約6下がる。near より近い鳥は near の大きさにする"""
    v = -20 * np.log10(np.maximum(dist, near) / 50.0)
    return v + spread * rng.standard_normal(np.shape(dist)) if spread > 0 else v


def link(points, line):
    """points（回×点×2）のうち、間が line 以下の点を順につなぐ。返り値は、点ごとのまとまりの番号（回×点）"""
    d = ((points[:, :, None, :] - points[:, None, :, :]) ** 2).sum(3) <= line * line
    n = points.shape[1]
    lab = np.tile(np.arange(n), (len(points), 1))
    while True:
        new = np.where(d, lab[:, None, :], n).min(2)
        if (new == lab).all():
            return lab
        lab = new


def groups(lab):
    """回ごとのまとまりの数"""
    return (lab == np.arange(lab.shape[1])).sum(1)


def make_field():
    """共通の場：10羽・60分・200朝。引く順は、歌（ばらばら）→ 距離 → 向き → 歌（まとまって歌う）"""
    rng = np.random.default_rng(FIELD_SEED)
    a = mornings(rng, FIELD_RUNS, BIRDS, 3600.0)
    r, ang = places(rng, FIELD_RUNS, BIRDS)
    b = mornings(rng, FIELD_RUNS, BIRDS, 3600.0, bout=BOUT)
    return a, r, ang, b


def field_check():
    """共通の場の確かめの値"""
    (d, w, t), r, ang, (d2, w2, t2) = make_field()
    T = 3600.0
    in_t = (t >= 0) & (t < T)
    c = clear(d, t, T)
    ten = (t >= 0) & (t < 600)
    k = np.flatnonzero((d == 0) & in_t)[:3]
    got = {"first3_start": [float(x) for x in t[k]], "first3_bird": [int(x) for x in w[k]],
           "songs_morning1": int((in_t & (d == 0)).sum()),
           "songs_mean": float(in_t.sum() / FIELD_RUNS),
           "clear_10min_morning1": int((c & ten & (d == 0)).sum()),
           "clear_pct_10min": float(100 * (c & ten).sum() / ten.sum()),
           "clear_pct_formula": float(100 * alone_formula(BIRDS))}
    for m in (5, 20, 60):
        x = most_together(d, t, T, FIELD_RUNS, m * 60)
        got[f"most_{m}min_morning1"] = int(x[0]); got[f"most_{m}min_mean"] = float(x.mean())
    got.update(first3_dist=[float(x) for x in r[0, :3]], first3_angle=[float(x) for x in ang[0, :3]],
               dist_mean=float(r.mean()))
    in2 = (t2 >= 0) & (t2 < T)
    got["bout_songs_mean"] = float(in2.sum() / FIELD_RUNS)
    got["bout_songs_morning1"] = int((in2 & (d2 == 0)).sum())
    got["bout_most_60min_mean"] = float(most_together(d2, t2, T, FIELD_RUNS, 3600).mean())
    return got


def rounded(got, nd=4):
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in got.items()}
