"""共通：フォント・保存先・雲の量の見方の共通の場（場の種3753）"""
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


# ---------------- 共通の場（場の種3753） ----------------
# 架空の平らな土地の真ん中に、見る人が1人立つ（目の高さは0）。長さの単位は km。
# 雲は、底の高さと厚みのそろった円柱。上から見ると円で、中心はでたらめな所に置き、重なってもよい。
# 真上から見た割合：30km四方の空の地図で、雲におおわれた広さの割合。
# 見上げた割合：地平線から10度より上の空を同じ広さの1,200の点に分け、点への視線が雲に当たる割合。
# 雲は一覧（day・x・y・r）で持ち、day は何番目の空かを表す。
FIELD_SEED = 3753
RUNS = 4000                    # 空の数（1つの空＝1日の1回の見上げ）
COVER = 0.30                   # 真上から見た雲の割合の見込み
RMIN, RMAX = 0.3, 1.2          # 雲の半径（この間のどの値も同じ出やすさ）
BASE, THICK = 1.0, 1.0         # 雲の底の高さ、雲の厚み
LOW = 10.0                     # 見る空の下の端（度）
BANDS, TURNS = 20, 60          # 見る点：高さの帯の数、向きの数（20×60＝1,200）
MAP_HALF = 15.0                # 空の地図の半分の幅（30km四方）
MAP_STEP = 0.25                # 地図を調べる線と点の間隔
WIND = 18.0                    # 雲の動く速さ（1時間に進む km）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "sky1_clouds": 195, "all_clouds": 756153,
    "sky1_first3_x_km": [1.3254, 15.7261, -3.706],
    "sky1_first3_y_km": [5.094, -15.3793, -7.9146],
    "sky1_first3_r_km": [0.429, 0.9167, 0.6802],
    "sky1_to_5_seen_points": [907, 681, 782, 811, 637],
    "sky1_to_5_map_pct": [31.7222, 28.0208, 31.6528, 29.7431, 30.5556],
    "all_seen_points": 2605510,
    "mean_seen_pct": 54.2815, "sd_seen": 14.29,
    "mean_map_pct": 29.9992, "sd_map": 2.354,
    "formula_seen_pct": 54.0449,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """空ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """空ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の空を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


def sd_band(v):
    """振れ（標準偏差）と、その幅"""
    v = np.asarray(v, float); s = v.std(ddof=1); u = (v - v.mean()) ** 2 / s ** 2
    h = 1.96 * 0.5 * u.std(ddof=1) / np.sqrt(len(v))
    return float(s), float(s * np.exp(-h)), float(s * np.exp(h))


def sd_ratio_band(a, b, paired=True):
    """振れの比（a の標準偏差÷b の標準偏差）と幅。paired は同じ番号の空を組にするとき"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    u, w = (a - a.mean()) ** 2 / sa ** 2, (b - b.mean()) ** 2 / sb ** 2
    v = (u - w).var(ddof=1) / len(a) if paired else u.var(ddof=1) / len(a) + w.var(ddof=1) / len(b)
    h = 1.96 * 0.5 * np.sqrt(v); r = sa / sb
    return float(r), float(r * np.exp(-h)), float(r * np.exp(h))


# ---- 雲を置く ----
def mean_r(rmin=RMIN, rmax=RMAX):
    """半径の平均と、半径の2乗の平均"""
    if rmax == rmin:
        return rmin, rmin ** 2
    return (rmin + rmax) / 2, (rmax ** 3 - rmin ** 3) / 3 / (rmax - rmin)


def density(cover=COVER, rmin=RMIN, rmax=RMAX):
    """1平方km あたりの雲の数。でたらめに重ねて置くとき、真上から見た割合の見込みが cover になる"""
    return -np.log1p(-np.asarray(cover, float)) / (np.pi * mean_r(rmin, rmax)[1])


def draw_clouds(rng, runs=RUNS, cover=COVER, half_x=MAP_HALF + RMAX, half_y=None, rmin=RMIN, rmax=RMAX):
    """空ごとの雲の数 → 全部の雲の x → y → 半径 の順に引く。cover は1つの値か、空ごとの値の並び。
    中心は、地図の端より広い所まで置く（端の外の雲も地図にかかるため）"""
    half_y = half_x if half_y is None else half_y
    lam = np.broadcast_to(density(cover, rmin, rmax) * 4 * half_x * half_y, (runs,))
    n = rng.poisson(lam); m = int(n.sum())
    return {"day": np.repeat(np.arange(runs), n), "x": rng.uniform(-half_x, half_x, m),
            "y": rng.uniform(-half_y, half_y, m), "r": rng.uniform(rmin, rmax, m)}


def field_clouds(seed=FIELD_SEED, runs=RUNS):
    """共通の場の雲"""
    return draw_clouds(np.random.default_rng(seed), runs)


# ---- 見上げる ----
def sky_points(low=LOW, high=90.0, bands=BANDS, turns=TURNS, turn_from=0.0, turn_to=360.0):
    """見る点。高さの sin を等分した帯の真ん中と、向きを等分した真ん中（どの点も同じ広さの空を受け持つ）。
    返り値は（高さの tan の並び、向きの並び（ラジアン））"""
    a, b = np.sin(np.radians([low, high]))
    s = a + (np.arange(bands) + 0.5) / bands * (b - a)
    t = np.radians(turn_from + (np.arange(turns) + 0.5) / turns * (turn_to - turn_from))
    return s / np.sqrt(1 - s * s), t


def look_up(clouds, runs=RUNS, points=None, base=BASE, thick=THICK, shape="cylinder", shift=0.0):
    """[空, 高さの帯, 向き] の並び。True は視線が雲に当たる点。thick は1つの値か、雲ごとの値。
    shape="egg" は、同じ底と厚みで上下左右のまるい雲。shift は、雲が x の向きに進んだ長さ"""
    tan, turn = sky_points() if points is None else points
    out = np.zeros((runs, len(tan), len(turn)), bool); flat = out.reshape(-1)
    co, si = np.cos(turn), np.sin(turn)
    day, x, y, r = clouds["day"], clouds["x"] + shift, clouds["y"], clouds["r"]
    tk = np.broadcast_to(np.asarray(thick, float), r.shape)
    for s in range(0, len(r), 20000):
        e = slice(s, s + 20000)
        off = np.abs(y[e, None] * co - x[e, None] * si)
        i, k = np.nonzero(off <= r[e, None])
        a = x[e][i] * co[k] + y[e][i] * si[k]
        c = np.sqrt(r[e][i] ** 2 - off[i, k] ** 2)
        keep = a + c > 0; i, k, a, c = i[keep], k[keep], a[keep], c[keep]
        d, t, rr = day[e][i], tk[e][i], r[e][i]
        for j, g in enumerate(tan):
            if shape == "egg":
                hit = np.abs(a * g - base - t / 2) <= np.sqrt((c * g) ** 2 + (t / 2 * c / rr) ** 2)
            else:
                hit = ((a + c) * g >= base) & ((a - c) * g <= base + t)
            flat[(d[hit] * len(tan) + j) * len(turn) + k[hit]] = True
    return out


def seen_pct(sky):
    """空ごとの、見上げた割合（%）"""
    return sky.mean(axis=(1, 2)) * 100


def map_pct(clouds, runs=RUNS, half=MAP_HALF, step=MAP_STEP):
    """空ごとの、真上から見た割合（%）。地図の点は step おきのマスの真ん中"""
    n = int(round(2 * half / step)); grid = -half + (np.arange(n) + 0.5) * step
    out = np.empty(runs); edge = np.searchsorted(clouds["day"], np.arange(0, runs + 200, 200))
    for q in range(0, runs, 200):
        e = slice(edge[q // 200], edge[q // 200 + 1]); m = min(200, runs - q)
        x, y, r, d = (clouds[key][e] for key in ("x", "y", "r", "day"))
        off = np.abs(y[:, None] - grid); i, k = np.nonzero(off <= r[:, None])
        c = np.sqrt(r[i] ** 2 - off[i, k] ** 2)
        lo = np.clip(np.ceil((x[i] - c + half) / step - 0.5), 0, n).astype(int)
        hi = np.clip(np.floor((x[i] + c + half) / step - 0.5) + 1, 0, n).astype(int)
        ok = hi > lo; row = ((d[i] - q) * n + k)[ok] * (n + 1)
        diff = np.bincount(row + lo[ok], minlength=m * n * (n + 1)) - np.bincount(row + hi[ok], minlength=m * n * (n + 1))
        out[q:q + m] = (np.cumsum(diff.reshape(m, n, n + 1), axis=2)[:, :, :n] > 0).mean(axis=(1, 2)) * 100
    return out


def formula_pct(height, cover=COVER, thick=THICK, rmin=RMIN, rmax=RMAX):
    """式：高さ height 度の視線が、でたらめに重ねて置いた円柱の雲に当たる割合（%）"""
    m1, m2 = mean_r(rmin, rmax)
    return 100 * (1 - (1 - cover) ** (1 + 2 * m1 * thick / np.tan(np.radians(height)) / (np.pi * m2)))


def formula_sky(low=LOW, high=90.0, **kw):
    """式：low 度から high 度までの空を同じ広さで均した、見上げた割合（%）"""
    a, b = np.sin(np.radians([low, high])); s = a + (np.arange(20000) + 0.5) / 20000 * (b - a)
    return float(np.mean(formula_pct(np.degrees(np.arcsin(s)), **kw)))


# ---- 日がかげる ----
def merge_spells(day, lo, hi):
    """空ごとの [始まり, 終わり] の区切りを、重なるものは1つにまとめる。返り値は（空の番号、始まり、終わり）"""
    big = 2 * (hi.max() - lo.min()) + 1
    o = np.argsort(day * big + lo, kind="stable"); day, lo = day[o], lo[o]
    end = np.maximum.accumulate(day * big + hi[o])
    new = np.append(True, day[1:] * big + lo[1:] > end[:-1]); last = np.append(new[1:], True)
    return day[new], lo[new], end[last] - day[new] * big


def shade_part(mid, off, r, length, wind, thick=THICK, shape="cylinder"):
    """1つの雲が日をかげらせる区切り（km）。mid は流れる向きの真ん中、off は流れる向きと直角の外れ。
    length は太陽への視線が雲の底から上までに横へ進む長さ。返り値は（当たるか、半分の長さ）"""
    if shape == "egg":
        k = np.sqrt(1 + (length / (2 * r)) ** 2)
        off = np.abs(off) / (k if wind == "cross" else 1.0); hit = off <= r
        return hit, np.sqrt(np.maximum(r ** 2 - off ** 2, 0)) * (1.0 if wind == "cross" else k)
    if wind == "cross":
        off = np.maximum(np.abs(off) - length / 2, 0)
    hit = np.abs(off) <= r
    return hit, np.sqrt(np.maximum(r ** 2 - off ** 2, 0)) + (0 if wind == "cross" else length / 2)


def shade_spells(rng, runs, sun, wind, cover=COVER, scale=1.0, thick=THICK, shape="cylinder", hours=1.0, tail=5.0):
    """太陽の高さ sun 度のとき、流れる雲で日がかげる区切りを、時間を刻まずに求める。
    wind="cross" は太陽の向きと直角に流れる雲、"along" は太陽へ向かって流れる雲。scale は雲の半径の倍率。
    乱数は、空ごとの雲の数 → 真ん中 → 外れ → 半径 の順に引く。
    重なるかげりは1つにまとめ、（空の番号、始まりの分、終わりの分）を返す。
    1時間ごとに数えるときは、始まりが0〜hours の中のかげりを使い、終わりまで追う（tail 時間あとまで雲を置く）"""
    rmin, rmax = RMIN * scale, RMAX * scale
    length = thick / np.tan(np.radians(sun)); road = (hours + tail) * WIND
    side = rmax + (length / 2 if wind == "cross" else 0); pad = rmax + (0 if wind == "cross" else length / 2)
    n = rng.poisson(density(cover, rmin, rmax) * 2 * side * (road + 2 * pad), runs); m = int(n.sum())
    day = np.repeat(np.arange(runs), n)
    mid, off, r = rng.uniform(-pad, road + pad, m), rng.uniform(-side, side, m), rng.uniform(rmin, rmax, m)
    hit, w = shade_part(mid, off, r, length, wind, thick, shape)
    d, lo, hi = merge_spells(day[hit], (mid - w)[hit], (mid + w)[hit])
    return d, lo / WIND * 60, hi / WIND * 60


# ---- 確かめの値 ----
def field_check():
    c = field_clouds(); sky = look_up(c); seen, true = seen_pct(sky), map_pct(c)
    n = np.bincount(c["day"], minlength=RUNS); one = c["day"] == 0
    return {"sky1_clouds": int(n[0]), "all_clouds": int(n.sum()),
            "sky1_first3_x_km": [float(v) for v in c["x"][one][:3]], "sky1_first3_y_km": [float(v) for v in c["y"][one][:3]],
            "sky1_first3_r_km": [float(v) for v in c["r"][one][:3]],
            "sky1_to_5_seen_points": [int(v) for v in sky[:5].sum(axis=(1, 2))],
            "sky1_to_5_map_pct": [float(v) for v in true[:5]],
            "all_seen_points": int(sky.sum()), "mean_seen_pct": float(seen.mean()), "sd_seen": float(seen.std(ddof=1)),
            "mean_map_pct": float(true.mean()), "sd_map": float(true.std(ddof=1)),
            "formula_seen_pct": formula_sky()}


def rounded(d, nd=4):
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}
