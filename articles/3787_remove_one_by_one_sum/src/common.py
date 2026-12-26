"""共通：フォント・保存先・植木の日当たりの共通の場（場の種3777）"""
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
PURPLE, BROWN, GOLD = "#7b5ea7", "#8a5a3b", "#c99a1c"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3777） ----------------
# 東西8m・南北6mの架空の庭。x は東へ、y は北へ測り、庭の南西の角を (0, 0) とする。
# 南の端 (y=0) に高さ1.8mの塀（厚みなし、x=0〜8）。東西南北のうち3つの側に、家が1つずつ建つ（箱の形）。
# 置き場所は50cmおきの192か所で、地面から30cmの高さ。太陽が3度より上にある時間を5分ずつに区切り、
# 区切りの真ん中の時刻に、置き場所から太陽へ引いた線が塀や家に当たらなければ、その5分は日なたと数える。
FIELD_SEED = 3777
RUNS = 300                    # 庭の数
WIDE, DEEP = 8.0, 6.0         # 庭の東西・南北（m）
GRID = 0.5                    # 置き場所の間隔（m）
POT = 0.3                     # 日当たりを調べる高さ（m）
WALL = 1.8                    # 塀の高さ（m）
LAT = 35.0                    # 北緯（度）
TILT = 23.44                  # 太陽の傾きの、1年のいちばん大きい値（度）
LOW = 3.0                     # この高さ（度）より上の太陽だけを数える
STEP = 5.0                    # 時刻の刻み（分）
MONTHS = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)   # 各月15日の、1月1日からの日の番号
WINTER, SUMMER, MAY1 = 355, 172, 121      # 日がいちばん短い日（12月21日）・いちばん長い日（6月21日）・5月1日
JAN, MAR, APR, JUN, OCT = 15, 74, 105, 166, 288                      # 1・3・4・6・10月の15日
SIDES = "SEWN"                # 南・東・西・北
HOUSE = dict(height=(3.0, 7.0), gap=(1.0, 4.0), wide=(6.0, 10.0), deep=(6.0, 9.0), shift=(-4.0, 4.0))

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "yard1_house1": [2.9387, 11.3916, -11.9386, -3.1515, 3.3303],
    "yard1_house2": [9.8523, 18.5769, -3.8479, 5.5984, 5.9356],
    "yard1_house3": [-10.0372, -2.7063, 1.9701, 8.8615, 4.0867],
    "yard1_winter_row1_first4": [1.3333, 0.0, 0.0, 0.0],
    "yard1_winter_row12_first4": [5.75, 6.0833, 6.25, 6.3333],
    "yard1_to_5_winter_mean": [3.7357, 2.0282, 2.0951, 2.9952, 3.3203],
    "daylight_winter_october_summer": [9.0, 10.6667, 13.8333],
    "winter_slots_all": 2093630,
    "summer_slots_all": 7062768,
    "mean_winter": 3.029,
    "mean_october": 5.5423,
    "mean_summer": 10.2181,
    "mean_year": 6.7826,
    "sd_place_winter": 2.4014,
    "sd_place_summer": 1.5666,
    "sd_place_year": 2.0062,
    "pct_winter_zero": 25.7135,
    "pct_year_6up": 69.5851,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """庭ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√庭の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """庭ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の庭を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 太陽 ----
def sun_at(day, clock, lat=LAT):
    """day 日目の clock 時（太陽が真南に来る時刻を12時とする）の、太陽への向き（東・北・上、長さ1）"""
    d = np.radians(TILT) * np.sin(2 * np.pi * (284 + day) / 365)
    h, p = np.radians(15 * (np.asarray(clock, float) - 12)), np.radians(lat)
    east = -np.cos(d) * np.sin(h)
    north = np.cos(p) * np.sin(d) - np.sin(p) * np.cos(d) * np.cos(h)
    up = np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)
    return np.stack([east, north, up])


def sun_day(day, step=STEP, lat=LAT, low=LOW):
    """1日を step 分ずつに区切った真ん中の時刻のうち、太陽が low 度より上のもの。返り値は（時刻、向き）"""
    clock = (np.arange(int(round(1440 / step))) + 0.5) * step / 60
    s = sun_at(day, clock, lat)
    up = s[2] > np.sin(np.radians(low))
    return clock[up], s[:, up]


# ---- 庭 ----
def places(grid=GRID, wide=WIDE, deep=DEEP):
    """置き場所の x（東西）と y（南北）。どちらもます目の真ん中"""
    return (np.arange(int(round(wide / grid))) + 0.5) * grid, (np.arange(int(round(deep / grid))) + 0.5) * grid


def wall_box(height=WALL, side="S"):
    """塀を、厚みのない箱（西・東・南・北・高さ）で表す"""
    return {"S": [0, WIDE, 0, 0, height], "N": [0, WIDE, DEEP, DEEP, height],
            "E": [WIDE, WIDE, 0, DEEP, height], "W": [0, 0, 0, DEEP, height]}[side]


def field_yards(seed=FIELD_SEED, runs=RUNS, wall=WALL, four=False, **change):
    """庭ごとの箱 [庭, 4, 5]。0番目が塀、1〜3番目が家（南・東・西・北の順で、ない側を飛ばす）。
    乱数は庭ごとに16個を1回で引く：0番目＝家のない側、1〜5・6〜10・11〜15番目＝家ごとの 高さ・庭との間・幅・奥行き・横のずれ。
    four=True なら4つの側の全部に建て、4つ目の家は別の乱数 [seed, 1] から引く"""
    rule = {**HOUSE, **change}
    u = np.random.default_rng(seed).random((runs, 16))
    more = np.random.default_rng([seed, 1]).random((runs, 5)) if four else None
    out = np.zeros((runs, 5 if four else 4, 5))
    for r in range(runs):
        out[r, 0] = wall_box(wall)
        sides = list(SIDES)
        if not four:
            sides.pop(int(u[r, 0] * 4))
        for k, side in enumerate(sides):
            v = more[r] if k == 3 else u[r, 1 + 5 * k:6 + 5 * k]
            h, gap, w, d, sh = (lo + (hi - lo) * a for (lo, hi), a in zip(rule.values(), v))
            c = (WIDE if side in "SN" else DEEP) / 2 + sh
            out[r, k + 1] = {"S": [c - w / 2, c + w / 2, -gap - d, -gap, h], "N": [c - w / 2, c + w / 2, DEEP + gap, DEEP + gap + d, h],
                             "E": [WIDE + gap, WIDE + gap + d, c - w / 2, c + w / 2, h], "W": [-gap - d, -gap, c - w / 2, c + w / 2, h]}[side]
    return out


def shaded(boxes, xs, ys, sun, pot=POT):
    """箱ごと・置き場所ごと・時刻ごとに、太陽がその箱に隠れるか。返り値は [箱, y, x, 時刻]"""
    b = np.asarray(boxes, float).reshape(-1, 5)
    e, n, up = (np.where(np.abs(v) < 1e-12, 1e-12, v) for v in sun)
    ax, bx = ((b[:, [i], None] - xs[None, :, None]) / e for i in (0, 1))
    ay, by = ((b[:, [i], None] - ys[None, :, None]) / n for i in (2, 3))
    into = np.maximum(np.maximum(np.minimum(ax, bx), 0)[:, None], np.minimum(ay, by)[:, :, None])
    out = np.minimum(np.maximum(ax, bx)[:, None], np.maximum(ay, by)[:, :, None])
    top = ((b[:, 4] - pot)[:, None] / up)[:, None, None]
    return (into <= out) & (into < top)


def sun_hours(yards, days, step=STEP, grid=GRID, pot=POT, lat=LAT, low=LOW, each=False):
    """日の当たる時間。返り値は [庭, 日, y, x]（時間）。
    each=True なら（全部なくす、何もなくさない、箱を1つずつなくす…）の時間を [庭, 日, 2＋箱, y, x] で返す"""
    xs, ys = places(grid)
    suns = [sun_day(d, step, lat, low)[1] for d in np.atleast_1d(days)]
    cut = np.concatenate([[0], np.cumsum([s.shape[1] for s in suns])])[:-1]
    s = np.concatenate(suns, 1)
    out = []
    for b in np.asarray(yards, float).reshape(-1, *np.shape(yards)[-2:]):
        dark = shaded(b, xs, ys, s, pot)
        if not each:
            out.append(np.add.reduceat((~dark.any(0)).astype(np.int32), cut, axis=2).transpose(2, 0, 1))
        else:
            many = dark.sum(0)
            sets = [np.ones_like(many, bool), many == 0] + [(many - d) == 0 for d in dark]
            out.append(np.stack([np.add.reduceat(v.astype(np.int32), cut, axis=2).transpose(2, 0, 1) for v in sets], 1))
    return np.stack(out) * step / 60


def field_check():
    """共通の場の確かめの値を出す（丸める前）"""
    y = field_yards()
    h = sun_hours(y, MONTHS + (WINTER, SUMMER))
    year, win, smr, octo = h[:, :12].mean(1), h[:, 12], h[:, 13], h[:, 9]
    got = {"yard1_house%d" % k: [float(v) for v in y[0, k]] for k in (1, 2, 3)}
    got.update({
        "yard1_winter_row1_first4": [float(v) for v in win[0, 0, :4]],
        "yard1_winter_row12_first4": [float(v) for v in win[0, 11, :4]],
        "yard1_to_5_winter_mean": [float(v) for v in win[:5].mean((1, 2))],
        "daylight_winter_october_summer": [len(sun_day(d)[0]) * STEP / 60 for d in (WINTER, OCT, SUMMER)],
        "winter_slots_all": int(round(win.sum() * 12)),
        "summer_slots_all": int(round(smr.sum() * 12)),
        "mean_winter": float(win.mean()), "mean_october": float(octo.mean()), "mean_summer": float(smr.mean()),
        "mean_year": float(year.mean()),
        "sd_place_winter": float(win.std((1, 2)).mean()), "sd_place_summer": float(smr.std((1, 2)).mean()),
        "sd_place_year": float(year.std((1, 2)).mean()),
        "pct_winter_zero": float(100 * (win == 0).mean()), "pct_year_6up": float(100 * (year >= 6 - 1e-9).mean()),
    })
    return got


def rounded(d, nd=4):
    f = lambda v: round_half_up(v, nd) if isinstance(v, float) else [f(x) for x in v] if isinstance(v, list) else v
    return {k: f(v) for k, v in d.items()}


if __name__ == "__main__":
    for k, v in field_check().items():
        print(k, v)
