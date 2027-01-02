"""共通：フォント・保存先・暦の合わせ方の共通の場（場の種4065）"""
from pathlib import Path
import logging, math, warnings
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
PURPLE, BROWN = "#8056b8", "#8a6242"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)



# ---------------- 暦の合わせ方 共通の場 ----------------
FIELD_SEED = 4065
YEARS = 400                    # 並べる年の数（年1〜年400）
YEAR = 365.2422                # 太陽の1年（日）
MONTH = 29.530588861           # 月の満ち欠けの1回りの平均（日）。ふだんは29.5306と書く
SHIFT = 9 / 24                 # 1日の区切り（計算の基準の0時から何日ずらすか）
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
WEEK = "月火水木金土日"          # 0＝月曜 … 6＝日曜。年1の最初の日は月曜と置く
RAD = math.pi / 180


# ---- 閏日と曜日 ----
def leap_4(y):
    """4年ごと"""
    return y % 4 == 0


def leap_97(y):
    """400年に97回：4で割り切れる年。ただし100で割り切れて400で割り切れない年は入れない"""
    return (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))


def leap_8(y):
    """33年に8回：33年ごとに、4・8・…・32年目"""
    return (y % 33 % 4 == 0) & (y % 33 != 0)


def leap_31(y):
    """128年に31回：4で割り切れる年。ただし128で割り切れる年は入れない"""
    return (y % 4 == 0) & (y % 128 != 0)


LEAP_RULES = {"4年ごと": leap_4, "400年に97回": leap_97, "33年に8回": leap_8, "128年に31回": leap_31}


def year_starts(years=YEARS, rule=leap_97):
    """年1〜年years の最初の日の番号（年1の最初の日が0）。最後に、次の年の最初の日も付ける"""
    y = np.arange(1, years + 1)
    return np.concatenate([[0], np.cumsum(365 + rule(y).astype(np.int64))])


def month_table(years=YEARS, rule=leap_97, month_days=MONTH_DAYS, add_to=1):
    """月ごとの表（年×12）：最初の日の番号、日数。閏日は add_to（0＝1月）の月の終わりに足す"""
    y = np.arange(1, years + 1)
    days = np.tile(np.asarray(month_days, dtype=np.int64), (years, 1))
    days[:, add_to] += rule(y)
    start = np.concatenate([[0], np.cumsum(days.ravel())])[:-1].reshape(years, 12)
    return start, days


def weekday(day, first=0):
    """日の番号の曜日（0＝月曜 … 6＝日曜）。first は年1の最初の日の曜日"""
    return (np.asarray(day) + first) % 7


# ---- 月の満ち欠け ----
# 時刻は、年1の最初の日の、計算の基準の0時からの日数。k は満ち欠けの回の番号（新月は整数、満月は整数＋0.5）
MOON_0 = -360.40234            # k＝0 の新月の、平均の長さで決めた時刻


def moon_mean(k):
    """平均の長さで決めた時刻"""
    return MOON_0 + MONTH * np.asarray(k, dtype=float)


def _moon_angles(k):
    k = np.asarray(k, dtype=float)
    return ((2.5534 + 29.10535670 * k) * RAD, (201.5643 + 385.81693528 * k) * RAD, (160.7108 + 390.67050284 * k) * RAD,
            (124.7746 - 1.56375588 * k) * RAD)


def moon_time(k, full=False, terms=6):
    """月の速さの変わり方まで入れた新月（full なら満月）の時刻。平均の時刻に、大きい順に6つの波を足す（平均と合わせて7つの項）。
    満月は k に0.5を足して計算する"""
    k = np.asarray(k, dtype=float) + (0.5 if full else 0.0)
    s, m, f, _ = _moon_angles(k)
    a, b = (-0.40614, 0.17302) if full else (-0.40720, 0.17241)
    waves = ((a, m), (b, s), (0.0160, 2 * m), (0.0104, 2 * f), (0.0074, m - s), (-0.0051, m + s))
    t = moon_mean(k)
    for size, angle in waves[:terms]:
        t = t + size * np.sin(angle)
    return t


def moon_time_fine(k, full=False):
    """項の数を増やした式（波39個と、長い年月でのわずかな変わり方）。7つの項の式と比べるのに使う"""
    k = np.asarray(k, dtype=float) + (0.5 if full else 0.0)
    c = k / 1236.85
    s, m, f, o = _moon_angles(k)
    s = s + (-0.0000014 * c ** 2) * RAD
    m = m + (0.0107582 * c ** 2) * RAD
    f = f + (-0.0016118 * c ** 2) * RAD
    o = o + 0.0020672 * c ** 2 * RAD
    e = 1 - 0.002516 * c - 0.0000074 * c ** 2
    first = ((-0.40614, 0.17302, 0.01614, 0.01043, 0.00734, -0.00515, 0.00209) if full
             else (-0.40720, 0.17241, 0.01608, 0.01039, 0.00739, -0.00514, 0.00208))
    t = moon_mean(k) + 0.00015437 * c ** 2 - 0.000000150 * c ** 3
    t = t + (first[0] * np.sin(m) + first[1] * e * np.sin(s) + first[2] * np.sin(2 * m) + first[3] * np.sin(2 * f)
             + first[4] * e * np.sin(m - s) + first[5] * e * np.sin(m + s) + first[6] * e * e * np.sin(2 * s)
             - 0.00111 * np.sin(m - 2 * f) - 0.00057 * np.sin(m + 2 * f) + 0.00056 * e * np.sin(2 * m + s)
             - 0.00042 * np.sin(3 * m) + 0.00042 * e * np.sin(s + 2 * f) + 0.00038 * e * np.sin(s - 2 * f)
             - 0.00024 * e * np.sin(2 * m - s) - 0.00017 * np.sin(o) - 0.00007 * np.sin(m + 2 * s)
             + 0.00004 * np.sin(2 * m - 2 * f) + 0.00004 * np.sin(3 * s) + 0.00003 * np.sin(m + s - 2 * f)
             + 0.00003 * np.sin(2 * m + 2 * f) - 0.00003 * np.sin(m + s + 2 * f) + 0.00003 * np.sin(m - s + 2 * f)
             - 0.00002 * np.sin(m - s - 2 * f) - 0.00002 * np.sin(3 * m + s) + 0.00002 * np.sin(4 * m))
    small = ((325, 299.77, 0.107408), (165, 251.88, 0.016321), (164, 251.83, 26.651886), (126, 349.42, 36.412478),
             (110, 84.66, 18.206239), (62, 141.74, 53.303771), (60, 207.14, 2.453732), (56, 154.84, 7.306860),
             (47, 34.52, 27.261239), (42, 207.19, 0.121824), (40, 291.34, 1.844379), (37, 161.72, 24.198154),
             (35, 239.56, 25.513099), (23, 331.55, 3.592518))
    for size, a0, a1 in small:
        t = t + size * 1e-6 * np.sin((a0 + a1 * k) * RAD)
    return t


def moon_numbers(years=YEARS, before=3, after=3):
    """years 年分の新月・満月をおおう、回の番号 k"""
    return np.arange(12 - before, int(math.ceil((years * 365.2425 - MOON_0) / MONTH)) + after)


def day_of(t, shift=SHIFT):
    """時刻がどの日に入るか（日の番号。年1の最初の日が0）"""
    return np.floor(np.asarray(t) + shift).astype(np.int64)


# ---- 太陽の節目 ----
SUN_SPEED = 0.98564736         # 太陽の向きが1日に進む角度の平均（度）


def sun_angle(t):
    """太陽の向き（度。0＝春、90＝夏、180＝秋、270＝冬の節目。1周ごとに360ずつ増える）。
    一定の速さに、速さの変わり方の波を2つ足す"""
    n = np.asarray(t, dtype=float) + 365.5
    g = (357.529 + 0.98560028 * n) * RAD
    return 280.459 + SUN_SPEED * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)


def sun_time(angle, loops=12):
    """太陽の向きが angle になる時刻"""
    angle = np.asarray(angle, dtype=float)
    t = (angle - 280.459) / SUN_SPEED - 365.5
    for _ in range(loops):
        t = t - (sun_angle(t) - angle) / SUN_SPEED
    return t


WINTER_0 = 630.0               # 年1の始まる前の、冬の節目の角度（270＋360）


def marks(count, parts=12, equal=False, first=WINTER_0):
    """節目の時刻を、first の角度の節目から count 個。parts は1年をいくつに分けるか。
    equal=False は太陽の向きの角度で分け、True は最初の節目から日数で等しく分ける"""
    i = np.arange(count)
    if equal:
        return float(sun_time(first)) + YEAR / parts * i
    return sun_time(first + 360.0 / parts * i)


def leap_months(new_days, mark_days):
    """閏月を決める。冬の節目の入る月から次の冬の節目の入る月までに月が13あるときだけ、
    そのうち節目の入らない最初の月を閏月にする。
    返り値：閏月の番号（new_days の何番目か）、節目ごとの月の番号、月ごとの節目の数"""
    at = np.searchsorted(new_days, mark_days, side="right") - 1
    held = np.bincount(at, minlength=len(new_days))
    out = []
    winters = at[::12]
    for a, b in zip(winters[:-1], winters[1:]):
        if b - a == 13:
            out.append(next(m for m in range(a + 1, b) if held[m] == 0))
        elif b - a != 12:
            raise RuntimeError("冬の節目の間の月の数が12でも13でもない")
    return np.array(out), at, held


# ---- まとめ ----
def runs_of(values, target):
    """target が続く長さの一覧（出てくる順）"""
    out, n = [], 0
    for v in values:
        if v == target:
            n += 1
        elif n:
            out.append(n); n = 0
    if n:
        out.append(n)
    return out


def shares(values):
    """値ごとの割合（%）"""
    v, c = np.unique(np.asarray(values), return_counts=True)
    return {int(a): 100.0 * int(b) / int(c.sum()) for a, b in zip(v, c)}


def noted_days(rng, runs, years, blur=1.0):
    """年の節目の日を years 年分（years＋1 回）書きとめた記録（日の番号）。
    始まりの時刻のずれ（0〜1日の一様）を runs 個、続けてぶれ（標準偏差 blur 日の山の形）を runs×(years＋1) 個引き、日の区切りで切り捨てる"""
    start = rng.random((runs, 1))
    z = rng.standard_normal((runs, years + 1))
    return np.floor(np.arange(years + 1) * YEAR + start + blur * z)


def length_by_ends(x):
    """1年の長さの見込み：両端の2つの差÷年の数"""
    return (x[:, -1] - x[:, 0]) / (x.shape[1] - 1)


def length_by_line(x):
    """1年の長さの見込み：全部の記録に当てた直線の傾き"""
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    return (x @ t) / (t ** 2).sum()


def half_width(hits_or_values):
    """平均の、±1.96×標準誤差"""
    a = np.asarray(hits_or_values, dtype=float)
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    s = year_starts()
    start, days = month_table()
    k = moon_numbers()
    new, full = moon_time(k), moon_time(k, full=True)
    nd = day_of(new)
    inside = (nd >= 0) & (nd < s[-1])
    m = marks(12 * YEARS + 1)
    lm, at, held = leap_months(nd, day_of(m))
    x = noted_days(np.random.default_rng(FIELD_SEED), 4000, 20)
    return {
        "days_400_years": int(s[-1]), "leap_days_400_years": int(s[-1] - 365 * YEARS),
        "first_weekday_year2_5_401": [int(weekday(s[i])) for i in (1, 4, 400)],
        "months_starting_sunday": int((weekday(start) == 6).sum()),
        "new_moon_first3": [float(v) for v in new[inside][:3]], "new_moon_day_first3": [int(v) for v in nd[inside][:3]],
        "full_moon_first3": [float(v) for v in full[full + SHIFT >= 0][:3]],
        "new_moons_400_years": int(inside.sum()),
        "true_minus_mean_abs": float(np.abs(new - moon_mean(k))[inside].mean()),
        "mark_first4": [float(v) for v in m[:4]], "mark_last": float(m[-1]),
        "leap_months_400_years": int(len(lm)), "leap_month_first3_start": [int(v) for v in nd[lm[:3]]],
        "noted_first3": [int(v) for v in x[0, :3]],
        "sd_ends_20_minutes": float(length_by_ends(x).std() * 1440), "sd_line_20_minutes": float(length_by_line(x).std() * 1440)}


FIELD_EXPECTED = {'days_400_years': 146097,
 'leap_days_400_years': 97,
 'first_weekday_year2_5_401': [1, 5, 0],
 'months_starting_sunday': 688,
 'new_moon_first3': [23.5464, 53.3471, 83.0592],
 'new_moon_day_first3': [23, 53, 83],
 'full_moon_first3': [8.8505, 38.2983, 67.7238],
 'new_moons_400_years': 4947,
 'true_minus_mean_abs': 0.2713,
 'mark_first4': [-10.4392, 19.005, 48.5947, 78.5531],
 'mark_last': 146086.6578,
 'leap_months_400_years': 148,
 'leap_month_first3_start': [142, 1175, 2061],
 'noted_first3': [1, 365, 730],
 'sd_ends_20_minutes': 103.2704,
 'sd_line_20_minutes': 53.964}
