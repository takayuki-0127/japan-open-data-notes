"""共通：フォント・保存先・影で読む時刻の共通の場（場の種4113）"""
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



# ---------------- 影で読む時刻 共通の場 ----------------
FIELD_SEED = 4113
PHI = 35.0                     # 庭の緯度（度）
STICK = 1.0                    # 棒の長さ（m）
LOW = 5.0                      # 太陽がこの高さ（度）より上にある間だけ読む
SUN_HALF = 0.265               # 太陽の見かけの半径（度）
DAYS = np.arange(1, 366)       # 年の1日目から365日目
MONTH_LEN = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
SPRING, SUMMER, AUTUMN, WINTER = 80, 172, 266, 356   # 春・夏・秋・冬の節目に近い日
RAD = math.pi / 180


# ---- 太陽 ----
def sun(day, hour_angle=0.0):
    """太陽の南北の向き（度。北が正）と、影の時計が時計より進む分（分）。
    day は年の何日目か、hour_angle は南中から何度回ったか（1時間＝15度、午後が正）"""
    n = np.asarray(day, dtype=float) - 1 + np.asarray(hour_angle, dtype=float) / 360
    g = (357.5 + 0.98560 * n) * RAD
    q = 280.46 + 0.985647 * n
    lon = (q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) * RAD
    ob = 23.44 * RAD
    dec = np.arcsin(np.sin(ob) * np.sin(lon)) / RAD
    ra = np.arctan2(np.cos(ob) * np.sin(lon), np.cos(lon)) / RAD
    ahead = ((q - ra + 180) % 360 - 180) * 4
    return dec, ahead


def sun_vector(hour_angle, dec, phi=PHI):
    """太陽の向き（東・北・上の3つの数。長さ1）"""
    h, d, p = np.asarray(hour_angle) * RAD, np.asarray(dec) * RAD, phi * RAD
    h, d = np.broadcast_arrays(h, d)
    return np.stack([-np.cos(d) * np.sin(h),
                     np.cos(p) * np.sin(d) - np.sin(p) * np.cos(d) * np.cos(h),
                     np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)], axis=-1)


def height_of(v):
    """太陽の高さ（度）"""
    return np.arcsin(np.clip(v[..., 2], -1, 1)) / RAD


def day_grid(days=DAYS, step_min=5.0, phi=PHI, low=LOW):
    """日×時刻の表。返り値：日、南中からの角度（度）、太陽の南北の向き（度）、太陽の向き。太陽が low 度より上の所だけ"""
    h = np.arange(-120, 120 + 1e-9, step_min / 4)
    d, h = [x.ravel() for x in np.meshgrid(days, h, indexing="ij")]
    dec = sun(d, h)[0]
    v = sun_vector(h, dec, phi)
    ok = height_of(v) > low
    return d[ok], h[ok], dec[ok], v[ok]


def random_reads(rng, n, phi=PHI, low=LOW):
    """でたらめな日・でたらめな時刻を n 組。日（1〜365の整数）を n 個、角度（−120〜120度）を n 個引き、
    太陽が low 度より上の組だけ残し、n 組たまるまでくり返す"""
    out, got = [], 0
    while got < n:
        d = rng.integers(1, 366, n)
        h = rng.uniform(-120, 120, n)
        ok = height_of(sun_vector(h, sun(d, h)[0], phi)) > low
        out.append((d[ok], h[ok])); got += int(ok.sum())
    d = np.concatenate([x[0] for x in out])[:n]
    h = np.concatenate([x[1] for x in out])[:n]
    return d, h


# ---- まっすぐ立てた棒 ----
def shadow_tip(v, stick=STICK):
    """影の先の場所（東へ、北へ。m）"""
    return -stick * v[..., :2] / v[..., 2:3]


def shadow_turn(tip):
    """影の向き。真北から東回りに何度か"""
    return np.arctan2(tip[..., 0], tip[..., 1]) / RAD


def shadow_turn_of(v):
    """太陽の向きから、影の向き（真北から東回りに何度か。太陽と反対の向き）"""
    return np.arctan2(-v[..., 0], -v[..., 1]) / RAD


def angle_from_length(length, dec, phi=PHI, stick=STICK):
    """影の長さから、南中から何度回ったか（大きさだけ）。南中の影より短く読んだら0度"""
    a = np.arctan2(stick, length)
    c = (np.sin(a) - np.sin(phi * RAD) * np.sin(dec * RAD)) / (np.cos(phi * RAD) * np.cos(dec * RAD))
    return np.arccos(np.clip(c, -1, 1)) / RAD


def noon_length(dec, phi=PHI, stick=STICK):
    """南中の影の長さ（m）"""
    return stick * np.tan((phi - dec) * RAD)


# ---- 緯度の分だけ傾けた棒と、平らな目盛り板 ----
def mark_turn(hour_angle, phi=PHI):
    """目盛りの線の向き（真北から東回りに何度か）"""
    h = np.asarray(hour_angle) * RAD
    return np.arctan2(np.sin(h) * np.sin(phi * RAD), np.cos(h)) / RAD


def read_dial(v, stick_up=None, stick_turn=0.0, phi=PHI):
    """傾けた棒の影の線が指す時刻（南中から何度か）。
    v は板から見た太陽の向き。stick_up は棒の仰角（書かなければ phi と同じ＝正しい傾き）、stick_turn は棒が真北から東へ何度それたか。目盛りは緯度 phi 用"""
    up, tu = np.asarray(phi if stick_up is None else stick_up) * RAD, np.asarray(stick_turn) * RAD
    s = np.stack(np.broadcast_arrays(np.cos(up) * np.sin(tu), np.cos(up) * np.cos(tu), np.sin(up)), axis=-1)
    k = s[..., 2] / v[..., 2]
    x, y = s[..., 0] - k * v[..., 0], s[..., 1] - k * v[..., 1]
    a = np.arctan2(x, y)
    return np.arctan2(np.sin(a), np.cos(a) * np.sin(phi * RAD)) / RAD


def dial_error(v, hour_angle, **kw):
    """影の時計の読みと太陽の時刻の差（分。正は進み）"""
    return ((read_dial(v, **kw) - hour_angle + 180) % 360 - 180) * 4


def turned(v, east=0.0):
    """影の時計を丸ごと、真北から東へ east 度回して置いたとき、板から見た太陽の向き"""
    c, s = np.cos(np.asarray(east) * RAD), np.sin(np.asarray(east) * RAD)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2]], axis=-1)


def tilted(v, deg, toward=0.0):
    """影の時計を丸ごと、toward の向き（真北から東回りの度。その側が下がる）へ deg 度傾けたとき、板から見た太陽の向き"""
    w = np.asarray(toward) * RAD
    ux, uy = np.sin(w), np.cos(w)
    c, s = np.cos(np.asarray(deg) * RAD), np.sin(np.asarray(deg) * RAD)
    a = v[..., 0] * ux + v[..., 1] * uy
    a2, z2 = a * c - v[..., 2] * s, a * s + v[..., 2] * c
    return np.stack([v[..., 0] + (a2 - a) * ux, v[..., 1] + (a2 - a) * uy, z2], axis=-1)


# ---- まとめ ----
def half_width(values):
    """平均の、±1.96×標準誤差"""
    a = np.asarray(values, dtype=float)
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rounded(d, nd=4):
    f = lambda v: v if isinstance(v, int) else round_half_up(v, nd)
    return {k: [f(x) for x in v] if isinstance(v, list) else f(v) for k, v in d.items()}


def field_check():
    """共通の場の確かめの値（丸める前）"""
    dec, ahead = sun(DAYS)
    d, h, de, v = day_grid()
    ln = noon_length(dec)
    rng = np.random.default_rng(FIELD_SEED)
    rd, rh = random_reads(rng, 4000)
    e = rng.normal(0, 0.005, (4000, 2))
    tip = shadow_tip(sun_vector(rh, sun(rd, rh)[0])) + e
    return {
        "dec_4days": [float(dec[i - 1]) for i in (SPRING, SUMMER, AUTUMN, WINTER)],
        "ahead_4days": [float(ahead[i - 1]) for i in (SPRING, SUMMER, AUTUMN, WINTER)],
        "noon_before_max": float(ahead.max()), "noon_before_max_day": int(DAYS[ahead.argmax()]),
        "noon_after_max": float(-ahead.min()), "noon_after_max_day": int(DAYS[ahead.argmin()]),
        "days_over_5min": int((np.abs(ahead) > 5).sum()), "mean_abs_ahead": float(np.abs(ahead).mean()),
        "noon_shadow_4days": [float(ln[i - 1]) for i in (SPRING, SUMMER, AUTUMN, WINTER)],
        "grid_points_5min": int(len(h)), "mean_height": float(height_of(v).mean()),
        "right_dial_max_error": float(np.abs(dial_error(v, h)).max()),
        "read_day_first3": [int(x) for x in rd[:3]], "read_angle_first3": [float(x) for x in rh[:3]],
        "tip_first": [float(x) for x in tip[0]], "read_height_mean": float(height_of(sun_vector(rh, sun(rd, rh)[0])).mean())}


FIELD_EXPECTED = {
    "dec_4days": [0.0751, 23.4389, 0.085, -23.44], "ahead_4days": [-7.3882, -1.6159, 7.4098, 1.7289],
    "noon_before_max": 16.4242, "noon_before_max_day": 307, "noon_after_max": 14.2443, "noon_after_max_day": 43,
    "days_over_5min": 208, "mean_abs_ahead": 7.1851, "noon_shadow_4days": [0.6983, 0.2046, 0.698, 1.628],
    "grid_points_5min": 48929, "mean_height": 35.6062, "right_dial_max_error": 0.0,
    "read_day_first3": [252, 136, 296], "read_angle_first3": [51.6672, 95.6588, -46.8872],
    "tip_first": [1.3863, 0.4995], "read_height_mean": 35.6954}
